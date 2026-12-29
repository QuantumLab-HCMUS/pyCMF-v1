# Copyright 2021-2026 The pyCMF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''
Density-fitted integrals for the k-point methods.

All two-electron integrals are assembled from three-index tensors of a
Gaussian density fitting object of PySCF (GDF or RSGDF),

    (p k1, q k2 | r k3, s k4) = sum_Q L^Q_pq(k1, k2) L^Q_rs(k3, k4),

so that no four-index transformation is needed.  Two kinds of tensors are
used by :mod:`pycmf.pbc.kbch`:

* "rows": L_ia(k, k') for one k and all k', occupied-virtual block.  They
  build the amplitudes.  Rows are kept in memory while they fit in
  ``max_memory`` and in a temporary HDF5 file otherwise.

* "right" tensors: L_jp(kj, kb) and L_pb(kj, kb) with one general index.  They
  are needed once per k-point pair, for the final contraction of the
  correlation potential, and are never stored.

The AO tensors do not change during the self-consistent iterations; they are
kept in memory as far as ``max_memory`` allows after the rows, and read from
the file of the density fitting object otherwise.
'''

import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc import df


def as_gdf(mf, auxbasis=None, with_df=None):
    '''Density fitting object for the correlation part.

    The object of the mean field is reused if it is a Gaussian density fitting
    (GDF, RSGDF); otherwise (FFTDF, AFTDF, MDF) a GDF object is built for all
    pairs of k-points.
    '''
    if with_df is not None:
        return with_df
    mfdf = getattr(mf, 'with_df', None)
    usable = isinstance(mfdf, df.GDF) and not isinstance(mfdf, df.MDF)
    if usable and auxbasis is None and not getattr(mfdf, '_j_only', False):
        return mfdf
    mydf = df.GDF(mf.cell, numpy.asarray(mf.kpts).reshape(-1, 3))
    if auxbasis is not None:
        mydf.auxbasis = auxbasis
    elif usable:
        mydf.auxbasis = mfdf.auxbasis
    return mydf


class KDFInts:
    '''Three-index integrals in the basis of the current orbitals.

    Args:
        with_df : GDF object
        kpts : k-points of the full Brillouin zone
        max_memory : memory (MB) available for the rows
        ao_cache : optional dict that keeps the AO tensors beyond the life of this
            object (shared by the self-consistent loop, the self-energy and the
            next calculation with the same density fitting and k-points)

    Only L(k1, k2) with k1 <= k2 is read and kept: L^Q_{mu nu}(k2, k1) =
    conj(L^Q_{nu mu}(k1, k2)).
    '''

    def __init__(self, with_df, kpts, max_memory=4000, verbose=None, stdout=None, ao_cache=None):
        self.with_df = with_df
        self.kpts = numpy.asarray(kpts).reshape(-1, 3)
        self.nkpts = len(self.kpts)
        self.max_memory = max_memory
        self.verbose = verbose if verbose is not None else with_df.verbose
        self.stdout = stdout if stdout is not None else with_df.stdout
        if with_df._cderi is None:
            with_df.build()
        self.mo_coeff = None
        self._rows = {}
        self._h5 = None
        self._incore = True
        self._ao = {}
        if ao_cache is not None:
            tag = (str(with_df._cderi) if isinstance(with_df._cderi, str) else id(with_df),
                   self.kpts.shape, float(abs(self.kpts).sum()))
            if ao_cache.get('tag') != tag:
                ao_cache.clear()
                ao_cache['tag'] = tag
                ao_cache['ao'] = {}
            self._ao = ao_cache['ao']
        self._ao_mb = sum(x.nbytes for x in self._ao.values()) * 1e-6
        self._ao_limit = max_memory * .3
        #: keep the (ov) tensors in single precision (half the memory; they are
        #: converted back for every use, so that all arithmetic is in double precision)
        self.single_precision = False
        #: threads of :meth:`build_rows` (one row of k-points per task)
        self.threads = 1
        #: read the GDF blocks through one file handle kept open by this object instead of
        #: one open (and one prefetch thread) per block in sr_loop; same data and unpacking
        self.fast_read = True
        self._reader = None
        #: keep the AO tensors of the cache in single precision (half the memory, so that the
        #: cache holds twice as many blocks; every block is rounded to single precision on
        #: reading, whether it is cached or not, so the results do not depend on the cache)
        self.ao_single = False
        #: the AO cache is used only if at least this fraction of the AO tensors fits
        #: (0.5: all-or-nothing as before; 0: partial cache, filled in reading order;
        #: every AO block is read once per cycle, so the time saved is proportional to
        #: the cached fraction)
        self.ao_min_frac = .5
        #: build_rows (the (ov) rows and the exchange matrices of every cycle) in single
        #: precision arithmetic (complex64 AO blocks and coefficients; vk accumulated in
        #: double precision).  An approximation: check against False.
        self.compute32 = False
        #: time reversal of the AO tensors, L^Q_{mu nu}(-k1, -k2) = conj(L^Q_{mu nu}(k1, k2))
        #: (real AO and auxiliary functions): only one pair of each such couple is read and
        #: cached (about half of the reads and of the cache; the other is its complex
        #: conjugate, exact up to the accuracy of the density fitting, ~1e-10).
        #: Not for Hamiltonians without time-reversal symmetry or complex basis functions
        #: (spin-orbit coupling, magnetic fields, complex AO or auxiliary functions).
        self.ao_time_reversal = False
        #: time reversal of the (ov) rows: only the rows of one k-point of each couple
        #: (k, -k) are stored; those of the other are obtained from them,
        #: L_ia(k, k') = [U_o(k)^H conj(L(-k, -k')) U_v(k')]_ia with the unitary matrices
        #: U(k) = C(-k)^T S(k) C(k) between the orbitals of k and the conjugate orbitals of -k
        #: (block diagonal within degenerate sets).  Needs orbitals with the symmetry of the
        #: mesh (checked: otherwise all rows are stored).  About half of the memory of the
        #: rows, and half of their construction.  Same restriction as ao_time_reversal
        #: (no spin-orbit coupling, magnetic field or complex basis functions).
        self.rows_time_reversal = False
        self._rt = None
        self._minus = None
        self.t_ao = 0.
        self.t_mo = 0.
        # the AO cache may be filled from the threads of kbch
        import threading
        self._lock = threading.Lock()

    def update(self, mo_coeff, occ, vir, nrows=None, nocc=None):
        '''Set the orbitals.

        Args:
            mo_coeff : list of orbital coefficients (full zone)
            occ, vir : lists of index arrays of the correlated occupied and
                virtual orbitals of every k-point
            nrows : number of rows that will be requested (to decide whether
                they fit in memory)
            nocc : number of occupied orbitals of every k-point (frozen ones
                included); needed for :meth:`build_rows` with the exchange
                matrices
        '''
        mo_coeff = [numpy.asarray(c, dtype=numpy.complex128) for c in mo_coeff]
        kept = self._subset_rows(mo_coeff, occ, vir)
        self.mo_coeff = mo_coeff
        self.occ = occ
        self.vir = vir
        self._co = [c[:, o] for c, o in zip(self.mo_coeff, occ)]
        self._cv = [c[:, v] for c, v in zip(self.mo_coeff, vir)]
        self._nocc = None if nocc is None else [int(n) for n in nocc]
        self._rows = {}
        self._h5 = None
        self._rt = self._rows_tr_setup() if self.rows_time_reversal else None
        if nrows is None:
            nrows = self.nkpts
        if self._rt is not None:
            nrows = min(nrows, int(sum(self._rt['canon'])))
        nov = max(len(o) for o in occ) * max(len(v) for v in vir)
        naux = self.with_df.get_naoaux()
        need = nrows * self.nkpts * naux * nov * (8e-6 if self.single_precision else 16e-6)
        # The rows are used once per irreducible k-point and cycle, the AO
        # tensors once per cycle: memory goes to the rows first.  The AO
        # tensors are cached only if at least half of them fit.
        self._incore = need < self.max_memory * .5
        self._ao_limit = self.max_memory * .8 - need if self._incore else self.max_memory * .3
        nao = self.mo_coeff[0].shape[0]
        npair = self.nkpts * (self.nkpts + 1) // 2
        if self.ao_time_reversal:
            npair = len(self._canonical_pairs())
        ao_mb = npair * naux * nao**2 * (8e-6 if self.ao_single else 16e-6)
        if self._ao_limit < self.ao_min_frac * ao_mb and not self._ao:
            self._ao_limit = 0.
        self._trim_cache()
        logger.debug(self, 'three-index (ov) integrals: %.0f MB for %d rows, %s',
                     need, nrows, 'in memory' if self._incore else 'in a temporary file')
        if not self._incore:
            self._h5 = lib.H5TmpFile()
        elif kept:
            self._rows = kept
            logger.debug(self, 'three-index (ov) integrals of %d rows taken from the previous orbital sets',
                         len(kept))
        return self

    def _rows_tr_setup(self):
        '''U matrices of :attr:`rows_time_reversal` (None if the mesh has no -k for some k
        or the orbitals of k and -k do not span conjugate spaces).'''
        m = self._minus_k()
        if any(x is None for x in m):
            return None
        if getattr(self, '_s1e', None) is None:
            cell = self.with_df.cell
            self._s1e = [numpy.asarray(s) for s in cell.pbc_intor('int1e_ovlp', hermi=1, kpts=self.kpts)]
        uo, uv = [], []
        for k in range(self.nkpts):
            for c, u in ((self._co, uo), (self._cv, uv)):
                if c[k].shape[1] != c[m[k]].shape[1]:
                    logger.debug(self, 'rows_time_reversal off: different numbers of orbitals at k and -k')
                    return None
                x = c[m[k]].T.dot(self._s1e[k]).dot(c[k])
                # (~1e-7 for the highest virtuals of a nearly linearly dependent basis)
                if x.size and abs(x.conj().T.dot(x) - numpy.eye(x.shape[1])).max() > 1e-5:
                    err = abs(x.conj().T.dot(x) - numpy.eye(x.shape[1])).max()
                    logger.debug(self, 'rows_time_reversal off: the orbitals of k-point %d and of -k '
                                 'do not span conjugate spaces (%.2e, %s)', k, err,
                                 'occ' if c is self._co else 'vir')
                    return None
                u.append(x)
        canon = [k <= m[k] for k in range(self.nkpts)]
        return {'uo_h': [numpy.ascontiguousarray(u.conj().T) for u in uo], 'uv': uv, 'canon': canon}

    def _tr_block(self, x, k1, k2):
        '''L(k1, k2) from x = L(-k1, -k2) (complex128 (naux, o, v)).'''
        rt = self._rt
        y = numpy.matmul(rt['uo_h'][k1], x.conj())
        return numpy.matmul(y, rt['uv'][k2])

    def _subset_rows(self, mo_coeff, occ, vir):
        '''Rows in memory of the new orbital sets cut from those of the previous call to
        :meth:`update`, if the orbitals are the same arrays and the new sets are subsets
        of the old ones (the window of a frozen environment after its full-space cycle);
        otherwise None.'''
        rows = self._rows
        old_c = getattr(self, 'mo_coeff', None)
        if not rows or old_c is None or len(old_c) != len(mo_coeff):
            return None
        if any(a is not b for a, b in zip(old_c, mo_coeff)):
            return None
        po, pv = [], []
        for o_new, o_old, v_new, v_old in zip(occ, self.occ, vir, self.vir):
            o_old, v_old = numpy.asarray(o_old), numpy.asarray(v_old)
            i = numpy.searchsorted(o_old, o_new) if len(o_old) else numpy.zeros(0, dtype=int)
            a = numpy.searchsorted(v_old, v_new) if len(v_old) else numpy.zeros(0, dtype=int)
            if (len(o_new) and (i.max() >= len(o_old) or (o_old[i] != o_new).any())) or \
               (len(v_new) and (a.max() >= len(v_old) or (v_old[a] != v_new).any())):
                return None
            po.append(i)
            pv.append(a)
        return {k: [numpy.ascontiguousarray(x[:, po[k]][:, :, pv[ka]]) for ka, x in enumerate(row)]
                for k, row in rows.items()}

    def _trim_cache(self):
        '''A cache shared with another object (ao_cache) may hold more than the limit of this
        one: drop the blocks added last until it fits (they are read again when needed).'''
        with self._lock:
            self._ao_mb = sum(x.nbytes for x in self._ao.values()) * 1e-6
            while self._ao and self._ao_mb > self._ao_limit:
                x = self._ao.pop(next(reversed(self._ao)))
                self._ao_mb -= x.nbytes * 1e-6

    def _minus_k(self):
        '''Index of -k in the mesh (None for a k-point whose partner is absent).'''
        if self._minus is None:
            b = self.with_df.cell.reciprocal_vectors()
            f = self.kpts.dot(numpy.linalg.inv(b))
            d = f[:, None, :] + f[None, :, :]
            d = numpy.abs(d - numpy.round(d)).sum(axis=2)
            self._minus = [int(numpy.argmin(r)) if r.min() < 1e-6 else None for r in d]
        return self._minus

    def _canonical(self, k1, k2):
        '''(a, b, op): L(k1, k2) = op(L(a, b)) with a <= b the pair that is read and cached;
        op 'n' (none), 'h' (conjugate transpose of mu nu), 'c' (conjugate), 't' (transpose).'''
        cands = [(k1, k2, 'n'), (k2, k1, 'h')]
        if self.ao_time_reversal:
            m = self._minus_k()
            if m[k1] is not None and m[k2] is not None:
                cands += [(m[k1], m[k2], 'c'), (m[k2], m[k1], 't')]
        # first by the pair, then without an operation if possible (a k-point equal to its -k)
        return min((c for c in cands if c[0] <= c[1]), key=lambda c: (c[0], c[1], 'nhct'.index(c[2])))

    def _canonical_pairs(self):
        nk = self.nkpts
        return {self._canonical(k1, k2)[:2] for k1 in range(nk) for k2 in range(k1, nk)}

    def _ao_pair(self, k1, k2, keep32=False):
        '''L^Q_{mu nu}(k1, k2) as a complex (naux, nao, nao) array (not to be modified);
        with keep32 a block cached in single precision is returned as it is.'''
        if self.ao_time_reversal:
            a, b, op = self._canonical(k1, k2)
            x = self._ao_read(a, b, keep32)
            if op == 'n':
                return x
            out = numpy.empty_like(x)
            if op == 'h':
                numpy.conjugate(x.transpose(0, 2, 1), out=out)
            elif op == 'c':
                numpy.conjugate(x, out=out)
            else:
                out[:] = x.transpose(0, 2, 1)
            return out
        if k1 <= k2:
            return self._ao_read(k1, k2, keep32)
        x = self._ao_read(k2, k1, keep32)
        out = numpy.empty_like(x)
        numpy.conjugate(x.transpose(0, 2, 1), out=out)
        return out

    def _ao_read(self, k1, k2, keep32=False):
        x = self._ao.get((k1, k2))
        if x is not None:
            return x.astype(numpy.complex128) if x.dtype == numpy.complex64 and not keep32 else x
        t0 = logger.perf_counter()
        nao = self.mo_coeff[0].shape[0]
        kpair = self.kpts[[k1, k2]]
        out = self._read_pair(kpair) if self.fast_read else None
        if out is None:
            out = []
            for lr, li, sign in self.with_df.sr_loop(kpair, compact=False):
                if sign != 1:
                    raise NotImplementedError('density fitting with a non-positive metric')
                out.append(lr + 1j * li)
            out = out[0] if len(out) == 1 else numpy.vstack(out)
        out = out.reshape(-1, nao, nao)
        keep = out
        if self.ao_single:
            keep = out.astype(numpy.complex64)
            out = keep if keep32 else keep.astype(numpy.complex128)
        self.t_ao += logger.perf_counter() - t0
        with self._lock:
            if (k1, k2) not in self._ao and self._ao_mb + keep.nbytes * 1e-6 < self._ao_limit:
                self._ao[k1, k2] = keep
                self._ao_mb += keep.nbytes * 1e-6
        return out

    def _read_pair(self, kpair):
        '''The (k1, k2) block of the GDF file in one read (None: use sr_loop).  Same data
        and unpacking as ``with_df.sr_loop(kpair, compact=False)`` for a 3D cell with a
        positive metric; a file with a negative-metric part ('<dataname>-') is left to
        sr_loop, which refuses it.'''
        df_ = self.with_df
        if not isinstance(df_._cderi, str) or df_.cell.dimension != 3:
            return None
        from pyscf.pbc.df.df import _load3c
        from pyscf.pbc.lib.kpts_helper import is_zero
        with self._lock:
            if self._reader is None:
                import h5py
                with h5py.File(df_._cderi, 'r') as f:
                    if df_._dataname + '-' in f:
                        self.fast_read = False
                        return None
                ctx = _load3c(df_._cderi, df_._dataname)
                self._reader = (ctx, ctx.__enter__())
            getitem = self._reader[1]
            kpti, kptj = kpair
            j3c = getitem(kpti, kptj)
            lpq = numpy.asarray(j3c[0:j3c.shape[0]])
        nao = self.mo_coeff[0].shape[0]
        if is_zero(kpair):
            lr = numpy.asarray(lpq.real)
            if lr.shape[1] != nao**2:
                lr = lib.unpack_tril(lr).reshape(-1, nao**2)
            return lr.astype(numpy.complex128)
        if is_zero(kpti - kptj) and lpq.shape[1] != nao**2:
            lr = lib.unpack_tril(numpy.asarray(lpq.real, order='C')).reshape(-1, nao**2)
            li = lib.unpack_tril(numpy.asarray(lpq.imag, order='C'), lib.ANTIHERMI).reshape(-1, nao**2)
            return lr + 1j * li
        return numpy.asarray(lpq, dtype=numpy.complex128)

    def close(self):
        '''Close the file handle of :meth:`_read_pair` (it is reopened when needed).'''
        with self._lock:
            if self._reader is not None:
                self._reader[0].__exit__(None, None, None)
                self._reader = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _half(self, lpq, k2, cols=None):
        c = numpy.ascontiguousarray(self.mo_coeff[k2] if cols is None else cols)
        naux, nao = lpq.shape[:2]
        if c.shape[1] == 0:
            return numpy.zeros((naux, nao, 0), dtype=numpy.complex128)
        return lib.dot(lpq.reshape(naux * nao, nao), c).reshape(naux, nao, c.shape[1])

    @staticmethod
    def _left(c, half):
        '''sum_p conj(c[p,i]) half[L,p,q] -> [L,i,q]'''
        naux, nao, ncol = half.shape
        nc = c.shape[1]
        if nc == 0 or ncol == 0:
            return numpy.zeros((naux, nc, ncol), dtype=numpy.complex128)
        # one matrix product; a general einsum over complex arrays does not use BLAS
        # a slice of a wider array can reshape to a strided view that zdot refuses
        h = numpy.ascontiguousarray(half.transpose(1, 0, 2).reshape(nao, naux * ncol))
        out = lib.dot(c.conj().T, h).reshape(nc, naux, ncol)
        return numpy.ascontiguousarray(out.transpose(1, 0, 2))

    @staticmethod
    def _first(c, lpq):
        '''sum_mu conj(c[mu,i]) L[Q,mu,nu] -> [Q,i,nu]'''
        naux, nao = lpq.shape[:2]
        nc = c.shape[1]
        if nc == 0:
            return numpy.zeros((naux, 0, nao), dtype=numpy.complex128)
        h = numpy.ascontiguousarray(lpq.transpose(1, 0, 2)).reshape(nao, naux * nao)
        out = lib.dot(numpy.ascontiguousarray(c.conj().T), h).reshape(nc, naux, nao)
        return numpy.ascontiguousarray(out.transpose(1, 0, 2))

    def _sandwich(self, lpq, c1, c2):
        '''sum_{mu nu} conj(c1[mu,p]) L^Q_{mu nu} c2[nu,q] -> [Q,p,q], contracting the
        narrower coefficient matrix first (naux nao^2 min(n1, n2) operations instead of
        naux nao^2 n2: the occupied side of an (ov) block is the narrow one).'''
        naux, nao = lpq.shape[:2]
        n1, n2 = c1.shape[1], c2.shape[1]
        if n1 == 0 or n2 == 0:
            return numpy.zeros((naux, n1, n2), dtype=numpy.complex128)
        if n1 >= n2:
            return self._left(c1, self._half(lpq, None, c2))
        x = self._first(c1, lpq)
        return lib.dot(x.reshape(naux * n1, nao), numpy.ascontiguousarray(c2)).reshape(naux, n1, n2)

    def row(self, k):
        '''List over k' of L^Q_ia(k, k') with shape (naux, nocc_k, nvir_k').'''
        rt = self._rt
        if rt is not None and not rt['canon'][k]:
            m = self._minus
            base = self.row(m[k])
            return [self._tr_block(base[m[kk]], k, kk) for kk in range(self.nkpts)]
        if k in self._rows:
            if self.single_precision:
                return [x.astype(numpy.complex128) for x in self._rows[k]]
            return self._rows[k]
        if self._h5 is not None and str(k) in self._h5:
            grp = self._h5[str(k)]
            return [grp[str(ka)][()].astype(numpy.complex128) for ka in range(self.nkpts)]
        out = []
        for ka in range(self.nkpts):
            lpq = self._ao_pair(k, ka)
            t0 = logger.perf_counter()
            out.append(self._sandwich(lpq, self._co[k], self._cv[ka]))
            self.t_mo += logger.perf_counter() - t0
        self._store(k, out)
        return out

    def build_rows(self, with_k=False):
        '''Compute and store all rows in one pass over the AO tensors.

        With ``with_k`` the exchange matrices of the closed-shell determinant
        of the occupied orbitals,

            K_{mu nu}(k) = 2/Nk sum_{k'} sum_{Q,i} L^Q_{mu i}(k,k') conj(L^Q_{nu i}(k,k')),

        are accumulated from the same AO tensors and returned (AO basis, the
        convention of PySCF, without the correction for the divergence of the
        exchange); otherwise None.  The integrals of a large mesh do not fit
        in the file cache, so that every pass over them is a pass over the
        disk: this saves the pass of the Hartree-Fock exchange.
        '''
        nk = self.nkpts
        vk = None
        if with_k:
            if self._nocc is None:
                raise ValueError('update() was called without nocc')
            nao = self.mo_coeff[0].shape[0]
            vk = numpy.zeros((nk, nao, nao), dtype=numpy.complex128)
            c_occ = [numpy.ascontiguousarray(c[:, :n]) for c, n in zip(self.mo_coeff, self._nocc)]
        co, cv = self._co, self._cv
        if self.compute32:
            c64 = numpy.complex64
            co = [numpy.ascontiguousarray(c, dtype=c64) for c in co]
            cv = [numpy.ascontiguousarray(c, dtype=c64) for c in cv]
            if with_k:
                c_occ = [c.astype(c64) for c in c_occ]
        rt = self._rt
        def one(k):
            done = k in self._rows or (self._h5 is not None and str(k) in self._h5)
            done = done or (rt is not None and not rt['canon'][k])   # obtained from the row of -k
            if done and not with_k:
                return
            out = []
            for ka in range(nk):
                lpq = self._ao_pair(k, ka, keep32=self.compute32)
                t0 = logger.perf_counter()
                if self.compute32:
                    lpq = lpq.astype(numpy.complex64, copy=False)
                k_cols = with_k and c_occ[ka].shape[1] > 0
                if not done:
                    # occupied side first (see _sandwich)
                    out.append(self._sandwich(lpq, co[k], cv[ka]))
                if k_cols:
                    half = self._half(lpq, ka, c_occ[ka])
                    naux, nao, nocc = half.shape
                    # (with one occupied band the reshape is a strided view)
                    half = numpy.ascontiguousarray(half.transpose(1, 0, 2).reshape(nao, naux * nocc))
                    vk[k] += lib.dot(half, half.conj().T)
                self.t_mo += logger.perf_counter() - t0
            if not done:
                self._store(k, out)

        # every row k (and vk[k]) is independent of the others
        nthreads = max(1, min(int(self.threads or 1), nk))
        if nthreads == 1:
            for k in range(nk):
                one(k)
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(nthreads) as pool:
                list(pool.map(one, range(nk)))
        if with_k:
            vk *= 2. / nk
        return vk

    def _store(self, k, out):
        store = [x.astype(numpy.complex64) for x in out] if self.single_precision else out
        if self._incore:
            self._rows[k] = store
        else:
            with self._lock:
                grp = self._h5.create_group(str(k))
                for ka, x in enumerate(store):
                    grp[str(ka)] = x

    def ov(self, k1, k2):
        '''L^Q_ia(k1, k2) for one pair of k-points.'''
        rt = self._rt
        if rt is not None and not rt['canon'][k1]:
            m = self._minus
            return self._tr_block(self.ov(m[k1], m[k2]), k1, k2)
        if k1 in self._rows:
            return self._rows[k1][k2].astype(numpy.complex128, copy=False)
        if self._h5 is not None and str(k1) in self._h5:
            return self._h5[str(k1)][str(k2)][()].astype(numpy.complex128)
        return self.row(k1)[k2]

    def block(self, k1, k2, c1, c2):
        '''sum_{mu nu} conj(c1[mu,p]) L^Q_{mu nu}(k1, k2) c2[nu,q] -> [Q,p,q]'''
        lpq = self._ao_pair(k1, k2)
        t0 = logger.perf_counter()
        out = self._sandwich(lpq, c1, c2)
        self.t_mo += logger.perf_counter() - t0
        return out

    def right(self, kj, kb):
        '''L^Q_jp(kj, kb) and L^Q_pb(kj, kb): correlated occupied j, correlated
        virtual b and a general orbital index p.'''
        lpq = self._ao_pair(kj, kb)
        t0 = logger.perf_counter()
        half = self._half(lpq, kb)
        l_og = self._left(self._co[kj], half)
        l_gv = self._left(self.mo_coeff[kj], half[:, :, self.vir[kb]])
        self.t_mo += logger.perf_counter() - t0
        return l_og, l_gv
