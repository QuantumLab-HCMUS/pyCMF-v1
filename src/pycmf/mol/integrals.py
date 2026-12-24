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
Two-electron integrals needed by OBMP2 for molecules.

Only three kinds of MO integrals enter the correlation potential,

    (ia|jb),   (ia|pb),   (ia|jp),       p = any orbital,

so the full (pq|rs) tensor is never built.  Two backends share one interface:

``IncoreInts``
    exact four-centre integrals.  The first pair is transformed once per
    spin channel and iteration, (ia|mu nu); the second pair is transformed on
    demand.
``DFInts``
    density-fitted integrals, (ia|jb) ~ sum_Q B^Q_ia B^Q_jb.

The interface consists of ``update(mo_coeff, nocc)``, ``ovov(x, y)`` and
``first_order(tbar)``, the latter returning the amplitude-linear part of the
correlation potential (see :mod:`pycmf.mol.bch`).
'''

import numpy
from pyscf import ao2mo, df, lib
from pyscf.ao2mo import _ao2mo


class _IntsBase:
    def __init__(self, mp):
        self.mol = mp.mol
        self.max_memory = mp.max_memory
        self.verbose = mp.verbose
        self.stdout = mp.stdout
        self.mo_coeff = self.nocc = self.nmo = None

    def _set_orbitals(self, mo_coeff, nocc):
        self.mo_coeff = [numpy.asarray(c, order='F') for c in mo_coeff]
        self.nocc = list(nocc)
        self.nmo = [c.shape[1] for c in mo_coeff]

    def _shape_ovov(self, x, y):
        return (self.nocc[x], self.nmo[x] - self.nocc[x],
                self.nocc[y], self.nmo[y] - self.nocc[y])


class IncoreInts(_IntsBase):
    '''Exact integrals held in memory.'''

    def __init__(self, mp):
        _IntsBase.__init__(self, mp)
        eri = getattr(mp._scf, '_eri', None)
        # number of basis functions from the orbitals, so that mean-field
        # objects with user-defined integrals (mf._eri) are supported
        nao = numpy.asarray(mp.mo_coeff).shape[-2]
        if eri is None:
            nao_pair = nao * (nao + 1) // 2
            # 8-fold packed integrals plus their 4-fold copy, 8 bytes each
            if nao_pair**2 * 12 / 1e6 > self.max_memory:
                raise RuntimeError(
                    'The AO integrals do not fit in max_memory (%d MB).  Use density '
                    'fitting: pycmf.OBMP2(mf).density_fit().' % self.max_memory)
            eri = self.mol.intor('int2e', aosym='s8')
        self._eri = ao2mo.restore(4, eri, nao)
        self._half = None

    def update(self, mo_coeff, nocc):
        '''(ia|mu nu) for every spin channel, packed in the AO pair.'''
        self._set_orbitals(mo_coeff, nocc)
        self._half = []
        for c, n in zip(self.mo_coeff, self.nocc):
            if n == 0 or n == c.shape[1]:
                self._half.append(numpy.zeros((0, self._eri.shape[1])))
            else:
                self._half.append(
                    ao2mo.incore.half_e1(self._eri, (c[:, :n], c[:, n:]), compact=False))
        return self

    def _e2(self, x, y, i0, i1, j0, j1):
        out = _ao2mo.nr_e2(self._half[x], self.mo_coeff[y], (i0, i1, j0, j1), aosym='s2')
        return out.reshape(self.nocc[x], self.nmo[x] - self.nocc[x], i1 - i0, j1 - j0)

    def ovov(self, x, y):
        return self._e2(x, y, 0, self.nocc[y], self.nocc[y], self.nmo[y])

    def full(self, x, y):
        '''All MO integrals (pq|rs), p, q of channel x and r, s of channel y
        (only for the W term, :mod:`pycmf.mol.bch_w`).'''
        cx, cy = self.mo_coeff[x], self.mo_coeff[y]
        eri = ao2mo.incore.general(self._eri, (cx, cx, cy, cy), compact=False)
        return eri.reshape(self.nmo[x], self.nmo[x], self.nmo[y], self.nmo[y])

    def first_order(self, tbar, weight=1.):
        '''Amplitude-linear two-electron terms.

        Args:
            tbar : dict {(x, y): tbar[i,a,k,l]} of antisymmetrised amplitudes
            weight : weight of the scalar term (2 for a restricted reference)
        Returns:
            c0, [c1 per channel] with

                c1[y][p,k] += 2 (ia|pl) tbar[ia,kl]
                c1[y][p,l] -= 2 (ia|kp) tbar[ia,kl]
                c0         -=   (ia|kl) tbar[ia,kl]
        '''
        c0 = 0.
        c1 = [numpy.zeros((n, n)) for n in self.nmo]
        for (x, y), tb in tbar.items():
            no, nmo = self.nocc[y], self.nmo[y]
            ovgv = self._e2(x, y, 0, nmo, no, nmo)
            c1[y][:, :no] += 2 * lib.einsum('iapl,iakl->pk', ovgv, tb)
            c0 -= weight * numpy.dot(ovgv[:, :, :no].ravel(), tb.ravel())
            ovgv = None
            ovog = self._e2(x, y, 0, no, 0, nmo)
            c1[y][:, no:] -= 2 * lib.einsum('iakp,iakl->pl', ovog, tb)
            ovog = None
        return c0, c1


class DFInts(_IntsBase):
    '''Density-fitted integrals; three-index MO tensors are held in memory.

    By default only the occupied-virtual block B^Q_ia is stored, reducing
    memory from O(N_aux * N^2) to O(N_aux * o * v).  The general-index
    tensors needed in ``first_order`` are built on the fly from the AO
    three-index integrals.
    '''

    def __init__(self, mp):
        _IntsBase.__init__(self, mp)
        self.with_df = mp.with_df
        self._bov_arr = None  # (naux, nocc*nvir) per channel

    def update(self, mo_coeff, nocc):
        '''B^Q_ia (occupied-virtual) per spin channel.'''
        self._set_orbitals(mo_coeff, nocc)
        naux = self.with_df.get_naoaux()
        nchan = len(self.nmo)
        self._bov_arr = []
        for s in range(nchan):
            o, n = self.nocc[s], self.nmo[s]
            self._bov_arr.append(numpy.empty((naux, o * (n - o))))
        p0 = 0
        for eri1 in self.with_df.loop():
            p1 = p0 + eri1.shape[0]
            for s in range(nchan):
                c, n, o = self.mo_coeff[s], self.nmo[s], self.nocc[s]
                if o == 0 or o == n:
                    continue
                self._bov_arr[s][p0:p1] = _ao2mo.nr_e2(
                    eri1, c, (0, o, o, n), aosym='s2').reshape(p1 - p0, o * (n - o))
            p0 = p1
        return self

    def rotate_virtuals(self, mo_coeff, rot):
        '''New orbitals that differ from the current ones by a rotation
        ``rot[s]`` (v, v) of the virtual orbitals: B^Q_ia is rotated instead
        of transformed again from the AO basis.'''
        for s, r in enumerate(rot):
            o, n = self.nocc[s], self.nmo[s]
            if o == 0 or o == n:
                continue
            b = self._bov_arr[s]
            self._bov_arr[s] = lib.dot(b.reshape(-1, n - o), r).reshape(b.shape)
        self._set_orbitals(mo_coeff, self.nocc)
        return self

    def _bov(self, s):
        return self._bov_arr[s]

    def ovov(self, x, y):
        return lib.dot(self._bov(x).T, self._bov(y)).reshape(self._shape_ovov(x, y))

    def full(self, x, y):
        '''All MO integrals (pq|rs), see :meth:`IncoreInts.full`.'''
        nx, ny = self.nmo[x], self.nmo[y]
        out = numpy.zeros((nx * nx, ny * ny))
        for eri1 in self.with_df.loop():
            bx = _ao2mo.nr_e2(eri1, self.mo_coeff[x], (0, nx, 0, nx), aosym='s2')
            by = bx if x == y else _ao2mo.nr_e2(eri1, self.mo_coeff[y], (0, ny, 0, ny),
                                                aosym='s2')
            lib.dot(bx.T, by, 1, out, 1)
        return out.reshape(nx, nx, ny, ny)

    def first_order(self, tbar, weight=1.):
        ms = []
        for y in range(len(self.nmo)):
            no, nv = self.nocc[y], self.nmo[y] - self.nocc[y]
            m = None
            for (x, yy), tb in tbar.items():
                if yy != y or tb.size == 0:
                    continue
                mx = lib.dot(self._bov(x), tb.reshape(-1, no * nv))
                m = mx if m is None else m + mx
            ms.append(m)
        return self.first_order_from_m(ms, weight)

    def first_order_from_m(self, ms, weight=1., ncore=None, nva=None):
        '''``first_order`` from m^Q_kl = sum_{x,ia} B^Q_ia tbar[ia,kl], given as
        one (naux, o*v) array (or None) per spin channel y.  Used by the
        Laplace path (:mod:`pycmf.mol.laplace`), which builds m without the
        amplitudes.

        With ``ncore`` and ``nva`` (per channel), m holds only the active
        occupied orbitals k >= ncore and the first nva virtual orbitals l
        (naux, (o - ncore) * nva), and the work scales with the active
        dimensions.'''
        c0 = 0.
        c1 = [numpy.zeros((n, n)) for n in self.nmo]
        # c1[p,k] += 2 sum_Ql B^Q_pl m^Q_kl and c1[p,l] -= 2 sum_Qk B^Q_kp m^Q_kl
        # through the AO basis: with X^Q = [C_v m^Q.T | -C_o m^Q] (nao, n),
        # c1 += 2 C^T sum_Q L^Q X^Q, one GEMM per chunk of L; all spin
        # channels in one pass over the AO three-index tensor
        work = []
        nao = self.mo_coeff[0].shape[0]
        for y, m in enumerate(ms):
            if m is None:
                continue
            k0 = 0 if ncore is None else ncore[y]
            nmo_v = self.nmo[y] - self.nocc[y]
            no = self.nocc[y] - k0
            nv = nmo_v if nva is None else nva[y]
            bov = self._bov(y)
            if k0 or nv != nmo_v:
                bov = bov.reshape(-1, self.nocc[y], nmo_v)[:, k0:, :nv]
            c0 -= weight * numpy.dot(bov.ravel(), m.ravel())
            c = self.mo_coeff[y]
            n0 = self.nocc[y]
            work.append((y, k0, n0, no, nv, m.reshape(-1, no, nv),
                         numpy.ascontiguousarray(c[:, n0:n0 + nv]),
                         numpy.ascontiguousarray(c[:, k0:n0]),
                         numpy.zeros((nao, no)), numpy.zeros((nao, nv))))
        if not work:
            return c0, c1
        naux = work[0][5].shape[0]
        mem = max(200., self.max_memory - lib.current_memory()[0]) * .5e6 / 8
        nx = max(w[3] + w[4] for w in work)
        blksize = max(1, min(naux, int(mem / (2 * nao * nao + nao * nx))))
        p0 = 0
        for eri1 in self.with_df.loop(blksize):
            p1 = p0 + eri1.shape[0]
            nq = p1 - p0
            low = lib.unpack_tril(eri1).reshape(nq * nao, nao)
            for y, k0, n0, no, nv, m, cv, co, y_occ, y_vir in work:
                x = numpy.matmul(cv, m[p0:p1].transpose(0, 2, 1))     # (nq, nao, no)
                lib.dot(low.T, x.reshape(nq * nao, no), 1, y_occ, 1)
                x = numpy.matmul(co, m[p0:p1])                        # (nq, nao, nv)
                lib.dot(low.T, x.reshape(nq * nao, nv), -1, y_vir, 1)
                x = None
            low = None
            p0 = p1
        for y, k0, n0, no, nv, m, cv, co, y_occ, y_vir in work:
            c = self.mo_coeff[y]
            c1[y][:, k0:n0] += 2 * lib.dot(c.T, y_occ)
            c1[y][:, n0:n0 + nv] += 2 * lib.dot(c.T, y_vir)
        return c0, c1


def make_df(mp, auxbasis=None):
    '''Density-fitting object for the correlation part (RI-C auxiliary basis
    by default, as in :mod:`pyscf.mp.dfmp2`).'''
    with_df = df.DF(mp.mol)
    with_df.max_memory = mp.max_memory
    with_df.stdout = mp.stdout
    with_df.verbose = mp.verbose
    if auxbasis is None:
        auxbasis = df.make_auxbasis(mp.mol, mp2fit=True)
    with_df.auxbasis = auxbasis
    return with_df
