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
Correlation potential of OBMP2 with k-point sampling (closed shell).

The working equations are those of :mod:`pycmf.mol.bch`, spin-summed and
with crystal momentum conservation.  For the four k-points (ki, ka, kj, kb)
of a double excitation ia -> jb,

    g[i,a,j,b]    = (ia|jb) / Nk
    t[i,a,j,b]    = conj(g[i,a,j,b]) / (e_i - e_a + e_j - e_b - shift)
    tbar[i,a,j,b] = alpha t[i,a,j,b] - beta t[i,b,j,a]

with alpha = (c_ss + c_os)/2 and beta = c_ss/2 in the terms linear in the
amplitudes, and the squares of c_ss, c_os in the quadratic terms (the same
convention as the spin blocks of :mod:`pycmf.core.amplitudes`).

Organisation of the sums
------------------------
The potential is accumulated in two kinds of terms.  "j terms" carry their
free indices on the k-point kj, "b terms" on kb.  The terms that the original
formulation attaches to ki and ka are rewritten with the pair symmetry
t[i,a,j,b] = t[j,b,i,a], so that every term is of one of the two kinds.

* kj runs over the irreducible k-points only.  The j terms are then complete
  for these k-points, and the b terms are partial sums that are completed by
  the group average of :class:`pycmf.pbc.ksymm.KSymmetry`.
* For a pair (kj, ki) the loop over ka builds the integrals from three-index
  tensors, the amplitudes, and the intermediate

      N^Q[j,b](kb) = sum_{ki} sum_{ia} L^Q[i,a](ki,ka) tbar[i,a,j,b],

  which replaces all the integrals with a general orbital index:

      sum_{ia} tbar[i,a,j,b] (ia|pb) = sum_Q N^Q[j,b] L^Q[p,b].

Little group of kj.  The operations that leave kj fixed map the quadruple
(ki, ka, kj, kb) on (g ki, g ka, kj, g kb).  When this group is large enough,
kb runs over one representative of every orbit only (all ki, with
ka = ki + kb - kj), and every contribution is weighted by the size of the
orbit.  The b terms are then completed by the same group average as before;
the j terms of kj are completed by the average over the little group, which
is what the group average gives for an operator placed at kj alone with the
weight of the star of kj.  Both averages use the exact transformation
matrices of the orbitals, so that the result does not depend on the
reduction.  The exchange partner (ki, kb, kj, ka) of a quadruple is not
generally a representative, so that its integrals are not shared in this
mode; the reduction is used only when it saves work.

No four-index quantity is stored beyond the amplitudes of one k-point
quadruple.  The loop over ki is distributed with MPI when available.
'''

import numpy
from pyscf.lib import logger

from pycmf.core import mpi


def _denominator(e_ia, e_jb, shift, kappa=0.):
    '''Energy denominators e_i - e_a + e_j - e_b - shift.  With ``kappa`` > 0 the
    effective denominator e / (1 - exp(kappa e)) of the kappa-regularized amplitudes
    t = conj(g) (1 - exp(kappa e)) / e (Lee and Head-Gordon, e < 0).'''
    e = e_ia[:, :, None, None] + e_jb[None, None, :, :] - shift
    if kappa:
        e /= -numpy.expm1(kappa * e)
    return e


def _ovov(l_ia, l_jb, scale):
    '''scale * sum_Q L[Q,i,a] L[Q,j,b]'''
    naux = l_ia.shape[0]
    shape = l_ia.shape[1:] + l_jb.shape[1:]
    if 0 in shape:
        return numpy.zeros(shape, dtype=numpy.complex128)
    g = numpy.dot(l_ia.reshape(naux, shape[0] * shape[1]).T, l_jb.reshape(naux, shape[2] * shape[3]))
    g *= scale
    return g.reshape(shape)


def kb_orbits(sym, kj):
    '''Orbits of the k-points kb under the operations that leave kj fixed.

    Returns:
        list of (kb, orbit size), one representative per orbit
    '''
    nk = sym.nkpts
    if sym.trivial:
        return [(k, 1) for k in range(nk)]
    rep = numpy.arange(nk)
    for s in sym._ops:
        if sym._k2opk[kj, s] == kj:
            rep = numpy.minimum(rep, numpy.asarray(sym._k2opk[:, s], dtype=numpy.int64))
    reps, counts = numpy.unique(rep, return_counts=True)
    return [(int(r), int(c)) for r, c in zip(reps, counts)]


class _Sums:
    '''Accumulators of one evaluation of the correlation potential.'''

    def __init__(self, sym, nmo, occ, vir):
        nk = sym.nkpts
        no = [len(x) for x in occ]
        nv = [len(x) for x in vir]
        z = lambda *shape: numpy.zeros(shape, dtype=numpy.complex128)
        ibz = sym.ibz2bz
        # complete sums on the irreducible k-points
        self.cb = [z(nmo[k], no[k]) for k in ibz]      # [p,j]
        self.coo = [z(no[k], no[k]) for k in ibz]      # [l,j]
        self.y1 = [z(nv[k], no[k]) for k in ibz]       # [b,j]
        self.y4 = [z(no[k], no[k]) for k in ibz]       # [l,j]
        # partial sums on all k-points
        self.pa = [z(nv[k], nmo[k]) for k in range(nk)]  # [b,p]
        self.pvv = [z(nv[k], nv[k]) for k in range(nk)]  # [b,d]
        self.y5 = [z(nv[k], nv[k]) for k in range(nk)]   # [b,d]
        self.c0 = numpy.zeros(2)                         # first and second order

    _lists = ('cb', 'coo', 'y1', 'y4', 'pa', 'pvv', 'y5')

    def reduce(self):
        if mpi.comm is None:
            return self
        arrays = [self.c0]
        for name in self._lists:
            arrays += getattr(self, name)
        out = mpi.allreduce(arrays)
        self.c0 = out[0].real
        p = 1
        for name in self._lists:
            n = len(getattr(self, name))
            setattr(self, name, out[p:p + n])
            p += n
        return self


#: batch the quadruples of one (ki, kj) when c_ss = 0 (same sums as _triple, order of additions differs)
BATCH = True


def _triple(sums, i_ibz, weight, kb, li_a, g, gx, e, fock_blocks, coef, nq, second, diag_fov,
            jweight=1.):
    '''Terms of one k-point quadruple (ki, ka, kj, kb).

    g = (ia|jb)/Nk [i,a,j,b];  gx = (ib|ja)/Nk as [i,b,j,a] or None.
    ``weight`` multiplies the energy and the b terms, ``jweight`` the j terms.

    All contractions are written as matrix products of reshaped arrays: for
    small blocks the overhead of a general einsum would dominate, for large
    ones every product is a single BLAS call.
    '''
    (a1, b1), (a2, b2) = coef
    no_i, nv_a, no_j, nv_b = g.shape
    if g.size == 0:
        return
    n_ia, n_jb = no_i * nv_a, no_j * nv_b
    t = g / e
    numpy.conj(t, out=t)
    if gx is None:
        tx = None
        tb1 = t * a1 if a1 != 1 else t
    else:
        tx = gx.transpose(0, 3, 2, 1) / e
        numpy.conj(tx, out=tx)
        tb1 = a1 * t - b1 * tx

    # ---- terms linear in the amplitudes
    sums.c0[0] -= 4 * weight * numpy.dot(tb1.ravel(), g.ravel()).real
    naux = li_a.shape[0]
    m = numpy.dot(li_a.reshape(naux, n_ia), tb1.reshape(n_ia, n_jb)).reshape(naux, no_j, nv_b)
    if kb in nq:
        nq[kb] += m
    else:
        nq[kb] = m
    if diag_fov is not None:
        # ki == ka: singles-like term f_ia tbar
        y = numpy.dot(diag_fov.ravel(), tb1.reshape(n_ia, n_jb))
        sums.y1[i_ibz] += (2 * jweight) * y.reshape(no_j, nv_b).T
    if not second:
        return

    # ---- terms quadratic in the amplitudes; tbc = conj(tbar)
    if (a1, b1) == (a2, b2):
        tbc = tb1.conj()
    elif tx is None:
        tbc = a2 * t.conj()
    else:
        tbc = a2 * t.conj() - b2 * tx.conj()
    foo_i, foo_j, fvv_a, fvv_b = fock_blocks
    # y2[i,a,l,b] = sum_c f_vv(a)[c,a] tbc[i,c,l,b]
    y2 = numpy.dot(fvv_a.T, tbc.transpose(1, 0, 2, 3).reshape(nv_a, no_i * n_jb))
    y2 = y2.reshape(nv_a, no_i, no_j, nv_b).transpose(1, 0, 2, 3)
    # y3[i,a,l,b] = sum_k f_oo(i)[i,k] tbc[k,a,l,b]
    y3 = numpy.dot(foo_i, tbc.reshape(no_i, nv_a * n_jb)).reshape(g.shape)
    y3 -= y2
    y2 = None
    sums.c0[1] += 4 * weight * numpy.dot(y3.ravel(), t.ravel()).real
    # y3 now holds  f_oo(i) tbar - f_vv(a) tbar
    # xj[i,a,l,b] = sum_c tbc[i,a,l,c] f_vv(b)[c,b] - y3
    xj = numpy.dot(tbc.reshape(n_ia * no_j, nv_b), fvv_b).reshape(g.shape)
    xj -= y3
    # [l,j] <- sum_{iab} x[i,a,l,b] t[i,a,j,b]
    t_j = t.reshape(n_ia, no_j, nv_b).transpose(1, 0, 2).reshape(no_j, n_ia * nv_b)
    x_j = xj.reshape(n_ia, no_j, nv_b).transpose(1, 0, 2).reshape(no_j, n_ia * nv_b)
    sums.coo[i_ibz] += jweight * numpy.dot(x_j, t_j.T)
    xj = x_j = None
    # y3[i,a,j,d] += sum_k f_oo(j)[j,k] tbc[i,a,k,d]
    z = numpy.dot(foo_j, tbc.transpose(2, 0, 1, 3).reshape(no_j, n_ia * nv_b))
    y3 += z.reshape(no_j, no_i, nv_a, nv_b).transpose(1, 2, 0, 3)
    z = None
    # [b,d] <- sum_{iaj} t[i,a,j,b] x[i,a,j,d]
    t_b = t.reshape(n_ia * no_j, nv_b)
    sums.pvv[kb] += weight * numpy.dot(t_b.T, y3.reshape(n_ia * no_j, nv_b))
    y3 = None
    tb_j = tbc.reshape(n_ia, no_j, nv_b).transpose(1, 0, 2).reshape(no_j, n_ia * nv_b)
    sums.y4[i_ibz] += jweight * numpy.dot(tb_j, t_j.T)
    sums.y5[kb] += weight * numpy.dot(t_b.T, tbc.reshape(n_ia * no_j, nv_b))


def _triple_batch(sums, i_ibz, items, coef, nq, second, foo_i, foo_j, row_i, row_j, e_o_i, e_o_j, e_v, f_vv,
                  f_ov_i, ki, nk, shift, kappa=0.):
    '''_triple for many quadruples (ki, ka, kj, kb) of one (ki, kj) at once, c_ss = 0 (no exchange),
    first-order amplitudes. items: list of (ka, kb, weight, jweight), all with the same block shapes.
    Same sums as calling _triple once per item (only the order of the additions differs).'''
    (a1, b1), (a2, b2) = coef
    assert b1 == 0 and b2 == 0
    kas = [it[0] for it in items]
    kbs = [it[1] for it in items]
    w = numpy.array([it[2] for it in items])
    jw = numpy.array([it[3] for it in items])
    B = len(items)
    cdt = numpy.complex64 if COMPUTE32 else numpy.complex128
    rdt = numpy.float32 if COMPUTE32 else numpy.float64
    la = numpy.stack([row_i[ka] for ka in kas]).astype(cdt, copy=False)   # (B, naux, o_i, v_a)
    lb = numpy.stack([row_j[kb] for kb in kbs]).astype(cdt, copy=False)   # (B, naux, o_j, v_b)
    if COMPUTE32:
        foo_i, foo_j, f_ov_i = foo_i.astype(cdt), foo_j.astype(cdt), f_ov_i.astype(cdt)
    _, naux, no_i, nv_a = la.shape
    no_j, nv_b = lb.shape[2:]
    n_ia, n_jb = no_i * nv_a, no_j * nv_b
    g = numpy.matmul(la.reshape(B, naux, n_ia).transpose(0, 2, 1), lb.reshape(B, naux, n_jb)) * (1. / nk)
    g = g.reshape(B, no_i, nv_a, no_j, nv_b)
    e = numpy.stack([_denominator(e_o_i[:, None] - e_v[ka], e_o_j[:, None] - e_v[kb], shift, kappa)
                     for ka, kb in zip(kas, kbs)])
    numpy.reciprocal(e, out=e)
    t = g * e.astype(rdt, copy=False)
    numpy.conj(t, out=t)
    tb1 = t * a1 if a1 != 1 else t
    sums.c0[0] -= 4 * numpy.dot(w, numpy.einsum('bx,bx->b', tb1.reshape(B, -1), g.reshape(B, -1)).real)
    m = numpy.matmul(la.reshape(B, naux, n_ia), tb1.reshape(B, n_ia, n_jb)).reshape(B, naux, no_j, nv_b)
    for x, kb in enumerate(kbs):
        if kb in nq:
            nq[kb] += m[x]
        else:
            nq[kb] = m[x].astype(numpy.complex128)
    for x, ka in enumerate(kas):
        if ka == ki:
            y = numpy.dot(f_ov_i.ravel(), tb1[x].reshape(n_ia, n_jb))
            sums.y1[i_ibz] += (2 * jw[x]) * y.reshape(no_j, nv_b).T
    if not second:
        return
    tbc = tb1.conj() if (a1, b1) == (a2, b2) else a2 * t.conj()
    fvv_a = numpy.stack([f_vv[ka] for ka in kas]).astype(cdt, copy=False)
    fvv_b = numpy.stack([f_vv[kb] for kb in kbs]).astype(cdt, copy=False)
    y2 = numpy.matmul(fvv_a.transpose(0, 2, 1), tbc.transpose(0, 2, 1, 3, 4).reshape(B, nv_a, no_i * n_jb))
    y2 = y2.reshape(B, nv_a, no_i, no_j, nv_b).transpose(0, 2, 1, 3, 4)
    y3 = numpy.matmul(foo_i, tbc.reshape(B, no_i, nv_a * n_jb)).reshape(g.shape)
    y3 -= y2
    y2 = None
    sums.c0[1] += 4 * numpy.dot(w, numpy.einsum('bx,bx->b', y3.reshape(B, -1), t.reshape(B, -1)).real)
    xj = numpy.matmul(tbc.reshape(B, n_ia * no_j, nv_b), fvv_b).reshape(g.shape)
    xj -= y3
    t_j = t.reshape(B, n_ia, no_j, nv_b).transpose(0, 2, 1, 3).reshape(B, no_j, n_ia * nv_b)
    x_j = xj.reshape(B, n_ia, no_j, nv_b).transpose(0, 2, 1, 3).reshape(B, no_j, n_ia * nv_b)
    sums.coo[i_ibz] += numpy.einsum('b,bij->ij', jw, numpy.matmul(x_j, t_j.transpose(0, 2, 1)))
    xj = x_j = None
    z = numpy.matmul(foo_j, tbc.transpose(0, 3, 1, 2, 4).reshape(B, no_j, n_ia * nv_b))
    y3 += z.reshape(B, no_j, no_i, nv_a, nv_b).transpose(0, 2, 3, 1, 4)
    z = None
    t_b = t.reshape(B, n_ia * no_j, nv_b)
    pv = numpy.matmul(t_b.transpose(0, 2, 1), y3.reshape(B, n_ia * no_j, nv_b))
    tb_j = tbc.reshape(B, n_ia, no_j, nv_b).transpose(0, 2, 1, 3).reshape(B, no_j, n_ia * nv_b)
    sums.y4[i_ibz] += numpy.einsum('b,bij->ij', jw, numpy.matmul(tb_j, t_j.transpose(0, 2, 1)))
    y5 = numpy.matmul(t_b.transpose(0, 2, 1), tbc.reshape(B, n_ia * no_j, nv_b))
    for x, kb in enumerate(kbs):
        sums.pvv[kb] += w[x] * pv[x]
        sums.y5[kb] += w[x] * y5[x]


#: arithmetic of the batched quadruples in single precision (complex64; the sums are
#: accumulated in double precision).  An approximation: check against False.
#: A module-level switch: KOBMP2.build sets it for its own cycle (KOBMP2.compute32), so two
#: KOBMP2 objects that build at the same time in one process (threads, or an object that
#: drives another inside its cycle) overwrite each other's setting.  Run such objects one
#: after the other, or with the same compute32 settings.
COMPUTE32 = False
BATCH_MB = 1000.   # temporary memory of one batch (about 7 arrays of B * n_ia * n_jb complex128)


def _flush(batches, sums, i_ibz, coef, nq, second, f_oo, f_vv, f_ov, row_i, row_j, e_o, e_v, ki, kj, nk,
           shift, kappa=0., maxb=64):
    for (sha, shb), items in batches.items():
        n_ia, n_jb = sha[1] * sha[2], shb[1] * shb[2]
        nb = int(max(1, min(maxb, BATCH_MB * 1e6 // (7 * 16 * max(1, n_ia * n_jb)))))
        for p in range(0, len(items), nb):
            _triple_batch(sums, i_ibz, items[p:p + nb], coef, nq, second, f_oo[ki], f_oo[kj], row_i, row_j,
                          e_o[ki], e_o[kj], e_v, f_vv, f_ov[ki], ki, nk, shift, kappa)
    batches.clear()


def correlation_potential(ints, sym, kconserv, mo_energy, mo_coeff, s1e, fock, occ, vir,
                          c_os=1., c_ss=1., shift=0., bch_order=2, log=None, little_group=True,
                          kappa=0., threads=1):
    '''One-body correlation potential and constant of k-point OBMP2.

    Args:
        ints : :class:`pycmf.pbc.kintegrals.KDFInts`, updated for ``mo_coeff``
        sym : :class:`pycmf.pbc.ksymm.KSymmetry`
        kconserv : momentum conservation table of PySCF
        mo_energy, mo_coeff, s1e, fock : orbital energies, orbitals, overlap
            and HF Fock matrices (MO basis) for all k-points of the full zone,
            in the gauge of ``sym.expand``
        occ, vir : index arrays of the correlated occupied / virtual orbitals
        c_os, c_ss : scaling of opposite-spin and same-spin amplitudes
        shift : level shift of the denominators
        kappa : kappa regularization of the amplitudes (0: none), see :func:`_denominator`
        threads : number of threads of the loops over k-points (1: none).  The
            three-index blocks are small, so that threads over k-points use the
            cores better than a threaded BLAS (set OMP_NUM_THREADS accordingly)
        bch_order : 2 (default) or 1, as for molecules
        little_group : allow the reduction of the sum over kb by the little
            group of kj (requires active spaces that are closed under the
            symmetry operations, i.e. no frozen set that cuts a degenerate level)

    Returns:
        v : list over the irreducible k-points of Hermitian MO matrices
        c0 : constant (per unit cell)
        rdm : (r_occ, r_vir), lists over the irreducible k-points with the
            occupied and virtual blocks of the second-order density (None for
            bch_order = 1)
    '''
    if bch_order not in (1, 2):
        raise ValueError('bch_order must be 1 or 2')
    nk = sym.nkpts
    second = bch_order == 2
    coef = ((.5 * (c_ss + c_os), .5 * c_ss), (.5 * (c_ss**2 + c_os**2), .5 * c_ss**2))
    exchange = c_ss != 0
    nmo = [f.shape[0] for f in fock]
    e_o = [numpy.asarray(mo_energy[k])[occ[k]] for k in range(nk)]
    e_v = [numpy.asarray(mo_energy[k])[vir[k]] for k in range(nk)]
    f_oo = [fock[k][numpy.ix_(occ[k], occ[k])] for k in range(nk)]
    f_vv = [fock[k][numpy.ix_(vir[k], vir[k])] for k in range(nk)]
    f_ov = [fock[k][numpy.ix_(occ[k], vir[k])] for k in range(nk)]
    sums = _Sums(sym, nmo, occ, vir)
    if c_ss == 0 and c_os == 0:
        return [numpy.zeros((n, n), dtype=complex) for n in (nmo[k] for k in sym.ibz2bz)], 0., None

    my_ki = mpi.split(range(nk))
    # same sums with the quadruples of one (ki, kj) batched over kb (SOS only; see _triple_batch)
    use_batch = BATCH and not exchange
    t_amp = t_right = 0.
    nreduced = 0
    # threads: the loop over ki of every kj is split over threads (static round
    # robin, fixed order of the final sums: the result does not depend on the
    # timing); every thread has its own accumulators
    nthreads = max(1, min(int(threads or 1), len(my_ki)))
    pool = None
    if nthreads > 1:
        from concurrent.futures import ThreadPoolExecutor
        ints.build_rows()
        pool = ThreadPoolExecutor(nthreads)
        local = [_Sums(sym, nmo, occ, vir) for _ in range(nthreads)]

    def loop_reduced(kis, sums_, nq, i_ibz, kj, star, row_j, orbits):
        for ki in kis:
            row_i = ints.row(ki)
            batches = {}
            for kb, w in orbits:
                ka = kconserv[ki, kb, kj]
                la, lb = row_i[ka], row_j[kb]
                if la.shape[1] == 0 or lb.shape[1] == 0:
                    continue
                if use_batch:
                    batches.setdefault((la.shape, lb.shape), []).append((ka, kb, star * w, w))
                    continue
                g = _ovov(la, lb, 1. / nk)
                if not exchange:
                    gx = None
                elif ka == kb:
                    gx = g
                else:
                    gx = _ovov(row_i[kb], row_j[ka], 1. / nk)
                blocks = (f_oo[ki], f_oo[kj], f_vv[ka], f_vv[kb]) if second else None
                e = _denominator(e_o[ki][:, None] - e_v[ka], e_o[kj][:, None] - e_v[kb], shift, kappa)
                _triple(sums_, i_ibz, star * w, kb, la, g, gx, e, blocks, coef, nq, second,
                        f_ov[ki] if ki == ka else None, jweight=w)
            if batches:
                _flush(batches, sums_, i_ibz, coef, nq, second, f_oo, f_vv, f_ov, row_i, row_j, e_o, e_v,
                       ki, kj, nk, shift, kappa)

    def loop_full(kis, sums_, nq, i_ibz, kj, star, row_j, orbits):
        for ki in kis:
            row_i = ints.row(ki)
            batches = {}
            done = numpy.zeros(nk, dtype=bool)
            for ka in range(nk):
                if done[ka]:
                    continue
                kb = kconserv[ki, ka, kj]
                la, lb = row_i[ka], row_j[kb]
                pair = exchange and kb != ka
                done[ka] = True
                if pair:
                    done[kb] = True
                if la.shape[1] == 0 or lb.shape[1] == 0:
                    # no occupied orbital at ki or kj
                    continue
                if use_batch:
                    batches.setdefault((la.shape, lb.shape), []).append((ka, kb, star, 1.))
                    continue
                g = _ovov(la, lb, 1. / nk)
                if not exchange:
                    gx = None
                elif pair:
                    lxa = row_i[kb]
                    gx = _ovov(lxa, row_j[ka], 1. / nk)
                else:
                    gx = g
                blocks = (f_oo[ki], f_oo[kj], f_vv[ka], f_vv[kb]) if second else None
                e = _denominator(e_o[ki][:, None] - e_v[ka], e_o[kj][:, None] - e_v[kb], shift, kappa)
                _triple(sums_, i_ibz, star, kb, la, g, gx, e,
                        blocks, coef, nq, second, f_ov[ki] if ki == ka else None)
                if pair:
                    # the exchange partner (ki, kb, kj, ka) shares the integrals
                    blocks = (f_oo[ki], f_oo[kj], f_vv[kb], f_vv[ka]) if second else None
                    e = _denominator(e_o[ki][:, None] - e_v[kb], e_o[kj][:, None] - e_v[ka], shift, kappa)
                    _triple(sums_, i_ibz, star, ka, lxa, gx, g, e,
                            blocks, coef, nq, second, f_ov[ki] if ki == kb else None)
            if batches:
                _flush(batches, sums_, i_ibz, coef, nq, second, f_oo, f_vv, f_ov, row_i, row_j, e_o, e_v,
                       ki, kj, nk, shift, kappa)

    def right_terms(kj, kb, n, w, star):
        l_og, l_gv = ints.right(kj, kb)
        naux, no_j, nv_b = n.shape
        # - 2 sum_{Q j} N^Q[j,b] L^Q[j,p]   -> [b,p] on kb   (partial sum)
        x_pa = numpy.dot(n.reshape(naux * no_j, nv_b).T, l_og.reshape(naux * no_j, l_og.shape[2]))
        x_pa *= -2. * star * w / nk
        # + 2 sum_{Q b} L^Q[p,b] N^Q[j,b]   -> [p,j] on kj
        nmo_j = l_gv.shape[1]
        x_cb = numpy.dot(l_gv.transpose(1, 0, 2).reshape(nmo_j, naux * nv_b),
                         n.transpose(1, 0, 2).reshape(no_j, naux * nv_b).T)
        x_cb *= 2. * w / nk
        return x_pa, x_cb

    try:
        for i_ibz, kj in enumerate(sym.ibz2bz):
            star = float(sym.star[i_ibz])
            row_j = ints.row(kj)
            t0 = logger.perf_counter()
            orbits = kb_orbits(sym, kj)
            # cost in products of three-index tensors: 2 per quadruple with the
            # exchange partners shared, 3 per quadruple without
            reduced = little_group and 3 * len(orbits) < 2 * nk
            if reduced:
                nreduced += 1
                kb_weight = dict(orbits)
            else:
                kb_weight = None
            loop = loop_reduced if reduced else loop_full
            if pool is None:
                nq = {}
                loop(my_ki, sums, nq, i_ibz, kj, star, row_j, orbits)
            else:
                nqs = [{} for _ in range(nthreads)]
                jobs = [pool.submit(loop, my_ki[t::nthreads], local[t], nqs[t], i_ibz, kj, star, row_j,
                                    orbits) for t in range(nthreads)]
                for j in jobs:
                    j.result()
                nq = nqs[0]
                for other in nqs[1:]:
                    for kb, m in other.items():
                        if kb in nq:
                            nq[kb] += m
                        else:
                            nq[kb] = m
                nqs = None
            t_amp += logger.perf_counter() - t0

            # contraction with the integrals that carry a general orbital index
            t0 = logger.perf_counter()
            items = sorted(nq.items())
            weights = [1. if kb_weight is None else kb_weight[kb] for kb, _ in items]
            if pool is None:
                parts = (right_terms(kj, kb, n, w, star) for (kb, n), w in zip(items, weights))
            else:
                parts = pool.map(lambda x: right_terms(kj, x[0][0], x[0][1], x[1], star),
                                 list(zip(items, weights)))
            for (kb, _), (x_pa, x_cb) in zip(items, parts):
                sums.pa[kb] += x_pa
                sums.cb[i_ibz] += x_cb
            nq = items = None
            t_right += logger.perf_counter() - t0
    finally:
        if pool is not None:
            pool.shutdown()
    if pool is not None:
        for loc in local:
            sums.c0 += loc.c0
            for name in _Sums._lists:
                for acc, x in zip(getattr(sums, name), getattr(loc, name)):
                    acc += x
        local = None
    sums.reduce()
    if log is not None:
        log.debug1('  amplitudes and sums %.2f s, general-index contraction %.2f s (rank %d); '
                   'little-group reduction for %d of %d irreducible k-points',
                   t_amp, t_right, mpi.rank, nreduced, sym.nibz)

    # ---- assemble on the irreducible k-points
    # The j terms are placed at their own k-point with the weight of its star:
    # the group average then is the average over the little group, which
    # completes them if kb ran over orbit representatives and leaves them
    # unchanged otherwise.
    c0 = sums.c0 / nk
    full, y5full, y4full, y1full = [], [], [], []
    for k in range(nk):
        p = numpy.zeros((nmo[k], nmo[k]), dtype=numpy.complex128)
        p[vir[k]] += sums.pa[k]
        p[numpy.ix_(vir[k], vir[k])] += sums.pvv[k]
        full.append(p)
        y = numpy.zeros_like(p)
        y[numpy.ix_(vir[k], vir[k])] = sums.y5[k]
        y5full.append(y)
        y4full.append(numpy.zeros_like(p))
        y1full.append(numpy.zeros_like(p))
    for i_ibz, k in enumerate(sym.ibz2bz):
        star = float(sym.star[i_ibz])
        o, v = occ[k], vir[k]
        p = full[k]
        p[:, o] += star * sums.cb[i_ibz]
        p[numpy.ix_(v, o)] += star * sums.y1[i_ibz]
        if second:
            p[numpy.ix_(o, o)] += star * sums.coo[i_ibz]
        y4full[k][numpy.ix_(o, o)] = star * sums.y4[i_ibz]
        y1full[k][numpy.ix_(v, o)] = star * sums.y1[i_ibz]
    if second:
        c1, y5, y4, y1 = sym.symmetrize([full, y5full, y4full, y1full], mo_coeff, s1e)
        y4 = [y[numpy.ix_(occ[k], occ[k])] for y, k in zip(y4, sym.ibz2bz)]
        y1 = [y[numpy.ix_(vir[k], occ[k])] for y, k in zip(y1, sym.ibz2bz)]
    else:
        c1, = sym.symmetrize([full], mo_coeff, s1e)
    for i_ibz, k in enumerate(sym.ibz2bz):
        o, v = occ[k], vir[k]
        c = c1[i_ibz]
        if second:
            c[o, :] -= y4[i_ibz].dot(fock[k][o, :])
            c[:, v] -= fock[k][:, v].dot(y5[i_ibz][numpy.ix_(v, v)])

    if second:
        _singles_term(c1, ints, sym, y1, e_o, e_v, occ, vir, coef[0], shift, exchange, kappa)
        rdm = (y4, [y5[i][numpy.ix_(vir[k], vir[k])] for i, k in enumerate(sym.ibz2bz)])
        c0 = c0[0] + c0[1]
    else:
        c1 = [c * .5 for c in c1]
        c0 = c0[0] * .5
        rdm = None
    v = [c + c.conj().T for c in c1]
    return v, float(c0), rdm


def _singles_term(c1, ints, sym, y1_ibz, e_o, e_v, occ, vir, coef, shift, exchange, kappa=0.):
    '''sum_{ki} sum_{ia} y1[a,i](ki) conj(tbar[i,a,j,b])(ki,ki,kj,kj) -> [j,b] on kj.

    y1 = 2 f_ia tbar is itself a sum over all quadruples, so that this term is
    evaluated in a second, cheap pass over the momentum-diagonal amplitudes.
    '''
    nk = sym.nkpts
    a1, b1 = coef
    y1 = sym.expand_matrix(y1_ibz)
    if max(abs(y).max() if y.size else 0. for y in y1_ibz) < 1e-14:
        return
    my_ki = mpi.split(range(nk))
    out = []
    for i_ibz, kj in enumerate(sym.ibz2bz):
        # only the blocks (ki,ki), (kj,kj), (ki,kj), (kj,ki) are used: read
        # them one by one instead of whole rows (out-of-core and single
        # precision rows convert every block of a row)
        l_jj = ints.ov(kj, kj)
        acc = numpy.zeros((len(occ[kj]), len(vir[kj])), dtype=numpy.complex128)
        for ki in my_ki:
            g = _ovov(ints.ov(ki, ki), l_jj, 1. / nk)
            if g.size == 0:
                continue
            e = _denominator(e_o[ki][:, None] - e_v[ki], e_o[kj][:, None] - e_v[kj], shift, kappa)
            tb = a1 * (g / e)
            if exchange:
                gx = _ovov(ints.ov(ki, kj), ints.ov(kj, ki), 1. / nk)
                tb -= b1 * (gx.transpose(0, 3, 2, 1) / e)
            no_i, nv_a, no_j, nv_b = tb.shape
            # tb is conj(tbar) here
            acc += y1[ki].T.ravel().dot(tb.reshape(no_i * nv_a, no_j * nv_b)).reshape(no_j, nv_b)
        out.append(acc)
    out = mpi.allreduce(out)
    for i_ibz, k in enumerate(sym.ibz2bz):
        c1[i_ibz][numpy.ix_(occ[k], vir[k])] += out[i_ibz]
