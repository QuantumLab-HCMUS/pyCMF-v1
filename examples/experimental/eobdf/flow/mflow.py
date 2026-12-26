'''eOBDF with several active spaces (prototype, 24/12/2026).

Direction 1 (disjoint fragments A_1..A_K, LAS-like product state):
  quasi-free ensemble with block occupations n = core 1 | n(A_1) | ... | n(A_K) | virtual 0;
  the amplitudes exclude only the excitations with all indices in ONE fragment (inter-fragment
  excitations, also all-active ones, stay perturbative); each fragment gets the all-A_k part of the
  same normal-ordered Hbar.  For a product state with gamma_k = n_k the cross-fragment normal-ordered
  terms vanish, so
      E = e0 + sum_k (E_k - e0) + O(dgamma_k dgamma_l).
  One fragment = eOBDF3 (build3 of oodf.py, gamma only), checked to round-off.

Direction 2 (MBE over correlating orbitals around a common reference space R) uses build3 of
oodf.py unchanged, one H_eff per active space R + S (driver t2_mbe.py).
'''
import os
import sys

import numpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncomm import add, bare, comm, comm1, comm_proj, einsum, normal_order  # noqa: E402
from obdf2 import block_diag_part, rotate, semicanonical, so_index  # noqa: E402
from obdf3 import ActiveSpace, sym_eigh  # noqa: E402


def _same(lab, k):
    '''Mask (rank k) of index tuples lying in one fragment (labels > 0).'''
    sh = [(slice(None),) + (None,) * (k - 1 - i) for i in range(k)]
    L = [lab[(None,) * i + s] for i, s in enumerate(sh)]
    m = L[0] > 0
    for x in L[1:]:
        m = m & (x == L[0])
    return m


DEDUP = True   # False reproduces the 24/12 runs (inter-fragment amplitudes counted twice)


def amplitudes_lab(f, v, eps, hole, part, lab, s=None, singles=True, dedup=None, occ=None):
    '''obdf2.amplitudes with "all indices active" replaced by "all indices in one fragment".
    An all-active excitation outside one fragment and its reverse are both in the mask; A = T - T^+
    would then carry it twice (second-order energy exactly cancelled), so each such pair is halved;
    with occ (spin-orbital n in this basis) a pair whose quasi-free weight vanishes both ways
    (e.g. empty -> empty) is dropped.'''
    dedup = DEDUP if dedup is None else dedup
    M = f.shape[0]
    ish = numpy.zeros(M, bool)
    ish[hole] = True
    isp = numpy.zeros(M, bool)
    isp[part] = True

    def reg(d):
        return numpy.ones_like(d) if s is None else -numpy.expm1(-s * d * d)

    D = (eps[None, None, :, None] + eps[None, None, None, :]
         - eps[:, None, None, None] - eps[None, :, None, None])
    mask = (isp[:, None, None, None] & isp[None, :, None, None]
            & ish[None, None, :, None] & ish[None, None, None, :])
    mask &= ~_same(lab, 4)
    with numpy.errstate(divide='ignore', invalid='ignore'):
        t2 = numpy.where(mask & (abs(D) > 1e-12), v * reg(D) / D, 0.)
    if dedup:   # excitation and its reverse both allowed (all indices in hole & part): count once
        dup = mask & mask.transpose(2, 3, 0, 1)
        t2[dup] *= .5
        if occ is not None:
            o, e = occ, 1. - occ
            wf = (e[:, None, None, None] * e[None, :, None, None]
                  * o[None, None, :, None] * o[None, None, None, :])
            t2[dup & (wf + wf.transpose(2, 3, 0, 1) < 1e-10)] = 0.
    x2 = t2 - t2.transpose(2, 3, 0, 1)
    x1 = numpy.zeros((M, M))
    if singles:
        d1 = eps[None, :] - eps[:, None]
        m1 = isp[:, None] & ish[None, :] & ~_same(lab, 2)
        with numpy.errstate(divide='ignore', invalid='ignore'):
            t1 = numpy.where(m1 & (abs(d1) > 1e-12), f * reg(d1) / d1, 0.)
        if dedup:
            dup1 = m1 & m1.T
            t1[dup1] *= .5
            if occ is not None:
                wf1 = (1. - occ)[:, None] * occ[None, :]
                t1[dup1 & (wf1 + wf1.T < 1e-10)] = 0.
        x1 = t1 - t1.T
    return 0., x1, x2


def excitation_part_lab(X, hole, part, lab):
    M = X[1].shape[0]
    ish = numpy.zeros(M, bool)
    ish[hole] = True
    isp = numpy.zeros(M, bool)
    isp[part] = True
    m1 = isp[:, None] & ish[None, :] & ~_same(lab, 2)
    m2 = (isp[:, None, None, None] & isp[None, :, None, None]
          & ish[None, None, :, None] & ish[None, None, None, :]) & ~_same(lab, 4)
    return numpy.where(m1, X[1], 0.), numpy.where(m2, X[2], 0.)


def spaces_lab(df, frags_so):
    nmo = df.nmo
    fz = getattr(df, 'frozen_idx', None)
    if fz is None:
        fz = numpy.arange(getattr(df, 'frozen', 0))
    isf = numpy.isin(df.core % nmo, fz)
    frz, core = df.core[isf], df.core[~isf]
    act = numpy.sort(numpy.concatenate(frags_so)) if len(frags_so) else numpy.zeros(0, int)
    assert numpy.array_equal(act, numpy.sort(df.act)), 'fragments must cover the active space'
    blocks = [frz, core] + list(frags_so) + [df.vir]
    blocks = [b[b < nmo] for b in blocks] + [b[b >= nmo] for b in blocks]
    blocks = [b for b in blocks if len(b)]
    hole = numpy.concatenate([core, act])
    part = numpy.concatenate([act, df.vir])
    lab = numpy.zeros(2 * nmo, int)
    for k, fr in enumerate(frags_so):
        lab[fr] = k + 1
    return blocks, hole, part, lab


def build3_lab(df, n, frags_so, s=1., singles1=True, singles2=True):
    '''gamma-only eOBDF3 (oodf.build3 with singles1=singles2=True, keep3=False) for several
    fragments.  Returns e0 and the bare (c, h, v) of every fragment.'''
    H = normal_order(df.enuc, df.h, df.v, n)
    blocks, hole, part, lab = spaces_lab(df, frags_so)
    f = H[1]
    U, eps = semicanonical(f, blocks)
    nr = einsum('pi,p,pi->i', U, n, U)
    fs = U.T.dot(f).dot(U)
    vs = einsum('pqrs,pP,qQ,rR,sS->PQRS', df.v, U, U, U, U)
    A1 = rotate(amplitudes_lab(fs, vs, eps, hole, part, lab, s=s, singles=singles1, occ=nr), U)
    F0 = (0., block_diag_part(f, blocks), None)
    V1 = (0., H[1] - F0[1], H[2])
    fa1 = comm(F0, A1, n)
    X = add(comm(V1, A1, n), comm(fa1, A1, n), coef=[1., .5])
    x1, x2 = excitation_part_lab(X, hole, part, lab)
    x1s = U.T.dot(x1).dot(U)
    x2s = einsum('pqrs,pP,qQ,rR,sS->PQRS', x2, U, U, U, U)
    A2 = rotate(amplitudes_lab(x1s, x2s, eps, hole, part, lab, s=s, singles=singles2, occ=nr), U)
    A = add(A1, A2)
    ha = comm(H, A, n)
    fa = comm(F0, A, n)
    ffa = comm(fa, A, n)
    e0 = H[0] + ha[0] + .5 * comm1(ha, A, n)[0] + comm1(ffa, A, n)[0] / 6.
    out = []
    for O in frags_so:
        ix1, ix2 = numpy.ix_(O, O), numpy.ix_(O, O, O, O)
        p2 = comm_proj(ha, A, n, O)
        p3 = comm_proj(ffa, A, n, O)
        assert abs(H[0] + ha[0] + .5 * p2[0] + p3[0] / 6. - e0) < 1e-10
        f1 = H[1][ix1] + ha[1][ix1] + .5 * p2[1] + p3[1] / 6.
        v2 = H[2][ix2] + ha[2][ix2] + .5 * p2[2] + p3[2] / 6.
        out.append(bare(e0, f1, v2, n[O]))
    return e0, out


def bare_lab(df, n, frags_so):
    '''No transformation: fragment parts of the normal-ordered bare H (LASCI-type product).'''
    H = normal_order(df.enuc, df.h, df.v, n)
    out = []
    for O in frags_so:
        out.append(bare(H[0], H[1][numpy.ix_(O, O)], H[2][numpy.ix_(O, O, O, O)], n[O]))
    return H[0], out


def rotate_subset(df, idx, U):
    '''Rotate the spatial orbitals idx by U (columns = new orbitals); integrals transformed.'''
    nmo = df.nmo
    R = numpy.eye(nmo)
    R[numpy.ix_(idx, idx)] = U
    df.C = df.C.dot(R)
    Rso = numpy.zeros((2 * nmo, 2 * nmo))
    Rso[:nmo, :nmo] = Rso[nmo:, nmo:] = R
    df.h = Rso.T.dot(df.h).dot(Rso)
    df.v = einsum('pqrs,pP,qQ,rR,sS->PQRS', df.v, Rso, Rso, Rso, Rso)


class Fragments:
    '''Disjoint active fragments of a Downfold df: frags = lists of spatial MO indices (inside the
    active range of df), nel = electrons per fragment (singlet pairs: closed-shell counts),
    orbsym = irrep ids per fragment (or None), wfnsym = irrep per fragment.'''

    def __init__(self, df, frags, nel, orbsym=None, wfnsym=None):
        self.df = df
        self.frags = [numpy.asarray(f, int) for f in frags]
        self.nel = list(nel)
        K = len(self.frags)
        self.orbsym = orbsym if orbsym is not None else [None] * K
        wfnsym = wfnsym if wfnsym is not None else [0] * K
        self.so = [so_index(f, df.nmo) for f in self.frags]
        self.asp = [ActiveSpace(len(f), (ne // 2, ne - ne // 2), o, w)
                    for f, ne, o, w in zip(self.frags, self.nel, self.orbsym, wfnsym)]
        self.occ = None

    def nvec(self, occ):
        df = self.df
        n = numpy.zeros(2 * df.nmo)
        n[df.core] = 1.
        for so, o in zip(self.so, occ):
            n[so] = numpy.concatenate([o, o]) / 2.
        return n

    def solve(self, kind, occ, s=1.):
        n = self.nvec(occ)
        if kind == 'bare':
            e0, hs = bare_lab(self.df, n, self.so)
        else:
            e0, hs = build3_lab(self.df, n, self.so, s=s)
        es, dms = [], []
        for asp, (c, h, v) in zip(self.asp, hs):
            e, _, dm = asp.solve(c, h, v)
            es.append(e)
            dms.append(dm)
        return e0 + sum(e - e0 for e in es), e0, es, dms

    def to_no(self, dms):
        occ = []
        for f, o, dm in zip(self.frags, self.orbsym, dms):
            if o is None:
                w, u = numpy.linalg.eigh(dm)
                w, u = w[::-1], u[:, ::-1]
            else:
                w, u = sym_eigh(dm, o)
            rotate_subset(self.df, f, u)
            occ.append(w)
        return occ

    def kernel(self, kind, occ0, s=1., maxiter=50, tol=1e-9, verbose=False):
        '''Self-consistent in the fragment 1-RDMs (orbitals rotated to fragment NOs each
        iteration).  Returns E, history.'''
        occ = [numpy.asarray(o, float) for o in occ0]
        hist = []
        for it in range(maxiter):
            E, e0, es, dms = self.solve(kind, occ, s)
            hist.append(E)
            if verbose:
                print('   %s it %2d E %.10f' % (kind, it, E), flush=True)
            occ = self.to_no(dms)
            if it and abs(hist[-1] - hist[-2]) < tol:
                break
        self.occ = occ
        return E, hist


def build3_sub(df, n, unit_so, T_so, s=1.):
    '''Global-gamma subproblem (MBE with one ensemble for every space): fixed orbitals, fixed
    occupations n (fractional on every unit), fixed semicanonical blocks [frozen, core, units...,
    virtual]; the amplitudes exclude only the excitations with all indices in T; returns e0 and,
    for T non-empty, the bare (c, h, v) of T.  Orbitals of units outside T stay in the quasi-free
    background (their cross terms with T vanish for gamma_bg = n), so E(T) = lowest root of H_T.'''
    H = normal_order(df.enuc, df.h, df.v, n)
    nmo = df.nmo
    fz = getattr(df, 'frozen_idx', None)
    if fz is None:
        fz = numpy.arange(getattr(df, 'frozen', 0))
    isf = numpy.isin(df.core % nmo, fz)
    frz, core = df.core[isf], df.core[~isf]
    act = numpy.sort(numpy.concatenate(unit_so))
    assert numpy.array_equal(act, numpy.sort(df.act)), 'units must cover the active range'
    blocks = [frz, core] + list(unit_so) + [df.vir]
    blocks = [b[b < nmo] for b in blocks] + [b[b >= nmo] for b in blocks]
    blocks = [b for b in blocks if len(b)]
    hole = numpy.concatenate([core, act])
    part = numpy.concatenate([act, df.vir])
    lab = numpy.zeros(2 * nmo, int)
    T_so = numpy.asarray(T_so, int)
    lab[T_so] = 1
    f = H[1]
    U, eps = semicanonical(f, blocks)
    nr = einsum('pi,p,pi->i', U, n, U)
    fs = U.T.dot(f).dot(U)
    vs = einsum('pqrs,pP,qQ,rR,sS->PQRS', df.v, U, U, U, U)
    A1 = rotate(amplitudes_lab(fs, vs, eps, hole, part, lab, s=s, singles=True, occ=nr), U)
    F0 = (0., block_diag_part(f, blocks), None)
    V1 = (0., H[1] - F0[1], H[2])
    fa1 = comm(F0, A1, n)
    X = add(comm(V1, A1, n), comm(fa1, A1, n), coef=[1., .5])
    x1, x2 = excitation_part_lab(X, hole, part, lab)
    x1s = U.T.dot(x1).dot(U)
    x2s = einsum('pqrs,pP,qQ,rR,sS->PQRS', x2, U, U, U, U)
    A2 = rotate(amplitudes_lab(x1s, x2s, eps, hole, part, lab, s=s, singles=True, occ=nr), U)
    A = add(A1, A2)
    ha = comm(H, A, n)
    fa = comm(F0, A, n)
    ffa = comm(fa, A, n)
    e0 = H[0] + ha[0] + .5 * comm1(ha, A, n)[0] + comm1(ffa, A, n)[0] / 6.
    if len(T_so) == 0:
        return e0, None
    O = T_so
    ix1, ix2 = numpy.ix_(O, O), numpy.ix_(O, O, O, O)
    p2 = comm_proj(ha, A, n, O)
    p3 = comm_proj(ffa, A, n, O)
    f1 = H[1][ix1] + ha[1][ix1] + .5 * p2[1] + p3[1] / 6.
    v2 = H[2][ix2] + ha[2][ix2] + .5 * p2[2] + p3[2] / 6.
    return e0, bare(e0, f1, v2, n[O])
