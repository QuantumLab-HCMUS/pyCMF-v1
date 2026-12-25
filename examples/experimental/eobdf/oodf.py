'''
Orbital-optimised ensemble downfolding (OB-eDF), in the spirit of OBMP2.

The singles of eDF are replaced by an exact orbital rotation.  The orbitals
are optimised until the one-body part of the second-order Hbar,
    Fbar = f + [H, A2]_1 + 1/2 [[F0, A2], A2]_1      (A2 = doubles only),
normal-ordered w.r.t. the quasi-free ensemble, has no elements between the
orbital spaces (frozen core | core | active | virtual).  For the quasi-free
energy functional of Hbar, dE/dkappa_pq ~ Fbar_pq (n_q - n_p), so this is its
stationarity condition; with integer occupations and no active space it is
the OBMP2 condition.  The active 1-RDM is updated from the downfolded
Hamiltonian at each macro-iteration (active orbitals = natural orbitals).
'''
import numpy
import scipy.linalg

from lam2 import delta1
from ncomm import add, bare, comm, comm1, comm_proj, einsum, normal_order
from obdf2 import amplitudes, block_diag_part, rotate, semicanonical
from obdf3 import _drop_semi, _excitation_part, bare3, comm3, sym_eigh


def spaces(df):
    '''Spin-orbital blocks [frozen, core, act, vir] per spin, hole, particle.'''
    nmo = df.nmo
    fz = getattr(df, 'frozen_idx', None)
    if fz is None:
        fz = numpy.arange(getattr(df, 'frozen', 0))
    isf = numpy.isin(df.core % nmo, fz)
    frz, core = df.core[isf], df.core[~isf]
    blocks = [frz, core, df.act, df.vir]
    blocks = [b[b < nmo] for b in blocks] + [b[b >= nmo] for b in blocks]
    blocks = [b for b in blocks if len(b)]
    hole = numpy.concatenate([core, df.act])
    part = numpy.concatenate([df.act, df.vir])
    return blocks, hole, part


def doubles(df, n, s, H, singles=False):
    blocks, hole, part = spaces(df)
    f = H[1]
    U, eps = semicanonical(f, blocks)
    fs = U.T.dot(f).dot(U)
    vs = einsum('pqrs,pP,qQ,rR,sS->PQRS', df.v, U, U, U, U)
    A = rotate(amplitudes(fs, vs, eps, hole, part, df.act, s=s, singles=singles), U)
    F0 = (0., block_diag_part(f, blocks), None)
    return A, F0, U, eps


def build2(df, nact, s=.5):
    '''eDF2 active Hamiltonian (bare c, h, v) without singles, and the full
    one-body Fbar (spin orbitals).'''
    n = df.occupations(nact)
    H = normal_order(df.enuc, df.h, df.v, n)
    A, F0, _, _ = doubles(df, n, s, H)
    act = df.act
    fa = comm(F0, A, n)
    c1 = comm_proj(H, A, n, act)
    c2 = comm_proj(fa, A, n, act)
    e0 = H[0] + c1[0] + .5 * c2[0]
    f1 = H[1][numpy.ix_(act, act)] + c1[1] + .5 * c2[1]
    v2 = H[2][numpy.ix_(act, act, act, act)] + c1[2] + .5 * c2[2]
    fbar = H[1] + comm1(H, A, n)[1] + .5 * comm1(fa, A, n)[1]
    return bare(e0, f1, v2, n[act]), fbar


def build3(df, nact, s=.5, singles2=False, singles1=False, keep3=False, lam=None,
           gno_final=False, noA2=False, wact=1.):
    '''eDF3 active Hamiltonian (bare c, h, v, w3) on the current orbitals.
    singles1/singles2: first/second-order singles (off after orbital
    optimisation); keep3: keep the active three-body part of the final
    commutators.  lam (active spin-orbital 2-cumulant): the three-body parts
    of the intermediates are truncated in generalised normal order (their
    lambda2 one-body piece is kept); gno_final: the same for the final
    active three-body part (instead of keep3 / dropping it).'''
    n = df.occupations(nact)
    H = normal_order(df.enuc, df.h, df.v, n)
    blocks, hole, part = spaces(df)
    M = H[1].shape[0]
    act = df.act

    ix1, ix2 = numpy.ix_(act, act), numpy.ix_(act, act, act, act)

    def d1(X, Y):
        return 0. if lam is None else delta1(X, Y, lam, act)

    A1, F0, U, eps = doubles(df, n, s, H, singles1)
    V1 = (0., H[1] - F0[1], H[2])
    fa1 = comm(F0, A1, n)
    X = add(comm(V1, A1, n), comm(fa1, A1, n), coef=[1., .5])
    X = (X[0], X[1] + d1(V1, A1) + .5 * d1(fa1, A1), X[2])
    x1, x2 = _excitation_part(X, hole, part, act, M)
    x1s = U.T.dot(x1).dot(U)
    x2s = einsum('pqrs,pP,qQ,rR,sS->PQRS', x2, U, U, U, U)
    A2 = rotate(amplitudes(x1s, x2s, eps, hole, part, act, s=s, singles=singles2), U)
    A = A1 if noA2 else add(A1, A2)
    ha = comm(H, A, n)
    dha = d1(H, A)
    ha_i = (ha[0], ha[1] + dha, ha[2])
    p2 = comm_proj(ha_i, A, n, act)
    if wact != 1.:
        # the part of 1/2[[V,A],A] from the all-active V: scaled by wact (a
        # number), or (wact='ext') rebuilt from the amplitudes with >= 2
        # external indices only (no semi-internals: no truncated 4-body)
        va = numpy.zeros_like(H[2])
        va[ix2] = H[2][ix2]
        vaa = comm((0., 0. * H[1], va), A, n)
        pa = comm_proj(vaa, A, n, act)
        if wact == 'ext':
            Ae = _drop_semi(A, act, M)
            vae = comm((0., 0. * H[1], va), Ae, n)
            pe = comm_proj(vae, Ae, n, act)
            p2 = tuple(x - y + z for x, y, z in zip(p2, pa, pe))
        else:
            p2 = tuple(x + (wact - 1.) * y for x, y in zip(p2, pa))
    fa = comm(F0, A, n)
    ffa = comm(fa, A, n)
    ffa_i = (ffa[0], ffa[1] + d1(fa, A), ffa[2])
    p3 = comm_proj(ffa_i, A, n, act)
    e0 = H[0] + ha[0] + .5 * p2[0] + p3[0] / 6.
    f1 = H[1][ix1] + ha[1][ix1] + .5 * p2[1] + p3[1] / 6.
    v2 = H[2][ix2] + ha[2][ix2] + .5 * p2[2] + p3[2] / 6.
    if gno_final:
        f1 = f1 + (dha + .5 * d1(ha_i, A) + d1(ffa_i, A) / 6.)[ix1]
    df._A3, df._n3, df._F0 = A, n, F0
    na = n[act]
    c, h, v = bare(e0, f1, v2, na)
    w3 = None
    if keep3:
        w3 = comm3(H, A, act) + .5 * comm3(ha_i, A, act) + comm3(ffa_i, A, act) / 6.
        if wact == 'ext':
            w3 = w3 + .5 * (comm3(vae, Ae, act) - comm3(vaa, A, act))
        elif wact != 1.:
            w3 = w3 + .5 * (wact - 1.) * comm3(vaa, A, act)
        dc, dh, dv = bare3(w3, na)
        c, h, v = c + dc, h + dh, v + dv
    return c, h, v, w3


def rotate_orbitals(df, R):
    '''C <- C R (spatial, orthogonal R); integrals transformed.'''
    nmo = df.nmo
    df.C = df.C.dot(R)
    Rso = numpy.zeros((2 * nmo, 2 * nmo))
    Rso[:nmo, :nmo] = Rso[nmo:, nmo:] = R
    df.h = Rso.T.dot(df.h).dot(Rso)
    df.v = einsum('pqrs,pP,qQ,rR,sS->PQRS', df.v, Rso, Rso, Rso, Rso)


def kappa(df, fbar, orbsym, dmin=.3):
    '''Inter-space rotation generator zeroing Fbar to first order.'''
    nmo = df.nmo
    F = .5 * (fbar[:nmo, :nmo] + fbar[nmo:, nmo:])
    lab = numpy.zeros(nmo, int)
    blocks, _, _ = spaces(df)
    for k, b in enumerate(blocks[:len(blocks) // 2]):
        lab[b] = k
    fz = getattr(df, 'frozen_idx', None)
    if fz is None:
        fz = numpy.arange(getattr(df, 'frozen', 0))
    free = ~numpy.isin(numpy.arange(nmo), fz)
    mask = (lab[:, None] != lab[None, :]) & free[:, None] & free[None, :]
    mask &= numpy.asarray(orbsym)[:, None] == numpy.asarray(orbsym)[None, :]
    d = numpy.diag(F)[None, :] - numpy.diag(F)[:, None]       # F_qq - F_pp
    d = numpy.where(abs(d) < dmin, numpy.where(d < 0, -dmin, dmin), d)
    K = numpy.where(mask, F / d, 0.)
    K = .5 * (K - K.T)
    return K, abs(numpy.where(mask, F, 0.)).max()


def optimise(df, asp, nact, orbsym, s=.5, maxiter=80, tol=1e-7, gtol=1e-5, beta=.5,
             target_s=None, log=None):
    '''Macro-iterations: eDF2 Hamiltonian -> active solve -> NO rotation ->
    inter-space rotation.  Returns e(eDF2), nact, iterations, gradient.'''
    nc, na = df.ncore, df.ncas
    osa = numpy.asarray(orbsym[nc:nc + na])
    e_old = None
    for it in range(maxiter):
        (c, h, v), fbar = build2(df, nact, s)
        e, _, dm1 = asp.solve(c, h, v, None, target_s=target_s)
        g = (1 - beta) * numpy.diag(nact) + beta * dm1 if it else dm1
        occ, U = sym_eigh(g, osa)
        R = numpy.eye(df.nmo)
        R[nc:nc + na, nc:nc + na] = U
        Rso = scipy.linalg.block_diag(R, R)
        fbar = Rso.T.dot(fbar).dot(Rso)
        rotate_orbitals(df, R)
        K, grad = kappa(df, fbar, orbsym)
        if log:
            log('  it %2d  E(eDF2) %.8f  |Fod| %.2e  n %s' % (it, e, grad, numpy.round(occ, 3)))
        conv = (e_old is not None and abs(e - e_old) < tol and grad < gtol
                and abs(occ - nact).max() < 1e-5)
        nact = occ
        if conv:
            break
        rotate_orbitals(df, scipy.linalg.expm(K))
        e_old = e
    return e, nact, it, grad
