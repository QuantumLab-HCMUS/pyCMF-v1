'''Orbital-optimised eOBDF with the full orbital gradient.

With the amplitudes held fixed (as in OBMP2), an orbital rotation C <- C exp(K) changes the energy of the
active state Psi by dE = sum_xy (F_xy - F_yx) K_xy, with the generalised Fock matrix of Hbar
    F_xy = sum_r f[D]_xr D_ry + 1/2 sum_qrs Vbar_xqrs lambda_yqrs,     f[D] = Fbar + Vbar.(D - n),
where D and lambda are the spin-orbital 1-RDM and 2-cumulant of Psi (lambda relative to its own D, so a
high-spin Psi is handled although n is spin averaged) and Hbar = H + [H,A] + 1/2[[F0,A],A] is the eOBDF2
transformed Hamiltonian (doubles only), normal ordered to the quasi-free ensemble n with Fbar, Vbar its
one- and two-body parts.  mode 'full' zeroes this gradient; mode 'qf' keeps only its quasi-free part
(lambda = 0, D = n), i.e. Fbar = 0 between the spaces (the condition of oodf.optimise); mode 'none' only
iterates gamma.  The active 1-RDM is updated from the eOBDF2 state (damped, active natural orbitals).
All core orbitals must be frozen (as in the singlet-triplet set): the rotations are active-virtual.
'''
import numpy
import scipy.linalg

from ncomm import bare, comm, comm1, comm_proj, einsum, normal_order
from obdf3 import sym_eigh
from oodf import doubles, rotate_orbitals


def comm2_block(X, Y, n, B, K):
    '''Two-body part of [X, Y] (as ncomm.comm) on the block [B, B, K, K].'''
    _, x1, x2 = X
    _, y1, y2 = Y
    a = numpy.arange(len(n))
    ix = numpy.ix_

    def asym(t):
        return t - t.transpose(1, 0, 2, 3) - t.transpose(0, 1, 3, 2) + t.transpose(1, 0, 3, 2)

    def one_two(p1, q2):        # [p1, q2], p1 one-body, q2 two-body
        t = einsum('ia,ajkl->ijkl', p1[B], q2[ix(a, B, K, K)]) \
            - einsum('ijal,ak->ijkl', q2[ix(B, B, a, K)], p1[:, K])
        return .5 * asym(t)

    z2 = 0.
    if y2 is not None:
        z2 = z2 + one_two(x1, y2)
    if x2 is not None:
        z2 = z2 - one_two(y1, x2)
    if x2 is not None and y2 is not None:
        lad = 1 - n[:, None] - n[None, :]
        z2 = z2 + .5 * (einsum('ijab,abkl,ab->ijkl', x2[ix(B, B, a, a)], y2[ix(a, a, K, K)], lad)
                        - einsum('ijab,abkl,ab->ijkl', y2[ix(B, B, a, a)], x2[ix(a, a, K, K)], lad))
        xb, yb = x2[ix(a, B, a, K)], y2[ix(a, B, a, K)]
        z2 = z2 - asym(einsum('bjal,aibk,a->ijkl', xb, yb, n) - einsum('bjal,aibk,b->ijkl', xb, yb, n))
    return z2


def build2v(df, nact, s, full=True):
    '''eOBDF2 (doubles only): bare active Hamiltonian (c, h, v), Fbar (all spin orbitals),
    Vbar[:, act, act, act] (full=True) and the ensemble occupations n.'''
    n = df.occupations(nact)
    H = normal_order(df.enuc, df.h, df.v, n)
    A, F0, _, _ = doubles(df, n, s, H)
    act = df.act
    fa = comm(F0, A, n)
    c1, c2 = comm_proj(H, A, n, act), comm_proj(fa, A, n, act)
    ix1, ix2 = numpy.ix_(act, act), numpy.ix_(act, act, act, act)
    e0 = H[0] + c1[0] + .5 * c2[0]
    f1 = H[1][ix1] + c1[1] + .5 * c2[1]
    v2 = H[2][ix2] + c1[2] + .5 * c2[2]
    fbar = H[1] + comm1(H, A, n)[1] + .5 * comm1(fa, A, n)[1]
    vb = None
    if full:
        al = numpy.arange(len(n))
        vb = H[2][numpy.ix_(al, act, act, act)] \
            + (comm2_block(H, A, n, al, act) + .5 * comm2_block(fa, A, n, al, act))[:, act]
    return bare(e0, f1, v2, n[act]), fbar, vb, n


def rdms(asp, vec):
    '''Spin-orbital 1-RDM <p+ q> and 2-RDM <p+ q+ s r> of an active vector (ActiveSpace order).'''
    _, D1 = asp._stack(1)
    av = einsum('pxi,i->px', D1, vec)
    g = av.dot(av.T)
    i2, D2 = asp._stack(2)
    bv = einsum('Pxi,i->Px', D2, vec)
    R = bv.dot(bv.T)                     # R[(p<q), (r<s)] = <p+ q+ s r>
    m = asp.nso
    d2 = numpy.zeros((m, m, m, m))
    p, q = i2[:, 0], i2[:, 1]
    P, Q, Rr, S = p[:, None], q[:, None], p[None, :], q[None, :]
    d2[P, Q, Rr, S] = R
    d2[Q, P, Rr, S] = -R
    d2[P, Q, S, Rr] = -R
    d2[Q, P, S, Rr] = R
    return g, d2


def cumulant(g, d2):
    return d2 - einsum('pr,qs->pqrs', g, g) + einsum('ps,qr->pqrs', g, g)


def gen_fock(df, fbar, vb, n, g, lam):
    '''F[x, y] (x all spin orbitals, y active) of the module docstring.'''
    act = df.act
    fd = fbar[:, act] + einsum('xqrs,qs->xr', vb, g - numpy.diag(n[act]))
    return fd.dot(g) + .5 * einsum('xqrs,yqrs->xy', vb, lam)


def step(df, F, fbar, nact, orbsym, hmin=1e-2, kmax=.1):
    '''Active-virtual rotation K (spatial) from the gradient g_XY = 2 sum_s F[X s, Y s] and the
    approximate diagonal Hessian 2 (Fbar_XX n_Y - F_YY); returns K and max |g|.'''
    nmo, nc, na = df.nmo, df.ncore, df.ncas
    vir = numpy.arange(nc + na, nmo)
    Fa =F[vir][:, :na] + F[vir + nmo][:, na:]                         # sum over spin, [vir, act]
    Ft = numpy.diag(F[df.act[:na]][:, :na] + F[df.act[na:]][:, na:])   # F_YY (spin summed)
    grad = 2 * Fa
    hdiag = 2 * (numpy.diag(fbar)[vir][:, None] * nact[None, :] - Ft[None, :])
    hdiag = numpy.maximum(hdiag, hmin)
    osym = numpy.asarray(orbsym)
    mask = osym[vir][:, None] == osym[nc:nc + na][None, :]
    k = numpy.where(mask, -grad / hdiag, 0.)
    k = numpy.clip(k, -kmax, kmax)
    K = numpy.zeros((nmo, nmo))
    K[numpy.ix_(vir, numpy.arange(nc, nc + na))] = k
    K = K - K.T
    return K, abs(numpy.where(mask, grad, 0.)).max()


def optimise(df, asp, nact, orbsym, s=1., mode='full', target_s=None, maxiter=150, tol=1e-8, gtol=1e-5,
             beta=.5, log=None):
    '''Macro-iterations: eOBDF2 Hamiltonian -> active state -> gradient -> rotation (active-virtual
    step, then active natural orbitals of the damped gamma).  Returns e(eOBDF2), nact, iterations,
    max |gradient| and the convergence flag.'''
    nc, na = df.ncore, df.ncas
    assert len(df.core) == 2 * getattr(df, 'frozen', 0), 'all core orbitals must be frozen'
    osa = numpy.asarray(orbsym[nc:nc + na])
    e_old, conv = None, False
    for it in range(maxiter):
        (c, h, v), fbar, vb, n = build2v(df, nact, s, full=(mode == 'full'))
        e, vec, dm1 = asp.solve(c, h, v, None, target_s=target_s)
        if mode == 'full':
            g, d2 = rdms(asp, vec)
            F = gen_fock(df, fbar, vb, n, g, cumulant(g, d2))
        else:       # quasi-free: D = n, lambda = 0  ->  F[x, y] = Fbar[x, y] n_y
            F = fbar[:, df.act] * n[df.act][None, :]
        K, grad = step(df, F, fbar, nact, orbsym)
        if mode == 'none':
            K, grad = 0. * K, 0.
        gm = (1 - beta) * numpy.diag(nact) + beta * dm1 if it else dm1
        occ, U = sym_eigh(gm, osa)
        if log:
            log('  it %3d  E(eOBDF2) %.8f  |g| %.2e  n %s' % (it, e, grad, numpy.round(occ, 4)))
        conv = (e_old is not None and abs(e - e_old) < tol and grad < gtol
                and abs(occ - nact).max() < 1e-5)
        if conv:
            break
        R = numpy.eye(df.nmo)
        R[nc:nc + na, nc:nc + na] = U
        rotate_orbitals(df, scipy.linalg.expm(K).dot(R))      # = R exp(R^T K R): K first, then NOs
        nact, e_old = occ, e
    return e, nact, it, grad, conv
