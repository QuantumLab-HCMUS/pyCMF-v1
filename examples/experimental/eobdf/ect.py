'''
Non-perturbative ensemble canonical transformation (eCT), diagnostic.

    Hbar = e^{-A} H e^{A},   A = T - T+  (singles + doubles, hole -> particle,
                                          all-active excluded)
evaluated by the recursive BCH series with every commutator truncated to
two-body operators (quasi-free normal order, only the active 1-RDM).  The
amplitudes solve the regularised (DSRG-type) equations
    t <- (Hbar_od + D t) (1 - exp(-s D^2)) / D,
D = eps_hole - eps_particle from the block-diagonal ensemble Fock.  With
s -> infinity this is the linearised CT (LCT) of Yanai and Chan with the
quasi-free instead of the cumulant-based normal ordering.
'''
import numpy
from pyscf import lib

from ncomm import add, bare, comm, normal_order
from obdf2 import rotate, semicanonical
from obdf3 import _excitation_part
from oodf import spaces


def bch(H, A, n, tol=1e-8, kmax=12):
    out, C = H, H
    for k in range(1, kmax + 1):
        C = comm(C, A, n)
        C = (C[0] / k, C[1] / k, C[2] / k)
        out = add(out, C)
        if max(abs(C[1]).max(), abs(C[2]).max()) < tol:
            break
    return out, k


def solve_amplitudes(df, nact, s=.5, maxiter=60, tol=1e-6, log=None, A0=None):
    '''Returns Hbar (normal-ordered, natural-orbital basis), A, U, n.'''
    n = df.occupations(nact)
    H = normal_order(df.enuc, df.h, df.v, n)
    blocks, hole, part = spaces(df)
    # commutators in the natural-orbital basis (diagonal n); amplitudes are
    # updated in the semicanonical basis (U rotates within the blocks)
    U, eps = semicanonical(H[1], blocks)
    M = len(eps)
    act = df.act
    D1 = eps[None, :] - eps[:, None]                                  # [a,i]
    D2 = (eps[None, None, :, None] + eps[None, None, None, :]
          - eps[:, None, None, None] - eps[None, :, None, None])     # [a,b,i,j]
    with numpy.errstate(divide='ignore', invalid='ignore'):
        R1 = numpy.where(abs(D1) > 1e-12, -numpy.expm1(-s * D1 ** 2) / D1, 0.)
        R2 = numpy.where(abs(D2) > 1e-12, -numpy.expm1(-s * D2 ** 2) / D2, 0.)
    m1, m2 = _excitation_part((0., numpy.ones((M, M)), numpy.ones((M,) * 4)),
                              hole, part, act, M)
    m1, m2 = m1 > 0, m2 > 0

    def to_A(t1, t2):
        return rotate((0., t1 - t1.T, t2 - t2.transpose(2, 3, 0, 1)), U)

    t1, t2 = numpy.zeros((M, M)), numpy.zeros((M,) * 4)
    if A0 is not None:
        A0s = rotate(A0, U.T)
        t1, t2 = numpy.where(m1, A0s[1], 0.), numpy.where(m2, A0s[2], 0.)
    diis = lib.diis.DIIS()
    diis.space = 8
    for it in range(maxiter):
        A = to_A(t1, t2)
        Hb, k = bch(H, A, n)
        Hs = rotate(Hb, U.T)
        r1 = numpy.where(m1, Hs[1], 0.)
        r2 = numpy.where(m2, Hs[2], 0.)
        n1 = numpy.where(m1, (r1 + D1 * t1) * R1, 0.)
        n2 = numpy.where(m2, (r2 + D2 * t2) * R2, 0.)
        dt = max(abs(n1 - t1).max(), abs(n2 - t2).max())
        if log:
            log('    eCT it %2d  E0 %.8f  |dt| %.2e  nbch %d' % (it, Hb[0], dt, k))
        if dt < tol:
            break
        vec = diis.update(numpy.concatenate([n1.ravel(), n2.ravel()]))
        t1, t2 = vec[:M * M].reshape(M, M), vec[M * M:].reshape((M,) * 4)
    return Hb, A, U, n


def active(Hb, act, n):
    ix1, ix2 = numpy.ix_(act, act), numpy.ix_(act, act, act, act)
    return bare(Hb[0], Hb[1][ix1], Hb[2][ix2], n[act])
