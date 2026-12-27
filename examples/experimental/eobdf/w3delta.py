'''Cumulant-free three-body correction <W3>_0[lambda3 = 0] (development, 15/12/2026).
With the quasi-free normal order of an ensemble whose spin-orbital occupations n differ from the
1-RDM of the state (spatially averaged gamma for degenerate manifolds, spin-averaged gamma for
high-spin states), the expectation of the normal-ordered three-body operator is
    <:p+ q+ r+ u t s:> = lambda3 + A(delta lambda2) + A(delta delta delta),   delta = gamma_Psi - n,
not lambda3 alone.  The delta terms need only the 1- and 2-RDM of the state; dropping lambda3 gives a
correction that vanishes when gamma_Psi = n and needs no 3-RDM.
Conventions as in obdf3: W3 = (1/36) sum w3[pqr,stu] p+ q+ r+ u t s (antisymmetric w3), spin orbitals
[alpha | beta] of the active space; ActiveSpace.a[k][(t0<t1<..)] = a_tk-1 ... a_t0.'''
import itertools

import numpy

from ncomm import einsum


def _full(asp, k, vec):
    '''k-RDM <p1+ .. pk+ qk .. q1> as a full antisymmetric spin-orbital tensor'''
    nso = asp.nso
    tups, D = asp._stack(k)
    av = einsum('Pxi,i->Px', D, vec)
    g = av.dot(av.T)                                  # ordered tuples
    out = numpy.zeros((nso,) * (2 * k))
    perms = [(p, (-1) ** sum(1 for i in range(k) for j in range(i + 1, k) if p[i] > p[j]))
             for p in itertools.permutations(range(k))]
    for a, ta in enumerate(tups):
        for b, tb in enumerate(tups):
            v = g[a, b]
            if v == 0.:
                continue
            for pa, sa in perms:
                ia = tuple(ta[i] for i in pa)
                for pb, sb in perms:
                    out[ia + tuple(tb[i] for i in pb)] = sa * sb * v
    return out


def rdms(asp, vec):
    _, D1 = asp._stack(1)
    av = einsum('pxi,i->px', D1, vec)
    g1 = av.dot(av.T)
    G2 = _full(asp, 2, vec) if 2 in asp.a else None
    G3 = _full(asp, 3, vec) if 3 in asp.a else None
    return g1, G2, G3


def _anti_c(T):
    '''(1 - P_pq - P_pr) on the creation indices of T[p,q,r,s,t,u] (T antisymmetric in q,r)'''
    return T - T.transpose(1, 0, 2, 3, 4, 5) - T.transpose(2, 1, 0, 3, 4, 5)


def _anti_a(T):
    return T - T.transpose(0, 1, 2, 4, 3, 5) - T.transpose(0, 1, 2, 5, 4, 3)


def det3(d):
    T = einsum('ps,qt,ru->pqrstu', d, d, d)
    out = numpy.zeros_like(T)
    for p in itertools.permutations(range(3)):
        sgn = (-1) ** sum(1 for i in range(3) for j in range(i + 1, 3) if p[i] > p[j])
        out += sgn * T.transpose(0, 1, 2, *[3 + i for i in p])
    return out


def one_lam2(d, lam2):
    '''A(d lambda2): sum over the creation/annihilation index paired by d, with signs'''
    return _anti_a(_anti_c(einsum('ps,qrtu->pqrstu', d, lam2)))


def cumulants(g1, G2, G3):
    lam2 = G2 - einsum('ps,qt->pqst', g1, g1) + einsum('pt,qs->pqst', g1, g1)
    lam3 = None if G3 is None else G3 - det3(g1) - one_lam2(g1, lam2)
    return lam2, lam3


def correction(asp, w3, n, vec):
    '''(<:W3:> with lambda3 dropped, lambda3 part) for the state vec; n = spin-orbital occupations of the
    ensemble in the active space.  Their sum is the exact <:W3:> (checked by the caller).'''
    g1, G2, G3 = rdms(asp, vec)
    if G2 is None:
        return 0., 0.
    lam2, lam3 = cumulants(g1, G2, numpy.zeros((asp.nso,) * 6) if G3 is None else G3)
    d = g1 - numpy.diag(n)
    X = det3(d) + one_lam2(d, lam2)
    e_x = einsum('pqrstu,pqrstu->', w3, X) / 36.
    e_l = 0. if G3 is None else einsum('pqrstu,pqrstu->', w3, lam3) / 36.
    return float(e_x), float(e_l)
