'''
lambda2 recovery of truncated three-body intermediates.

A three-body operator normal-ordered w.r.t. the quasi-free ensemble differs
from its generalised (Kutzelnigg-Mukherjee) normal-ordered form w.r.t. the
correlated active state Psi by cumulant contractions:
    {3}_qf = {3}_g + sum lambda2 {1}_g + lambda3.
Dropping only {3}_g (as MR-LDSRG(2) does) keeps the one-body piece
    d1[k,n] = 1/4 sum_{ijlm in act} z[ijk,lmn] lambda2[ij,lm]
(lambda3 is a scalar and drops out of every further commutator).
Only the active 2-RDM of the solver is needed.
'''
import numpy

from ncomm import einsum


def rdm2_so(asp, vec):
    '''Spin-orbital 2-RDM G[p,q,r,s] = <p+ q+ s r> and 1-RDM of the active space.'''
    i2, D2 = asp._stack(2)
    nso = asp.nso
    av = einsum('Pxi,i->Px', D2, vec)
    G = numpy.zeros((nso,) * 4)
    g = av.dot(av.T)
    p, q = i2[:, 0], i2[:, 1]
    for a, (r, s) in enumerate(zip(p, q)):
        G[p, q, r, s] = g[:, a]
        G[q, p, r, s] = -g[:, a]
        G[p, q, s, r] = -g[:, a]
        G[q, p, s, r] = g[:, a]
    _, D1 = asp._stack(1)
    a1 = einsum('pxi,i->px', D1, vec)
    return G, a1.dot(a1.T)


def cumulant2(G, g1):
    return G - einsum('pr,qs->pqrs', g1, g1) + einsum('ps,qr->pqrs', g1, g1)


def _f(x2, y2, lam, act):
    '''1/4 sum lam[ij,lm] z[ijk,lmn] for t[ijk,lmn] = sum_a x[ijla] y[akmn],
    z = P(ij/k) P(l/mn) t.'''
    A = act
    out = 0.
    xa = x2[numpy.ix_(A, A, A)]           # x[i,j,l,:]
    xk = x2[:, A][:, :, A]                # x[k,j,l,a] (k any)
    # tau = id on (lmn)
    # sigma = id:   t[i,j,k,l,m,n] = x[i,j,l,a] y[a,k,m,n]
    out = out + einsum('ijlm,ijla,akmn->kn', lam, xa, y2[:, :, A])
    # sigma = (ik): -t[k,j,i,l,m,n] = -x[k,j,l,a] y[a,i,m,n]
    out = out - einsum('ijlm,kjla,aimn->kn', lam, xk, y2[:, A][:, :, A])
    # sigma = (jk): -t[i,k,j,l,m,n] = -x[i,k,l,a] y[a,j,m,n]
    out = out - einsum('ijlm,ikla,ajmn->kn', lam, x2[A][:, :, A], y2[:, A][:, :, A])
    # tau = (lm): -t[., m,l,n]  ->  x[.,.,m,a] y[a,.,l,n]
    out = out - einsum('ijlm,ijma,akln->kn', lam, xa, y2[:, :, A])
    out = out + einsum('ijlm,kjma,ailn->kn', lam, xk, y2[:, A][:, :, A])
    out = out + einsum('ijlm,ikma,ajln->kn', lam, x2[A][:, :, A], y2[:, A][:, :, A])
    # tau = (ln): -t[., n,m,l]  ->  x[.,.,n,a] y[a,.,m,l]
    out = out - einsum('ijlm,ijna,akml->kn', lam, x2[A][:, A], y2[:, :, A][:, :, :, A])
    out = out + einsum('ijlm,kjna,aiml->kn', lam, x2[:, A], y2[:, A][:, :, A][:, :, :, A])
    out = out + einsum('ijlm,ikna,ajml->kn', lam, x2[A][:, :, :], y2[:, A][:, :, A][:, :, :, A])
    return .25 * out


def delta1(X, Y, lam, act):
    '''One-body lambda2 piece of the three-body part of [X, Y].'''
    if X[2] is None or Y[2] is None:
        return 0.
    return _f(X[2], Y[2], lam, act) - _f(Y[2], X[2], lam, act)
