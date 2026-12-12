'''
Commutators of one- and two-body operators normal-ordered with respect to a
quasi-free (ensemble) state with diagonal occupations n_p in (0, 1)
(spin orbitals).  All cumulants of such a state vanish, so Wick's theorem has
the single-determinant form with the contractions
    <a+_p a_q> = n_p d_pq,   <a_p a+_q> = (1 - n_p) d_pq.
For integer n this is ordinary particle-hole normal ordering.

An operator is a tuple (c, x1, x2):
    c + sum_pq x1[p,q] {p+ q} + 1/4 sum_pqrs x2[p,q,r,s] {p+ q+ s r},
x2 antisymmetric in (p,q) and in (r,s).  Commutators are truncated to
0-, 1- and 2-body parts (the IMSRG(2) truncation); three-body parts dropped.
'''
import numpy


def einsum(*args):
    return numpy.einsum(*args, optimize=True)


def comm(X, Y, n):
    '''[X, Y] truncated to two-body operators.'''
    _, x1, x2 = X
    _, y1, y2 = Y
    nb = 1 - n
    nn = n[:, None] - n[None, :]                           # n_a - n_b
    z0 = einsum('ab,ba,ab->', x1, y1, nn)
    z1 = x1.dot(y1) - y1.dot(x1)
    z2 = 0.
    if y2 is not None:
        z1 += einsum('ab,biaj,ab->ij', x1, y2, nn)
        t = einsum('ia,ajkl->ijkl', x1, y2) - einsum('ijal,ak->ijkl', y2, x1)
        z2 = z2 + t - t.transpose(1, 0, 2, 3) - t.transpose(0, 1, 3, 2) \
            + t.transpose(1, 0, 3, 2)
        z2 = .5 * z2      # each of the two antisymmetrisations is counted twice
    if x2 is not None:
        z1 -= einsum('ab,biaj,ab->ij', y1, x2, nn)
        t = einsum('ia,ajkl->ijkl', y1, x2) - einsum('ijal,ak->ijkl', x2, y1)
        u = t - t.transpose(1, 0, 2, 3) - t.transpose(0, 1, 3, 2) + t.transpose(1, 0, 3, 2)
        z2 = z2 - .5 * u
    if x2 is not None and y2 is not None:
        w = einsum('a,b,c,d->abcd', n, n, nb, nb)
        z0 += .25 * (einsum('abcd,cdab,abcd->', x2, y2, w) - einsum('abcd,cdab,abcd->', y2, x2, w))
        for wa, wc in ((n, nb), (nb, n)):
            xw = x2 * (wa[:, None] * wa[None, :])[None, None]       # weight on a,b of x_ciab
            z1 += .5 * (einsum('ciab,abcj,c->ij', xw, y2, wc)
                        - einsum('ciab,abcj,c->ij', y2 * (wa[:, None] * wa[None, :])[None, None],
                                 x2, wc))
        lad = 1 - n[:, None] - n[None, :]
        z2 = z2 + .5 * (einsum('ijab,abkl,ab->ijkl', x2, y2, lad)
                        - einsum('ijab,abkl,ab->ijkl', y2, x2, lad))
        t = einsum('bjal,aibk,a->ijkl', x2, y2, n) - einsum('bjal,aibk,b->ijkl', x2, y2, n)
        z2 = z2 - (t - t.transpose(1, 0, 2, 3) - t.transpose(0, 1, 3, 2) + t.transpose(1, 0, 3, 2))
    return z0, z1, z2


def add(*ops, coef=None):
    if coef is None:
        coef = [1.] * len(ops)
    c = sum(k * o[0] for k, o in zip(coef, ops))
    x1 = sum(k * o[1] for k, o in zip(coef, ops))
    x2s = [k * o[2] for k, o in zip(coef, ops) if o[2] is not None and not numpy.isscalar(o[2])]
    x2 = sum(x2s) if x2s else None
    return c, x1, x2


def normal_order(c, h, v, n):
    '''Bare (c, h, v) -> normal-ordered (E0, f, v).'''
    f = h + einsum('prqr,r->pq', v, n)
    e0 = c + einsum('pp,p->', h, n) + .5 * einsum('pqpq,p,q->', v, n, n)
    return e0, f, v


def bare(e0, f, v, n):
    '''Normal-ordered -> bare (c, h, v).'''
    h = f - einsum('prqr,r->pq', v, n)
    c = e0 - einsum('pp,p->', h, n) - .5 * einsum('pqpq,p,q->', v, n, n)
    return c, h, v


def comm_proj(X, Y, n, O):
    '''[X, Y] like comm, but only the scalar and the blocks with all indices
    in O (1- and 2-body) are returned: (z0, z1[O,O], z2[O,O,O,O]).'''
    _, x1, x2 = X
    _, y1, y2 = Y
    nb = 1 - n
    nn = n[:, None] - n[None, :]
    a = numpy.arange(len(n))
    z0 = einsum('ab,ba,ab->', x1, y1, nn)
    z1 = x1[O].dot(y1[:, O]) - y1[O].dot(x1[:, O])
    z2 = 0.
    ooao, aooo = numpy.ix_(O, O, a, O), numpy.ix_(a, O, O, O)
    aoao = numpy.ix_(a, O, a, O)
    ooaa, aaoo = numpy.ix_(O, O, a, a), numpy.ix_(a, a, O, O)

    def onebody_twobody(p1, q2, sign):
        # sign * [p1, q2] restricted
        z1_ = sign * einsum('ab,biaj,ab->ij', p1, q2[aoao], nn)
        t = einsum('ia,ajkl->ijkl', p1[O], q2[aooo]) - einsum('ijal,ak->ijkl', q2[ooao], p1[:, O])
        u = t - t.transpose(1, 0, 2, 3) - t.transpose(0, 1, 3, 2) + t.transpose(1, 0, 3, 2)
        return z1_, .5 * sign * u

    if y2 is not None:
        d1, d2 = onebody_twobody(x1, y2, 1.)
        z1, z2 = z1 + d1, z2 + d2
    if x2 is not None:
        d1, d2 = onebody_twobody(y1, x2, -1.)
        z1, z2 = z1 + d1, z2 + d2
    if x2 is not None and y2 is not None:
        w = einsum('a,b,c,d->abcd', n, n, nb, nb)
        z0 += .25 * (einsum('abcd,cdab,abcd->', x2, y2, w) - einsum('abcd,cdab,abcd->', y2, x2, w))
        aoaa, aaao = numpy.ix_(a, O, a, a), numpy.ix_(a, a, a, O)
        for wa, wc in ((n, nb), (nb, n)):
            ww = (wa[:, None] * wa[None, :])[None, None]
            z1 += .5 * (einsum('ciab,abcj,c->ij', x2[aoaa] * ww, y2[aaao], wc)
                        - einsum('ciab,abcj,c->ij', y2[aoaa] * ww, x2[aaao], wc))
        lad = 1 - n[:, None] - n[None, :]
        z2 = z2 + .5 * (einsum('ijab,abkl,ab->ijkl', x2[ooaa], y2[aaoo], lad)
                        - einsum('ijab,abkl,ab->ijkl', y2[ooaa], x2[aaoo], lad))
        t = (einsum('bjal,aibk,a->ijkl', x2[aoao], y2[aoao], n)
             - einsum('bjal,aibk,b->ijkl', x2[aoao], y2[aoao], n))
        z2 = z2 - (t - t.transpose(1, 0, 2, 3) - t.transpose(0, 1, 3, 2) + t.transpose(1, 0, 3, 2))
    return z0, z1, z2


def comm1(X, Y, n):
    '''Scalar and one-body parts of [X, Y] (same terms as comm, O(N^5)).'''
    _, x1, x2 = X
    _, y1, y2 = Y
    nb = 1 - n
    nn = n[:, None] - n[None, :]
    z0 = einsum('ab,ba,ab->', x1, y1, nn)
    z1 = x1.dot(y1) - y1.dot(x1)
    if y2 is not None:
        z1 += einsum('ab,biaj,ab->ij', x1, y2, nn)
    if x2 is not None:
        z1 -= einsum('ab,biaj,ab->ij', y1, x2, nn)
    if x2 is not None and y2 is not None:
        w = einsum('a,b,c,d->abcd', n, n, nb, nb)
        z0 += .25 * (einsum('abcd,cdab,abcd->', x2, y2, w) - einsum('abcd,cdab,abcd->', y2, x2, w))
        for wa, wc in ((n, nb), (nb, n)):
            ww = (wa[:, None] * wa[None, :])[None, None]
            z1 += .5 * (einsum('ciab,abcj,c->ij', x2 * ww, y2, wc)
                        - einsum('ciab,abcj,c->ij', y2 * ww, x2, wc))
    return z0, z1
