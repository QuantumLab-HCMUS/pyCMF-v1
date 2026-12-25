'''Check ncomm.comm against exact Fock-space commutators for a quasi-free
state with random fractional occupations: Tr(rho {T} ([X,Y] - Z)) = 0 for all
normal-ordered T of rank <= 2 (the dropped three-body part is orthogonal).'''
import itertools

import numpy

from ncomm import bare, comm, normal_order

M = 6
rng = numpy.random.default_rng(7)
I2, Z2 = numpy.eye(2), numpy.diag([1., -1.])
low = numpy.array([[0., 1.], [0., 0.]])
A = []
for p in range(M):
    m = numpy.ones((1, 1))
    for q in range(M):
        m = numpy.kron(m, Z2 if q < p else (low if q == p else I2))
    A.append(m)
Ad = [a.T for a in A]


def rand_op(antiherm=False):
    x1 = rng.normal(size=(M, M))
    x2 = rng.normal(size=(M, M, M, M))
    x2 = x2 - x2.transpose(1, 0, 2, 3)
    x2 = x2 - x2.transpose(0, 1, 3, 2)
    if antiherm:
        x1 = x1 - x1.T
        x2 = x2 - x2.transpose(2, 3, 0, 1)
    return rng.normal(), x1, x2


def matrix(op, n):
    c, h, v = bare(*op, n)
    out = c * numpy.eye(2**M)
    out += sum(h[p, q] * Ad[p].dot(A[q]) for p in range(M) for q in range(M) if h[p, q] != 0)
    for p, q, r, s in itertools.product(range(M), repeat=4):
        if abs(v[p, q, r, s]) > 0:
            out += .25 * v[p, q, r, s] * Ad[p].dot(Ad[q]).dot(A[s]).dot(A[r])
    return out


def tests(n):
    '''Normal-ordered rank-0,1,2 test operators.'''
    out = [numpy.eye(2**M)]
    z = numpy.zeros((M, M))
    for p, q in itertools.product(range(M), repeat=2):
        h = z.copy()
        h[p, q] = 1
        out.append(matrix((0., h, numpy.zeros((M,) * 4)), n))
    for p, q, r, s in itertools.product(range(M), repeat=4):
        if p < q and r < s:
            v = numpy.zeros((M,) * 4)
            v[p, q, r, s], v[q, p, r, s], v[p, q, s, r], v[q, p, s, r] = 1, -1, -1, 1
            out.append(matrix((0., z, v), n))
    return out


n = rng.uniform(.05, .95, size=M)
rho = numpy.ones((1, 1))
for p in range(M):
    rho = numpy.kron(rho, numpy.diag([1 - n[p], n[p]]))
# normal ordering round trip and <{O}> = 0
X = rand_op()
assert numpy.allclose(normal_order(*bare(*X, n), n)[1], X[1])
assert abs(numpy.trace(rho.dot(matrix(X, n))) - X[0]) < 1e-10
T = tests(n)
for label, (X, Y) in {'1b1b': ((0, rand_op()[1], None), (0, rand_op()[1], None)),
                      '1b2b': ((0, rand_op()[1], None), rand_op()),
                      '2b2b': ((0, 0 * rand_op()[1], rand_op()[2]), (0, 0 * rand_op()[1], rand_op()[2])),
                      'full': (rand_op(), rand_op(True))}.items():
    Xm = matrix((X[0], X[1], X[2] if X[2] is not None else numpy.zeros((M,) * 4)), n)
    Ym = matrix((Y[0], Y[1], Y[2] if Y[2] is not None else numpy.zeros((M,) * 4)), n)
    exact = Xm.dot(Ym) - Ym.dot(Xm)
    z0, z1, z2 = comm(X, Y, n)
    Zm = matrix((z0, z1, z2 if not numpy.isscalar(z2) else numpy.zeros((M,) * 4)), n)
    d = exact - Zm
    err = max(abs(numpy.trace(rho.dot(t.conj().T).dot(d))) for t in T)
    print('%-5s max |Tr(rho T+ ([X,Y]-Z))| = %.2e' % (label, err))
