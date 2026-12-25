import numpy
from obdf3 import comm3
from lam2 import delta1
rng = numpy.random.default_rng(3)
M = 7
act = numpy.array([1, 2, 4, 5])
def rnd2():
    x = rng.normal(size=(M,) * 4)
    x = x - x.transpose(1, 0, 2, 3)
    return x - x.transpose(0, 1, 3, 2)
X, Y = (0., None, rnd2()), (0., None, rnd2())
lam = rng.normal(size=(4,) * 4)
lam = lam - lam.transpose(1, 0, 2, 3)
lam = lam - lam.transpose(0, 1, 3, 2)
z = comm3(X, Y, numpy.arange(M))
ref = .25 * numpy.einsum('ijlm,ijklmn->kn', lam, z[numpy.ix_(act, act, range(M), act, act, range(M))])
print('delta1 vs brute force: %.2e (norm %.2e)' % (abs(delta1(X, Y, lam, act) - ref).max(), abs(ref).max()))
