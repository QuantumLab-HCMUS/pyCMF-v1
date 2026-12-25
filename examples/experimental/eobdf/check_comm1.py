import numpy
from ncomm import comm, comm1
rng = numpy.random.default_rng(1)
M = 8
n = rng.uniform(0, 1, M)
def rnd2():
    x = rng.normal(size=(M,) * 4)
    x = x - x.transpose(1, 0, 2, 3)
    return x - x.transpose(0, 1, 3, 2)
X = (0., rng.normal(size=(M, M)), rnd2())
Y = (0., rng.normal(size=(M, M)), rnd2())
a, b = comm(X, Y, n), comm1(X, Y, n)
print('comm1 vs comm: %.1e %.1e' % (abs(a[0] - b[0]), abs(a[1] - b[1]).max()))
