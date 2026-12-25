'''Checks: comm3/bare3 vs exact Fock space; ActiveSpace vs PySCF FCI.'''
import itertools
import numpy
from pyscf import ao2mo, gto, mcscf, scf
import check_ncomm as T
from ncomm import comm
from obdf3 import ActiveSpace, bare3, comm3

M = T.M
# (a) vacuum ordering: [X2,Y2] = Z0+Z1+Z2+Z3 exactly
n0 = numpy.zeros(M)
X, Y = T.rand_op(), T.rand_op(True)
X = (0., 0 * X[1], X[2])
Y = (0., 0 * Y[1], Y[2])
Xm, Ym = T.matrix(X, n0), T.matrix(Y, n0)
exact = Xm.dot(Ym) - Ym.dot(Xm)
z0, z1, z2 = comm(X, Y, n0)
z3 = comm3(X, Y, numpy.arange(M))
Zm = T.matrix((z0, z1, z2), n0)
for i, j, k, l, m, n in itertools.product(range(M), repeat=6):
    w = z3[i, j, k, l, m, n]
    if w:
        Zm += w / 36. * T.Ad[i].dot(T.Ad[j]).dot(T.Ad[k]).dot(T.A[n]).dot(T.A[m]).dot(T.A[l])
print('comm3 (vacuum): max|exact - Z| = %.2e' % abs(exact - Zm).max())
# (b) bare3: normal-ordered 3-body has zero projection on ranks <= 2 for quasi-free rho
nq = numpy.random.default_rng(3).uniform(.1, .9, M)
rho = numpy.ones((1, 1))
for p in range(M):
    rho = numpy.kron(rho, numpy.diag([1 - nq[p], nq[p]]))
dc, dh, dv = bare3(z3, nq)
O = dc * numpy.eye(2**M) + T.matrix((0., dh, dv), n0)   # bare lower-rank pieces
O += Zm - T.matrix((z0, z1, z2), n0)                      # bare three-body
tests = T.tests(nq)
print('bare3: max|Tr(rho T+ {O3})| = %.2e' % max(abs(numpy.trace(rho.dot(t.T).dot(O))) for t in tests))
# (c) ActiveSpace vs FCI
mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='6-31g', verbose=0)
mf = scf.RHF(mol).run()
mc = mcscf.CASCI(mf, 4, 2)
mc.kernel()
h1, ec = mc.get_h1eff()
h2 = mc.get_h2eff()
eri = ao2mo.restore(1, h2, 4)
nso = 8
hso = numpy.zeros((nso, nso))
hso[:4, :4] = hso[4:, 4:] = h1
g = numpy.zeros((nso,) * 4)
for a in (0, 4):
    for b in (0, 4):
        g[a:a+4, b:b+4, a:a+4, b:b+4] = eri.transpose(0, 2, 1, 3)
v = g - g.transpose(0, 1, 3, 2)
asp = ActiveSpace(4, (1, 1))
e, vec, dm1 = asp.solve(ec, hso, v)
print('ActiveSpace vs CASCI: %.2e   tr(dm1) = %.6f' % (e - mc.e_tot, numpy.trace(dm1)))
et = ActiveSpace(4, (1, 1)).solve(ec, hso, v, target_s=1.)[0]
print('lowest triplet (Sz=0): %.10f' % et)
