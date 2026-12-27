'''Independent check of a retried FCI reference (commit 18/12): a fresh FCI of the A1 singlets of LiF at R
with nr = 6 roots, max_space 30, max_cycle 1000 and conv_tol 1e-10, on the same SCF orbitals and frozen
core as es_bench.stage_fci.  Prints the energies, convergence and <S^2>, so that the two targets
(the lowest two A1 singlets) can be compared with the es_bench retry.
    python check_lif_fci.py R'''
import sys

import numpy
from pyscf import mcscf
from pyscf.fci import spin_op

import es_bench as B

r = float(sys.argv[1])
ctx = B.setup('LiF', r)
mol, C, nfz = ctx['mol'], ctx['C'], ctx['nfz']
norb, ne = C.shape[1] - nfz, B.nelec(mol.nelectron - 2 * nfz, 0)
f = mcscf.CASCI(ctx['mf'], norb, ne)
f.verbose = 0
f.fcisolver = B.solver(mol, B.irid(ctx, 'A1'), 0, 6, tol=1e-10)
f.fcisolver.max_space, f.fcisolver.max_cycle = 30, 1000
f.kernel(C)
s2 = [float(spin_op.spin_square0(c, norb, ne)[0]) for c in f.ci]
print('LiF %.2f A1 S=0 nr=6: E %s' % (r, numpy.round(f.e_tot, 10).tolist()))
print('  conv %s' % numpy.atleast_1d(f.fcisolver.converged).tolist())
print('  <S^2> %s' % numpy.round(s2, 6).tolist(), flush=True)
