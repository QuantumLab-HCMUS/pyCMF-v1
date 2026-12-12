'''Check: block2 on an eOBDF3 effective Hamiltonian (N2 CAS(6,6)) vs exact diagonalisation.'''
import os
import warnings

import numpy
from pyscf import lib
import run3
from obdf2 import Downfold
from obdf3 import ActiveSpace
from oodf import build3
from dmrg_eff import solve, spinfree
warnings.simplefilter('ignore')
lib.num_threads(2)
os.environ['NO_NEVPT2'] = '1'
sd = run3.SYS['N2fc']
mol, hf, mc, res = run3.setup('N2fc', 1.4288, {})
C, n0, osa = run3.orbitals(hf, mc, 'rhf', sd)
df = Downfold(mol, C, 4, 6, 6)
core_e = [numpy.dot(C[:, k], hf.get_fock().dot(C[:, k])) for k in range(4)]
df.frozen_idx = numpy.argsort(core_e)[:2]
c, h, v, _ = build3(df, n0, 1., singles1=True, singles2=True)
asp = ActiveSpace(6, (3, 3), osa, 0)
e_ex = asp.solve(c, h, v, None)[0]
c0, h1, g2, err = spinfree(c, h, v, 6)
print('spin-free error %.1e, g 8-fold asymmetry %.1e' % (err, abs(g2 - g2.transpose(1, 0, 2, 3)).max()))
e_d, dm = solve(h1, g2, c0, 6, 6, osa, M=500, tag='t66')
print('exact %.10f  DMRG %.10f  diff %.2e  tr(dm) %.6f' % (e_ex, e_d, e_d - e_ex, numpy.trace(dm)))
