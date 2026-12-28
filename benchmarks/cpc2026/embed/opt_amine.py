'''n-butylamine and n-butylammonium: O2BMP2/cc-pVDZ (c_os 1.2, DF in the correlation
part) structures with the analytic gradient and geomeTRIC.  Start: the RHF/6-31G*
all-trans pentane of perf/geom with the terminal CH3 replaced by NH2 (in-plane H removed) or NH3+.

Usage: python opt_amine.py amine|ammonium -> embed/<name>.json
'''
import json
import os
import sys

from pyscf import gto, scf
from pyscf.geomopt.geometric_solver import optimize

import pycmf

here = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]
out = os.path.join(here, name + '.json')
if os.path.exists(out):
    sys.exit()
lines = open(os.path.join(here, '..', 'perf', 'geom', 'C5H12.xyz')).read().split('\n')[2:19]
atoms = [ln.split() for ln in lines]
atoms[4][0] = 'N'
if name == 'amine':
    del atoms[16]
mol = gto.M(atom=[(a[0], [float(x) for x in a[1:]]) for a in atoms], basis='cc-pvdz',
            charge=int(name == 'ammonium'), verbose=0, max_memory=1500)
mf = scf.RHF(mol).run(conv_tol=1e-11)
mp = pycmf.O2BMP2(mf, c_os=1.2).density_fit()
mp.conv_tol, mp.conv_tol_grad, mp.max_memory, mp.verbose = 1e-10, 1e-6, 1500, 0
mol_eq = optimize(mp, maxsteps=100, convergence_set='GAU_TIGHT')
mf = scf.RHF(mol_eq).run(conv_tol=1e-11)
mp = pycmf.O2BMP2(mf, c_os=1.2).density_fit()
mp.conv_tol, mp.conv_tol_grad, mp.max_memory, mp.verbose = 1e-10, 1e-6, 1500, 0
mp.kernel()
g = mp.nuc_grad_method().kernel()
json.dump({'molecule': name, 'method': 'O2BMP2(c_os=1.2)/cc-pVDZ, DF in the correlation part',
           'charge': mol.charge,
           'symbols': [mol_eq.atom_symbol(i) for i in range(mol_eq.natm)],
           'coords_ang': mol_eq.atom_coords(unit='Ang').tolist(), 'e_tot': mp.e_tot,
           'max_grad': float(abs(g).max()), 'converged': bool(mp.converged)},
          open(out, 'w'), indent=1)
