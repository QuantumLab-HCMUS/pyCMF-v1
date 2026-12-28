'''Bond lengths: geomeTRIC optimisation with the analytic pyCMF gradient (DF), cc-pVDZ,
all electrons.  Starting structures = those of the prototype benchmark
(Docs/obdh_calc/grad_obmp2/bench_geom.py); the final structures are re-optimised, and
the reference is CCSD(T)/cc-pVDZ from the same benchmark (results/CCSDT_*.json).

Usage: python run_geom.py METHOD MOLECULE -> geom/METHOD_MOLECULE.json
'''
import json
import os
import sys
import time

from pyscf import gto, scf
from pyscf.geomopt.geometric_solver import optimize

import pycmf

MOLS = {
    'H2O': 'O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
    'NH3': 'N 0 0 0.11; H 0 0.94 -0.26; H 0.814 -0.47 -0.26; H -0.814 -0.47 -0.26',
    'CH4': 'C 0 0 0; H 0.63 0.63 0.63; H -0.63 -0.63 0.63; H -0.63 0.63 -0.63; H 0.63 -0.63 -0.63',
    'HF': 'H 0 0 0; F 0 0 0.92',
    'N2': 'N 0 0 0; N 0 0 1.10',
    'CO': 'C 0 0 0; O 0 0 1.13',
    'HCN': 'H 0 0 -1.07; C 0 0 0; N 0 0 1.16',
    'C2H2': 'H 0 0 -1.66; C 0 0 -0.60; C 0 0 0.60; H 0 0 1.66',
    'H2CO': 'C 0 0 0; O 0 0 1.21; H 0 0.94 -0.59; H 0 -0.94 -0.59',
    'F2': 'F 0 0 0; F 0 0 1.41',
    'C2H4': 'C 0 0 0.67; C 0 0 -0.67; H 0 0.92 1.24; H 0 -0.92 1.24; H 0 0.92 -1.24; H 0 -0.92 -1.24',
    'CO2': 'O 0 0 -1.16; C 0 0 0; O 0 0 1.16',
}

METHODS = {'OBMP2': (pycmf.OBMP2, {}), 'O2BMP2': (pycmf.O2BMP2, {'c_os': 1.2}),
           'OBDH': (pycmf.OBDH, {'xc': 'B2PLYP'}),
           'OBDH54': (pycmf.OBDH, {'ax': 0.5, 'ac': 0.4}),
           'O2BDH': (pycmf.O2BDH, {'c_os': 1.2, 'ax': 0.5, 'ac': 0.4})}   # OBDH paper parameters
name, mname = sys.argv[1], sys.argv[2]
out = os.path.join(os.path.dirname(__file__), '%s_%s.json' % (name, mname))
if os.path.exists(out):
    sys.exit()
mol = gto.M(atom=MOLS[mname], basis='cc-pvdz', verbose=0)
cls, kw = METHODS[name]


def make(mol):
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    mp = cls(mf, **kw).density_fit()
    mp.conv_tol, mp.conv_tol_grad, mp.verbose = 1e-11, 1e-7, 0
    return mp


t0 = time.time()
mp = make(mol)
mp.kernel()
conv = {'convergence_energy': 1e-7, 'convergence_grms': 1e-5, 'convergence_gmax': 2e-5,
        'convergence_drms': 4e-5, 'convergence_dmax': 8e-5}
mol_eq = optimize(mp, maxsteps=60, **conv)
mp = make(mol_eq)
mp.kernel()
g = mp.nuc_grad_method().kernel()
json.dump({'method': name, 'molecule': mname, 'basis': 'cc-pvdz', 'df': True,
           'symbols': [mol_eq.atom_symbol(i) for i in range(mol_eq.natm)],
           'coords_ang': mol_eq.atom_coords(unit='Ang').tolist(), 'e_tot': mp.e_tot,
           'converged': bool(mp.converged), 'max_grad': float(abs(g).max()),
           'time_s': time.time() - t0}, open(out, 'w'), indent=1)
