'''Bond lengths: geomeTRIC optimisation with the analytic pyCMF gradient (DF, RI-C),
cc-pVTZ, frozen core (frozen='auto').  Starting structure = the cc-pVDZ structure of the
same method (geom/METHOD_MOL.json), re-optimised.  Reference: experimental r_e.

Usage: python run_geom_tz.py METHOD MOLECULE -> geom_tz/METHOD_MOLECULE.json
'''
import json
import os
import resource
import sys
import time

from pyscf import gto, scf
from pyscf.geomopt.geometric_solver import optimize

import pycmf

here = os.path.dirname(os.path.abspath(__file__))
METHODS = {'OBMP2': (pycmf.OBMP2, {}), 'O2BMP2': (pycmf.O2BMP2, {'c_os': 1.2}),
           'OBDH': (pycmf.OBDH, {'xc': 'B2PLYP'}),
           'OBDH54': (pycmf.OBDH, {'ax': 0.5, 'ac': 0.4}),   # OBDH paper parameters, B88/LYP
           'O2BDH': (pycmf.O2BDH, {'c_os': 1.2, 'ax': 0.5, 'ac': 0.4})}
name, mname = sys.argv[1], sys.argv[2]
out = os.path.join(here, '%s_%s.json' % (name, mname))
if os.path.exists(out):
    sys.exit()
dzname = 'OBDH' if name == 'OBDH54' else name   # start: cc-pVDZ structure (OBDH54: the B2PLYP one)
dz = json.load(open(os.path.join(here, '..', 'geom', '%s_%s.json' % (dzname, mname))))
atom = [(s, c) for s, c in zip(dz['symbols'], dz['coords_ang'])]
mol = gto.M(atom=atom, basis='cc-pvtz', verbose=0, max_memory=700)
cls, kw = METHODS[name]


def make(mol):
    mf = scf.RHF(mol)
    mf.max_memory = 350          # direct SCF: no incore ERI
    mf.conv_tol = 1e-11
    mf.kernel()
    mp = cls(mf, frozen='auto', **kw).density_fit()
    mp.conv_tol, mp.conv_tol_grad, mp.verbose, mp.max_memory = 1e-11, 1e-7, 0, 700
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
json.dump({'method': name, 'molecule': mname, 'basis': 'cc-pvtz', 'df': 'RI-C',
           'frozen': 'auto', 'symbols': [mol_eq.atom_symbol(i) for i in range(mol_eq.natm)],
           'coords_ang': mol_eq.atom_coords(unit='Ang').tolist(), 'e_tot': mp.e_tot,
           'converged': bool(mp.converged), 'max_grad': float(abs(g).max()),
           'time_s': time.time() - t0,
           'maxrss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024},
          open(out, 'w'), indent=1)
