'''CH2 adiabatic singlet-triplet gap, cc-pVTZ.  Each state is optimised with the analytic
gradient of the method itself (all electrons, DF); at that geometry the energy is
recomputed with frozen core and frozen core + FNO (1e-5, 1e-4).  Starting structures:
examples/07-frozen_fno.py (re-optimised).

Usage: python run_ch2.py METHOD -> ch2/METHOD.json
'''
import json
import os
import sys
import time

from pyscf import gto, scf
from pyscf.geomopt.geometric_solver import optimize

import pycmf

METHODS = {'OBMP2': (pycmf.OBMP2, {}), 'O2BMP2': (pycmf.O2BMP2, {'c_os': 1.2}),
           'OBDH': (pycmf.OBDH, {'xc': 'B2PLYP'}),
           'OBDH54': (pycmf.OBDH, {'ax': 0.5, 'ac': 0.4}),   # OBDH paper parameters, B88/LYP
           'O2BDH': (pycmf.O2BDH, {'c_os': 1.2, 'ax': 0.5, 'ac': 0.4})}
START = {'singlet': ('C 0 0 0; H 0 0.8623 0.6845; H 0 -0.8623 0.6845', 0),
         'triplet': ('C 0 0 0; H 0 0.9972 0.3987; H 0 -0.9972 0.3987', 2)}
SETTINGS = {'all': {}, 'fc': {'frozen': 'auto'},
            'fc+fno1e-5': {'frozen': 'auto', 'fno_thresh': 1e-5},
            'fc+fno1e-4': {'frozen': 'auto', 'fno_thresh': 1e-4}}
name = sys.argv[1]
out = os.path.join(os.path.dirname(__file__), '%s.json' % name)
cls, kw = METHODS[name]


def make(mol, **opt):
    mf = (scf.RHF if mol.spin == 0 else scf.UHF)(mol).density_fit().run(conv_tol=1e-11)
    mp = cls(mf, **kw, **opt).density_fit()
    mp.conv_tol, mp.conv_tol_grad, mp.verbose = 1e-11, 1e-7, 0
    return mp


def make_grad(mol):
    mf = (scf.RHF if mol.spin == 0 else scf.UHF)(mol).run(conv_tol=1e-11)
    mp = cls(mf, **kw).density_fit()
    mp.conv_tol, mp.conv_tol_grad, mp.verbose = 1e-11, 1e-7, 0
    return mp


res = {'method': name, 'basis': 'cc-pvtz'}
t0 = time.time()
conv = {'convergence_energy': 1e-7, 'convergence_grms': 1e-5, 'convergence_gmax': 2e-5,
        'convergence_drms': 4e-5, 'convergence_dmax': 8e-5}
for state, (atom, spin) in START.items():
    mol = gto.M(atom=atom, basis='cc-pvtz', spin=spin, verbose=0)
    mp = make_grad(mol)
    mp.kernel()
    mol_eq = optimize(mp, maxsteps=60, **conv)
    c = mol_eq.atom_coords(unit='Ang')
    import numpy
    r = numpy.linalg.norm(c[1] - c[0])
    a = numpy.degrees(numpy.arccos(numpy.dot(c[1] - c[0], c[2] - c[0]) / r
                                   / numpy.linalg.norm(c[2] - c[0])))
    d = {'coords_ang': c.tolist(), 'r_CH': r, 'angle_HCH': a}
    for label, opt in SETTINGS.items():
        mp = make(mol_eq, **opt)
        mp.kernel()
        d['e_' + label] = mp.e_tot
        d['conv_' + label] = bool(mp.converged)
    res[state] = d
res['gap_kcal'] = {k: (res['singlet']['e_' + k] - res['triplet']['e_' + k]) * 627.5095
                   for k in SETTINGS}
res['time_s'] = time.time() - t0
json.dump(res, open(out, 'w'), indent=1)
