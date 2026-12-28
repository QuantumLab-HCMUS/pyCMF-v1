'''cc-pVTZ (frozen core) bond lengths: values, change from cc-pVDZ, and errors against the
experimental r_e values verified on CCCBDB / NIST WebBook (Huber-Herzberg for diatomics,
Hoy-Bunker 1979 for H2O, CCCBDB 1979Hir for CH4).'''
import json

import numpy as np

import os
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)  # data paths below are relative to this directory
REF = 'ref_prototype/results'
MOLS = 'HF H2O NH3 CH4 N2 CO HCN C2H2 H2CO F2 C2H4 CO2'.split()
EXP = {('HF', 'H0-F1'): 0.916808, ('N2', 'N0-N1'): 1.097685, ('CO', 'C0-O1'): 1.128323,
       ('F2', 'F0-F1'): 1.41193, ('H2O', 'O0-H1'): 0.958, ('CH4', 'C0-H1'): 1.087}
METH = ('OBMP2', 'O2BMP2', 'OBDH')


def bond(xyz, k):
    a, b = k.split('-')
    i, j = (int(''.join(c for c in s if c.isdigit())) for s in (a, b))
    return float(np.linalg.norm(np.asarray(xyz[i]) - np.asarray(xyz[j])))


err = {m: [] for m in METH}
print('%-5s %-7s %8s ' % ('mol', 'bond', 'exp r_e') + ' '.join('%16s' % m for m in METH))
for mol in MOLS:
    keys = json.load(open('%s/CCSD(T)_%s.json' % (REF, mol)))['bonds']
    seen = set()
    for k, rref in keys.items():
        if round(rref, 4) in seen:
            continue
        seen.add(round(rref, 4))
        vals = []
        for m in METH:
            tz = json.load(open('geom_tz/%s_%s.json' % (m, mol)))
            dz = json.load(open('geom/%s_%s.json' % (m, mol)))
            assert tz['converged'] and tz['max_grad'] < 1e-4, (m, mol)
            rt, rd = bond(tz['coords_ang'], k), bond(dz['coords_ang'], k)
            vals.append('%7.4f (%+5.1f)' % (rt, 1e3 * (rt - rd)))
            if (mol, k) in EXP:
                err[m].append(1e3 * (rt - EXP[mol, k]))
        e = EXP.get((mol, k))
        print('%-5s %-7s %8s ' % (mol, k, '%.4f' % e if e else '-') + ' '.join('%16s' % v for v in vals))
print('\nerrors vs exp r_e (mA), %d bonds' % len(err['OBMP2']))
for m in METH:
    x = np.array(err[m])
    print('%-7s MSE %+6.2f MAE %5.2f MaxAE %5.2f   ' % (m, x.mean(), abs(x).mean(), abs(x).max())
          + ' '.join('%+.1f' % v for v in x))
t = [json.load(open('geom_tz/%s_%s.json' % (m, mol))) for m in METH for mol in MOLS]
print('max RSS %.0f MB, max time %.0f s' % (max(d['maxrss_mb'] for d in t), max(d['time_s'] for d in t)))
