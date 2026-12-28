'''cc-pVTZ (frozen core) bond lengths of OBMP2, O2BMP2 and OBDH against CCSD(T)/cc-pVTZ
(frozen core, geom_cct2) for the 12 molecules, and CCSD(T) against the verified r_e.'''
import json

import numpy as np

import os
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)  # data paths below are relative to this directory
REF = 'ref_prototype/results'
MOLS = 'HF H2O NH3 CH4 N2 CO HCN C2H2 H2CO F2 C2H4 CO2'.split()
EXP = {('HF', 'H0-F1'): 0.916808, ('N2', 'N0-N1'): 1.097685, ('CO', 'C0-O1'): 1.128323,
       ('F2', 'F0-F1'): 1.41193, ('H2O', 'O0-H1'): 0.958, ('CH4', 'C0-H1'): 1.087}
METH = ('OBMP2', 'O2BMP2', 'OBDH', 'OBDH54', 'O2BDH')


def bond(xyz, k):
    a, b = k.split('-')
    i, j = (int(''.join(c for c in s if c.isdigit())) for s in (a, b))
    return float(np.linalg.norm(np.asarray(xyz[i]) - np.asarray(xyz[j])))

err = {m: [] for m in METH + ('CCSD(T)-exp',)}
print('%-5s %-6s %8s %8s ' % ('mol', 'bond', 'exp', 'CCSD(T)') + ' '.join('%7s' % m for m in METH)
      + '   (errors in mA)')
for mol in MOLS:
    cc = json.load(open('geom_cct2/%s.json' % mol))
    assert cc['max_grad'] < 1e-4, mol
    keys = json.load(open('%s/CCSD(T)_%s.json' % (REF, mol)))['bonds']
    seen = set()
    for k, rref in keys.items():
        if round(rref, 4) in seen:
            continue
        seen.add(round(rref, 4))
        rc = bond(cc['coords_ang'], k)
        d = [1e3 * (bond(json.load(open('geom_tz/%s_%s.json' % (m, mol)))['coords_ang'], k) - rc)
             for m in METH]
        for m, x in zip(METH, d):
            err[m].append(x)
        e = EXP.get((mol, k))
        if e:
            err['CCSD(T)-exp'].append(1e3 * (rc - e))
        print('%-5s %-6s %8s %8.4f ' % (mol, k, '%.4f' % e if e else '-', rc)
              + ' '.join('%+7.1f' % x for x in d))
print()
for m, x in err.items():
    x = np.array(x)
    print('%-12s n=%2d MSE %+6.2f MAE %5.2f MaxAE %5.2f' % (m, len(x), x.mean(), abs(x).mean(),
                                                          abs(x).max()))
t = [json.load(open('geom_cct2/%s.json' % mol)) for mol in MOLS]
print('CCSD(T) max RSS %.0f MB, max time %.0f s' % (max(d['maxrss_mb'] for d in t),
                                                    max(d['time_s'] for d in t)))
