'''Bond-length errors against CCSD(T)/cc-pVDZ (prototype benchmark), mA.'''
import itertools
import json
import numpy as np
import os
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)  # data paths below are relative to this directory
REF = 'ref_prototype/results'
MOLS = 'HF H2O NH3 CH4 N2 CO HCN C2H2 H2CO F2 C2H4 CO2'.split()
B2A = 0.52917721092
def bonds_of(sym, xyz, keys):
    xyz = np.asarray(xyz); out = {}
    for k in keys:
        a, b = k.split('-')
        i, j = int(''.join(c for c in a if c.isdigit())), int(''.join(c for c in b if c.isdigit()))
        out[k] = np.linalg.norm(xyz[i] - xyz[j])
    return out
rows = {}
for m in MOLS:
    ref = json.load(open('%s/CCSD(T)_%s.json' % (REF, m)))['bonds']
    rows[m] = {'CCSD(T)': ref}
    for meth in ('MP2', 'OO-MP2', 'OBMP2'):
        rows[m]['proto ' + meth] = json.load(open('%s/%s_%s.json' % (REF, meth, m)))['bonds']
    for meth in ('OBMP2', 'O2BMP2', 'OBDH', 'OBDH54', 'O2BDH'):
        d = json.load(open('geom/%s_%s.json' % (meth, m)))
        assert d['converged'] and d['max_grad'] < 1e-4, (meth, m, d['max_grad'])
        rows[m][meth] = bonds_of(d['symbols'], d['coords_ang'], ref)
cols = ['proto MP2', 'proto OO-MP2', 'proto OBMP2', 'OBMP2', 'O2BMP2', 'OBDH', 'OBDH54', 'O2BDH']
err = {c: [] for c in cols}
print('%-5s %-7s %7s ' % ('mol', 'bond', 'CCSD(T)') + ' '.join('%12s' % c for c in cols))
for m in MOLS:
    seen = set()
    for k, r in rows[m]['CCSD(T)'].items():
        key = round(r, 4)
        e = [(rows[m][c][k] - r) * 1000 for c in cols]
        for c, x in zip(cols, e):
            err[c].append(x)
        if key in seen:
            continue
        seen.add(key)
        print('%-5s %-7s %7.4f ' % (m, k, r) + ' '.join('%12.1f' % x for x in e))
print('\n%-12s %5s %7s %7s %7s' % ('method', 'N', 'MSE', 'MAE', 'MaxAE'))
for c in cols:
    x = np.array(err[c])
    print('%-12s %5d %7.2f %7.2f %7.2f' % (c, len(x), x.mean(), abs(x).mean(), abs(x).max()))
