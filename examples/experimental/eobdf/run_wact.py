'''eDF3 with the all-active-V part of 1/2[[V,A],A] scaled by wact; RHF/CASCI NOs, one-shot.
    python run_wact.py SYSTEM R1,R2,... out.json s wact'''
import json
import sys
import time
import warnings

import numpy
from pyscf import lib

import run3
from obdf2 import Downfold
from obdf3 import ActiveSpace, bare3
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)
name, s = sys.argv[1], float(sys.argv[4])
wact = sys.argv[5] if sys.argv[5] == 'ext' else float(sys.argv[5])
out, cache = [], {}
for r in [float(x) for x in sys.argv[2].split(',')]:
    t0 = time.time()
    sd = run3.SYS[name]
    mol, hf, mc, res = run3.setup(name, r, cache)
    ref = res['ref']
    C, n0, osa = run3.orbitals(hf, mc, 'rhf', sd)
    asp = ActiveSpace(sd['ncas'], (sd['nel'] // 2,) * 2, osa, 0)
    df = Downfold(mol, C, sd['ncore'], sd['ncas'], sd['nel'])
    if sd.get('nfrozen'):
        core_e = [numpy.dot(C[:, k], hf.get_fock().dot(C[:, k])) for k in range(sd['ncore'])]
        df.frozen_idx = numpy.argsort(core_e)[:sd['nfrozen']]
    na = df.occupations(n0)[df.act]
    c, h, v, w3 = build3(df, n0, s, singles1=True, singles2=True, keep3=True, wact=wact)
    dc, dh, dv = bare3(w3, na)
    res['e'] = asp.solve(c - dc, h - dh, v - dv, None)[0]
    res['e+w3'] = asp.solve(c, h, v, w3 if sd['nel'] >= 3 else None)[0]   # pure 3-body vanishes for < 3 e
    print('R=%.4f s=%.1f wact=%s eDF3 %7.2f  eDF3+w3 %7.2f  NEVPT2 %7.2f  %.0fs' % (
        r, s, wact, (res['e'] - ref) * 1e3, (res['e+w3'] - ref) * 1e3,
        (res['NEVPT2'] - ref) * 1e3, time.time() - t0), flush=True)
    out.append(res)
    json.dump(out, open(sys.argv[3], 'w'), indent=1)
