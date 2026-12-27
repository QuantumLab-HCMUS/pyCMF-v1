'''Decomposition of the eDF3 third-order correction: with/without A2.
    python run_dec.py R1,R2 out.json s'''
import json
import sys
import warnings

import numpy
from pyscf import lib

import run3
from obdf2 import Downfold
from obdf3 import ActiveSpace, bare3, build_exact
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)
s = float(sys.argv[3])
out, cache = [], {}
for r in [float(x) for x in sys.argv[1].split(',')]:
    sd = run3.SYS['N2fc']
    mol, hf, mc, res = run3.setup('N2fc', r, cache)
    ref = res['ref']
    C, n0, osa = run3.orbitals(hf, mc, 'rhf', sd)
    asp = ActiveSpace(sd['ncas'], (3, 3), osa, 0)
    df = Downfold(mol, C, sd['ncore'], sd['ncas'], sd['nel'])
    core_e = [numpy.dot(C[:, k], hf.get_fock().dot(C[:, k])) for k in range(sd['ncore'])]
    df.frozen_idx = numpy.argsort(core_e)[:sd['nfrozen']]
    na = df.occupations(n0)[df.act]
    e = {}
    e['eDF2'] = asp.solve(*build_exact(df, n0, s=s, keep3=False))[0]
    e['eDF2+w3'] = asp.solve(*build_exact(df, n0, s=s, keep3=True))[0]
    for key, kw in (('noA2-wact0', dict(noA2=True, wact=0.)), ('eDF3-wact0', dict(wact=0.))):
        c, h, v, w3 = build3(df, n0, s, singles1=True, singles2=True, keep3=True, **kw)
        dc, dh, dv = bare3(w3, na)
        e[key] = asp.solve(c - dc, h - dh, v - dv, None)[0]
        e[key + '+w3'] = asp.solve(c, h, v, w3)[0]
    print('R=%.4f ' % r + ' '.join('%s %7.2f' % (k, (x - ref) * 1e3) for k, x in e.items()), flush=True)
    out.append({'R': r, **e, 'ref': ref})
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
