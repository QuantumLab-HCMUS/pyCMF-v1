'''eDF3 with and without the active three-body part, on RHF/CASCI natural
orbitals (first-order singles on) and on OB-optimised orbitals (singles off).
    python run_k3.py SYSTEM R1,R2,... out.json [s]'''
import json
import sys
import time
import warnings

import numpy
from pyscf import lib, symm

import run3
from obdf2 import Downfold
from obdf3 import ActiveSpace, bare3
from oodf import build3, optimise

warnings.simplefilter('ignore')
lib.num_threads(2)


def both(asp, c, h, v, w3, na):
    dc, dh, dv = bare3(w3, na)
    return asp.solve(c - dc, h - dh, v - dv, None)[0], asp.solve(c, h, v, w3)[0]


def run(name, r, cache, s=.5, kind='rhf'):
    sd = run3.SYS[name]
    mol, hf, mc, res = run3.setup(name, r, cache)
    ref = res['ref']
    C, n0, osa = run3.orbitals(hf, mc, kind, sd)
    orbsym = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C)
    asp = ActiveSpace(sd['ncas'], (sd['nel'] // 2,) * 2, osa, 0)
    df = Downfold(mol, C, sd['ncore'], sd['ncas'], sd['nel'])
    if sd.get('nfrozen'):
        core_e = [numpy.dot(C[:, k], hf.get_fock().dot(C[:, k])) for k in range(sd['ncore'])]
        df.frozen_idx = numpy.argsort(core_e)[:sd['nfrozen']]
    t0 = time.time()
    c, h, v, w3 = build3(df, n0, s, singles1=True, singles2=True, keep3=True)
    na = df.occupations(n0)[df.act]
    res['eDF3'], res['eDF3+w3'] = both(asp, c, h, v, w3, na)
    _, nact, _, _ = optimise(df, asp, n0, orbsym, s=s)
    c, h, v, w3 = build3(df, nact, s, keep3=True)
    na = df.occupations(nact)[df.act]
    res['OB-eDF3'], res['OB-eDF3+w3'] = both(asp, c, h, v, w3, na)
    keys = ('eDF3', 'eDF3+w3', 'OB-eDF3', 'OB-eDF3+w3', 'NEVPT2')
    print('R=%.4f s=%.1f %s ' % (r, s, kind) + ' '.join('%s %7.2f' % (k, (res[k] - ref) * 1e3) for k in keys)
          + ' %.0fs' % (time.time() - t0), flush=True)
    return res


if __name__ == '__main__':
    name = sys.argv[1]
    rs = [float(x) for x in sys.argv[2].split(',')]
    s = float(sys.argv[4]) if len(sys.argv) > 4 else .5
    kind = sys.argv[5] if len(sys.argv) > 5 else 'rhf'
    cache, out = {}, []
    for r in rs:
        out.append(run(name, r, cache, s, kind))
        json.dump(out, open(sys.argv[3], 'w'), indent=1)
