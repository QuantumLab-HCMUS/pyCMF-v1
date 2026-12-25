'''<W3> as used in the PES tables (run_k3: W3 included in the diagonalization) vs first order
(E(eOBDF3) + <Psi_3|W3|Psi_3>, as in st_gap and as described in the paper), same orbitals and settings.
    python w3_order.py SYSTEM R1,R2,... out.json [s]'''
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


def run(name, r, cache, s=1.):
    sd = run3.SYS[name]
    mol, hf, mc, res = run3.setup(name, r, cache)
    ref = res['ref']
    C, n0, osa = run3.orbitals(hf, mc, 'rhf', sd)
    asp = ActiveSpace(sd['ncas'], (sd['nel'] // 2,) * 2, osa, 0)
    df = Downfold(mol, C, sd['ncore'], sd['ncas'], sd['nel'])
    if sd.get('nfrozen'):
        core_e = [numpy.dot(C[:, k], hf.get_fock().dot(C[:, k])) for k in range(sd['ncore'])]
        df.frozen_idx = numpy.argsort(core_e)[:sd['nfrozen']]
    t0 = time.time()
    c, h, v, w3 = build3(df, n0, s, singles1=True, singles2=True, keep3=True)
    dc, dh, dv = bare3(w3, df.occupations(n0)[df.act])
    e3, vec, _ = asp.solve(c - dc, h - dh, v - dv, None)
    out = {'R': r, 'ref': ref, 'eDF3': e3, 'full': asp.solve(c, h, v, w3)[0],
           'first': e3 + vec.dot(asp.operator(dc, dh, dv, w3)).dot(vec)}
    err = ' '.join('%s %7.3f' % (k, (out[k] - ref) * 1e3) for k in ('eDF3', 'full', 'first'))
    d = (out['first'] - out['full']) * 1e3
    print('R=%.4f %s first-full %+.3f mEh %.0fs' % (r, err, d, time.time() - t0), flush=True)
    return out


if __name__ == '__main__':
    name, rs = sys.argv[1], [float(x) for x in sys.argv[2].split(',')]
    s = float(sys.argv[4]) if len(sys.argv) > 4 else 1.
    cache, out = {}, []
    for r in rs:
        out.append(run(name, r, cache, s))
        json.dump(out, open(sys.argv[3], 'w'), indent=1)
