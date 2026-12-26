'''Self-consistent gamma (Lan 26/12): OBMP2 -> gamma -> eOBDF3 H_eff -> FCI -> gamma -> eOBDF3 -> ...
H6 chain (model), cc-pVDZ, FCI reference (t7_dz.fci_table).  Driver: sadf.kernel (DIIS on gamma,
CI warm start).  Orbitals: OBMP2 NOs, active = first k NOs, 6 electrons, no core.
  ob   start from the OBMP2 occupations scaled to 6 electrons (it 0 = no bare solve at all)
  cas  start from the bare CASCI gamma on the same NOs (it 0 = usual one-shot protocol on these
       orbitals); the two starts must reach the same fixed point.
    python t13_sc.py out.json R1,R2,... k1,k2,...'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import lib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sadf  # noqa: E402
from hchain import chain  # noqa: E402
from t7_dz import fci_table  # noqa: E402

warnings.simplefilter('ignore')
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
N = 6


def quiet(*args):
    pass


if __name__ == '__main__':
    out_path = sys.argv[1]
    Rs = [float(x) for x in sys.argv[2].split(',')]
    ks = [int(x) for x in sys.argv[3].split(',')]
    ref = fci_table()
    out = {x['R']: x for x in json.load(open(out_path))} if os.path.exists(out_path) else {}
    for R in Rs:
        res = out.get(R) or {'R': R, 'FCI': ref[round(R, 4)]}
        todo = [k for k in ks if 'ob%d' % k not in res]
        if not todo:
            continue
        f = res['FCI']
        mol, hf = chain(N, R, 'cc-pvdz')
        Cno, occ, mp = sadf.obmp2_nos(hf, max_cycle=400)
        res.update(OBMP2=float(mp.e_tot), OBMP2_conv=bool(mp.converged), n_obmp2=occ[:20].tolist())
        msg = []
        for k in todo:
            for start, gamma in (('ob', 'obmp2'), ('cas', 'casci')):
                t0 = time.time()
                r = sadf.kernel(hf, k, N, C=Cno, gamma=gamma, sc=True, log=quiet)
                h = r['history']
                res['%s%d' % (start, k)] = {
                    'hist': h, 'E0': h[0]['E'], 'E1': h[min(1, len(h) - 1)]['E'], 'E': r['e_tot'],
                    'conv': h[-1]['dgamma'] < 1e-6, 'iters': len(h), 't': time.time() - t0}
            o, c = res['ob%d' % k], res['cas%d' % k]
            msg.append('k=%d ob: it0 %.2f it1 %.2f SC %.2f (%d it%s) | cas: it0 %.2f SC %.2f (%d it) '
                       '| n_SC %s' % (
                           k, (o['E0'] - f) * 1e3, (o['E1'] - f) * 1e3, (o['E'] - f) * 1e3, o['iters'],
                           '' if o['conv'] else ' UNCONV', (c['E0'] - f) * 1e3, (c['E'] - f) * 1e3,
                           c['iters'], numpy.round(o['hist'][-1]['n'][:6], 3).tolist()))
            out[R] = res
            json.dump(sorted(out.values(), key=lambda x: x['R']), open(out_path, 'w'), indent=1)
        print('R=%.2f OBMP2 %.2f%s n %s | ' % (
            R, (res['OBMP2'] - f) * 1e3, '' if res['OBMP2_conv'] else ' (unconv)',
            numpy.round(occ[:6], 3).tolist()) + ' | '.join(msg), flush=True)
