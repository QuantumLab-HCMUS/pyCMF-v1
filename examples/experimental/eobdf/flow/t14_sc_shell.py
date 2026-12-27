'''SC gamma from OBMP2 on the AO-shell active spaces of t8 (Lan 26/12 loop, orbital choice fixed):
active = IAO valence + AO-projected 2s (s, 6,12) or 2s+2pz (sz, 6,18) of every H (t8_corr.orbitals).
gamma0 = OBMP2 correlated 1-RDM projected on the active orbitals, scaled to 6 electrons; then
sadf.kernel(sc=True) (DIIS, FCI).  H6/cc-pVDZ, FCI reference; t8 (CASCI gamma, one shot) for comparison.
    python t14_sc_shell.py out.json R1,R2,... variants'''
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
import t8_corr  # noqa: E402
from hchain import chain, spaces  # noqa: E402
from t7_dz import fci_table  # noqa: E402

warnings.simplefilter('ignore')
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
N = 6

if __name__ == '__main__':
    out_path = sys.argv[1]
    Rs = [float(x) for x in sys.argv[2].split(',')]
    variants = sys.argv[3].split(',')
    ref = fci_table()
    t8 = {x['R']: x for x in json.load(open('t8_corr.json'))}
    out = {x['R']: x for x in json.load(open(out_path))} if os.path.exists(out_path) else {}
    for R in Rs:
        res = out.get(R) or {'R': R, 'FCI': ref[round(R, 4)]}
        todo = [v for v in variants if v not in res]
        if not todo:
            continue
        f = res['FCI']
        mol, hf = chain(N, R, 'cc-pvdz')
        sp = spaces(mol, hf)
        S = hf.get_ovlp()
        Cno, occ, mp = sadf.obmp2_nos(hf, max_cycle=400)
        P = (Cno * occ).dot(Cno.T)                    # OBMP2 density (AO)
        msg = []
        for var in todo:
            t0 = time.time()
            C, k = t8_corr.orbitals(mol, sp, var)
            Ca = C[:, :k]
            G = Ca.T.dot(S).dot(P).dot(S).dot(Ca)
            G *= N / numpy.trace(G)
            r = sadf.kernel(hf, k, N, ncore=0, C=C, gamma=G, sc=True, log=lambda *a: None)
            h = r['history']
            res[var] = {'ncas': k, 'hist': h, 'E0': h[0]['E'], 'E1': h[min(1, len(h) - 1)]['E'],
                        'E': r['e_tot'], 'iters': len(h), 't': time.time() - t0}
            msg.append('%s(6,%d) ob0 %.2f ob1 %.2f SC %.2f (%d it) | t8 %.2f' % (
                var, k, (h[0]['E'] - f) * 1e3, (res[var]['E1'] - f) * 1e3, (r['e_tot'] - f) * 1e3,
                len(h), (t8[R][var]['eOBDF3'] - f) * 1e3))
            out[R] = res
            json.dump(sorted(out.values(), key=lambda x: x['R']), open(out_path, 'w'), indent=1)
        print('R=%.2f ' % R + ' | '.join(msg), flush=True)
