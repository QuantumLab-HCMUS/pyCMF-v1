'''"OBMP2 + one gamma update" on a strict case: H6 chain (model) / cc-pVTZ (84 MO), SHCI reference
(t11_shci.py).  Active = IAO valence + AO-projected 2s (s, 6,12) or 2s+2pz (sz, 6,18) of every H
(t8_corr.orbitals), leaving 72 / 66 external orbitals.  gamma0 = OBMP2 correlated 1-RDM projected on
the active orbitals (scaled to 6 e); it0 = H_eff(gamma0) solve, it1 = H_eff(gamma of it0) solve
(sadf.kernel sc=True maxit=2; FCI, exact integrals, (vv|vv) sliced).
    python t15_tz.py out.json R1,R2,... variants'''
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

warnings.simplefilter('ignore')
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
N = 6

if __name__ == '__main__':
    out_path = sys.argv[1]
    Rs = [float(x) for x in sys.argv[2].split(',')]
    variants = sys.argv[3].split(',')
    out = {x['R']: x for x in json.load(open(out_path))} if os.path.exists(out_path) else {}
    for R in Rs:
        res = out.get(R) or {'R': R}
        todo = [v for v in variants if v not in res]
        if not todo:
            continue
        t0 = time.time()
        mol, hf = chain(N, R, 'cc-pvtz')
        sp = spaces(mol, hf)
        S = hf.get_ovlp()
        Cno, occ, mp = sadf.obmp2_nos(hf, max_cycle=400)
        res.update(RHF=hf.e_tot, OBMP2=float(mp.e_tot), OBMP2_conv=bool(mp.converged),
                   t_obmp2=time.time() - t0)
        P = (Cno * occ).dot(Cno.T)
        for var in todo:
            t0 = time.time()
            C, k = t8_corr.orbitals(mol, sp, var)
            G = C[:, :k].T.dot(S).dot(P).dot(S).dot(C[:, :k])
            G *= N / numpy.trace(G)
            r = sadf.kernel(hf, k, N, ncore=0, C=C, gamma=G, sc=True, maxit=2, log=lambda *a: None)
            h = r['history']
            res[var] = {'ncas': k, 'E0': h[0]['E'], 'E1': h[-1]['E'],
                        'dgamma': [x['dgamma'] for x in h],
                        'n1': h[-1]['n'], 't': time.time() - t0}
            print('R=%.2f %s(6,%d): it0 %.8f it1 %.8f  max|dgamma| %s  %.0fs' % (
                R, var, k, h[0]['E'], h[-1]['E'], ['%.1e' % x['dgamma'] for x in h], res[var]['t']),
                flush=True)
            out[R] = res
            json.dump(sorted(out.values(), key=lambda x: x['R']), open(out_path, 'w'), indent=1)
