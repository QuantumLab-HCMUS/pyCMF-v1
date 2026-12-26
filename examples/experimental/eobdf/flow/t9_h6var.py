'''H6/cc-pVDZ CAS(6,6): the eOBDF3 refinements already in oodf.build3, on the PES points.
  base     paper protocol (RHF orbitals, gamma from bare CASCI NOs, s = 1)
  +<W3>    first-order expectation of the active three-body term (base eigenvector)
  keep3    active three-body term kept in H_eff (diagonalised)
  ext      1/2[[V_act,A],A] rebuilt from amplitudes with >= 2 external indices; ext+<W3>
  L2       lambda2 (from the base H_eff ground state) in the GNO truncation of the 3-body parts
    python t9_h6var.py out.json R1,R2,...'''
import json
import os
import sys
import time
import warnings

from pyscf import lib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hchain import chain, spaces, units  # noqa: E402
from lam2 import cumulant2, rdm2_so  # noqa: E402
from obdf2 import Downfold  # noqa: E402
from obdf3 import ActiveSpace, bare3  # noqa: E402
from oodf import build3  # noqa: E402
from t3_hchain import casci  # noqa: E402
from t7_dz import fci_table  # noqa: E402

warnings.simplefilter('ignore')
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
N = 6
KW = dict(singles1=True, singles2=True)


def with_w3(asp, df, w, **kw):
    c, h, v, w3 = build3(df, w, 1., keep3=True, **KW, **kw)
    dc, dh, dv = bare3(w3, df.occupations(w)[df.act])
    e_d, vec, _ = asp.solve(c - dc, h - dh, v - dv, None)
    e1 = vec.dot(asp.operator(dc, dh, dv, w3)).dot(vec)
    return e_d, e_d + e1, asp.solve(c, h, v, w3)[0]


def run(R, efci):
    mol, hf = chain(N, R, 'cc-pvdz')
    sp = spaces(mol, hf)
    C, frags, occ0, kinds = units(sp, 2, 'canon')
    res = {'R': R, 'FCI': efci}
    res['CASCI'], w, U = casci(mol, hf, C, N, N)
    Cu = C.copy()
    Cu[:, :N] = C[:, :N].dot(U)
    df = Downfold(mol, Cu, 0, N, N)
    asp = ActiveSpace(N, (N // 2, N // 2))
    c, h, v, _ = build3(df, w, 1., **KW)
    e, vec, _ = asp.solve(c, h, v, None)
    res['base'] = e
    G, g1 = rdm2_so(asp, vec)
    lam = cumulant2(G, g1)
    e_d, res['+<W3>'], res['keep3'] = with_w3(asp, df, w)
    assert abs(e_d - e) < 1e-8, (e_d, e)
    res['ext'], res['ext+<W3>'], res['ext_keep3'] = with_w3(asp, df, w, wact='ext')
    res['L2'] = asp.solve(*build3(df, w, 1., lam=lam, gno_final=True, **KW)[:3], None)[0]
    return res


if __name__ == '__main__':
    out_path = sys.argv[1]
    Rs = [float(x) for x in sys.argv[2].split(',')]
    ref = fci_table()
    out = json.load(open(out_path)) if os.path.exists(out_path) else []
    done = {x['R'] for x in out}
    for R in Rs:
        if R in done:
            continue
        t0 = time.time()
        res = run(R, ref[round(R, 4)])
        f = res['FCI']
        keys = [k for k in res if k not in ('R', 'FCI')]
        print('R=%.2f ' % R + ' '.join('%s %.2f' % (k, (res[k] - f) * 1e3) for k in keys)
              + '  %.0fs' % (time.time() - t0), flush=True)
        out.append(res)
        out.sort(key=lambda x: x['R'])
        json.dump(out, open(out_path, 'w'), indent=1)
