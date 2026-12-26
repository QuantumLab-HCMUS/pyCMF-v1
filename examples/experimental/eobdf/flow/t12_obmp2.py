'''gamma from OBMP2 instead of a bare CASCI (Lan 26/12): eOBDF needs only the 1-RDM, so the bare
active-space solve (DMRG/SHCI for large spaces) can be replaced by OBMP2.  H6 chain (model), cc-pVDZ,
FCI reference (t7_dz.fci_table).
OBMP2 (pyCMF, RHF start): NOs of the correlated unrelaxed 1-RDM (properties.rdm), ordered by
decreasing occupation; active = first k NOs, 6 electrons, no core:
  ob<k>   gamma = OBMP2 occupations of the active NOs, scaled to 6 electrons; ONE solve (H_eff)
  cas<k>  gamma from bare CASCI on the same active NOs (control: gamma source at fixed orbitals)
eOBDF3 = sadf.build3 (s = 1, singles, exact integrals); FCI on H_eff (direct_nosym, lowest singlet),
bare CASCI by direct_spin0 (t8_corr.fci_solve).
    python t12_obmp2.py out.json R1,R2,... k1,k2,...'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import ao2mo, fci, lib, mcscf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sadf  # noqa: E402
from hchain import chain  # noqa: E402
from t7_dz import fci_table  # noqa: E402
from t8_corr import fci_solve  # noqa: E402

from pycmf.mol.obmp2 import OBMP2  # noqa: E402
from pycmf.properties.rdm import make_rdm1_mo  # noqa: E402

warnings.simplefilter('ignore')
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
N = 6


def obmp2_nos(hf):
    mp = OBMP2(hf, max_cycle=400)
    mp.verbose = 0
    mp.kernel()
    n, U = numpy.linalg.eigh(make_rdm1_mo(mp, correlated=True)[0])
    n, U = 2 * n[::-1], U[:, ::-1]
    return mp, mp.mo_coeff.dot(U), n


def eobdf(mol, C, k, w):
    t0 = time.time()
    c, h1, g2 = sadf.build3(mol, C, 0, k, w)
    return sadf.fci_singlet(c, h1, g2, k, N, nroots=3)[0], time.time() - t0


def run(R, ks, efci, res=None):
    mol, hf = chain(N, R, 'cc-pvdz')
    mp, C, n = obmp2_nos(hf)
    res = res or {'R': R, 'FCI': efci}
    res.update(OBMP2=float(mp.e_tot), OBMP2_conv=bool(mp.converged), n_obmp2=n[:20].tolist())
    for k in ks:
        w = n[:k] * N / n[:k].sum()
        e, t = eobdf(mol, C, k, w)
        res['ob%d' % k] = {'eOBDF3': float(e), 'n': w.tolist(), 'n_out': float(n[k:].sum()), 't': t}
        t0 = time.time()
        cas = mcscf.CASCI(hf, k, N)
        h1, ecore = cas.get_h1eff(C)
        eb, ci = fci_solve(h1, ao2mo.restore(1, cas.get_h2eff(C), k), k, ecore)
        wc, u = numpy.linalg.eigh(fci.direct_spin0.make_rdm1(ci, k, (N // 2, N // 2)))
        wc, u = wc[::-1], u[:, ::-1]
        Cn = C.copy()
        Cn[:, :k] = C[:, :k].dot(u)
        e2, _ = eobdf(mol, Cn, k, wc)
        res['cas%d' % k] = {'bare': float(eb), 'eOBDF3': float(e2), 'n': wc.tolist(),
                            't': time.time() - t0}
    return res


if __name__ == '__main__':
    out_path = sys.argv[1]
    Rs = [float(x) for x in sys.argv[2].split(',')]
    ks = [int(x) for x in sys.argv[3].split(',')]
    ref = fci_table()
    out = {x['R']: x for x in json.load(open(out_path))} if os.path.exists(out_path) else {}
    for R in Rs:
        todo = [k for k in ks if 'ob%d' % k not in out.get(R, {})]
        if not todo:
            continue
        res = run(R, todo, ref[round(R, 4)], out.get(R))
        f = res['FCI']
        print('R=%.2f OBMP2 %.2f%s | ' % (R, (res['OBMP2'] - f) * 1e3,
                                         '' if res['OBMP2_conv'] else ' (unconv)')
              + ' | '.join('k=%d ob %.2f (n_out %.3f) cas: bare %.2f eOBDF3 %.2f' % (
                  k, (res['ob%d' % k]['eOBDF3'] - f) * 1e3, res['ob%d' % k]['n_out'],
                  (res['cas%d' % k]['bare'] - f) * 1e3, (res['cas%d' % k]['eOBDF3'] - f) * 1e3)
                  for k in todo)
              + '  n %s' % numpy.round(res['n_obmp2'][:8], 3).tolist(), flush=True)
        out[R] = res
        json.dump(sorted(out.values(), key=lambda x: x['R']), open(out_path, 'w'), indent=1)
