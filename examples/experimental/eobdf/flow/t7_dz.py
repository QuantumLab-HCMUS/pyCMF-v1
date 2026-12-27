'''Why is eOBDF3 CAS(6,6) poor for H6/cc-pVDZ?  Diagnostics on the PES points (FCI from t3/t4 jsons):
  orbitals  RHF (paper protocol) vs CASSCF(6,6);  regularisation s = 1 (paper), 4, 16;
  reference SC-NEVPT2 on the same CASCI / CASSCF.
    python t7_dz.py out.json R1,R2,...'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import fci, lib, mcscf, mrpt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hchain import chain, spaces, units  # noqa: E402
from mflow import Fragments  # noqa: E402
from obdf2 import Downfold  # noqa: E402
from t3_hchain import casci  # noqa: E402

warnings.simplefilter('ignore')
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
N = 6
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
SS = (1., 4., 16.)


def fci_table():
    t = {}
    for p in ('t4_pes_dz.json', 't4_pes_dz_b.json', 't3_h6_dz_u2.json'):
        for x in json.load(open(HERE + p)):
            t.setdefault(round(x['R'], 4), x['FCI'])
    return t


def eobdf(mol, C, w, s):
    return Fragments(Downfold(mol, C, 0, N, N), [range(N)], [N]).solve('eobdf', [w], s=s)[0]


def nevpt2(mc):
    return mc.e_tot + mrpt.NEVPT(mc).kernel()


def run(R, efci):
    mol, hf = chain(N, R, 'cc-pvdz')
    sp = spaces(mol, hf)
    C, frags, occ0, kinds = units(sp, 2, 'canon')
    res = {'R': R, 'FCI': efci, 'RHF': hf.e_tot}
    # RHF orbitals, gamma from bare CASCI, active NOs (paper protocol)
    res['CASCI'], w, U = casci(mol, hf, C, N, N)
    Cu = C.copy()
    Cu[:, :N] = C[:, :N].dot(U)
    for s in SS:
        res['eOBDF3_rhf_s%g' % s] = eobdf(mol, Cu, w, s)
    mc = mcscf.CASCI(hf, N, N)
    mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.fcisolver.conv_tol, mc.fcisolver.max_cycle = 1e-12, 500
    mc.kernel(Cu)
    res['NEVPT2_rhf'] = nevpt2(mc)
    # CASSCF(6,6) orbitals started from the same active span
    mc = mcscf.CASSCF(hf, N, N)
    mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.fcisolver.conv_tol, mc.fcisolver.max_cycle = 1e-12, 500
    mc.conv_tol, mc.max_cycle_macro, mc.natorb = 1e-10, 200, True
    mc.kernel(Cu)
    assert mc.converged, 'CASSCF not converged'
    res['CASSCF'] = mc.e_tot
    dm = mc.fcisolver.make_rdm1(mc.ci, N, N)
    w2 = numpy.diag(dm).copy()
    assert abs(dm - numpy.diag(w2)).max() < 1e-6, 'CASSCF active orbitals not natural'
    res['n_casscf'] = w2.tolist()
    for s in SS[:2]:
        res['eOBDF3_cas_s%g' % s] = eobdf(mol, mc.mo_coeff, w2, s)
    res['NEVPT2_cas'] = nevpt2(mc)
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
        keys = [k for k in res if k not in ('R', 'FCI', 'RHF', 'n_casscf')]
        print('R=%.2f ' % R + ' '.join('%s %.2f' % (k, (res[k] - f) * 1e3) for k in keys)
              + '  %.0fs' % (time.time() - t0), flush=True)
        out.append(res)
        out.sort(key=lambda x: x['R'])
        json.dump(out, open(out_path, 'w'), indent=1)
