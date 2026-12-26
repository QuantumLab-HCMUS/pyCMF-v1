'''Why was H6/6-31G CAS(6,6) good (h6.json, MAX 6.9 mEh) and H6/cc-pVDZ poor (MAX 18)?
Separate basis from active-orbital protocol, both bases, same eOBDF3 (oodf.build3, s = 1, no W3):
  sym  run_h6.py protocol: RHF canonical orbitals, lowest 3 Ag + 3 B1u, CASCI NOs within irreps
  iao  t3/t4 protocol: IAO valence span (units 'canon'), CASCI NOs
FCI: 6-31G computed here; cc-pVDZ from the t3/t4 jsons.
    python t10_proto.py out.json basis R1,R2,...'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import fci, lib, mcscf, symm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hchain import chain, spaces, units  # noqa: E402
from obdf2 import Downfold  # noqa: E402
from obdf3 import ActiveSpace, sym_eigh  # noqa: E402
from oodf import build3  # noqa: E402
from t3_hchain import casci  # noqa: E402
from t7_dz import fci_table  # noqa: E402

warnings.simplefilter('ignore')
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
N = 6
KW = dict(singles1=True, singles2=True)


def sym_protocol(R, basis):
    mol, hf = chain(N, R, basis, symmetry='D2h')
    cas = mcscf.CASCI(hf, N, N)
    cas.fcisolver = fci.direct_spin0_symm.FCI(mol)
    cas.fcisolver.wfnsym, cas.fcisolver.conv_tol, cas.fcisolver.max_cycle = 0, 1e-12, 500
    C = mcscf.sort_mo_by_irrep(cas, hf.mo_coeff, {'Ag': 3, 'B1u': 3})
    cas.kernel(C)
    assert numpy.all(cas.fcisolver.converged)
    osa = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C)[:N])
    occ, U = sym_eigh(cas.fcisolver.make_rdm1(cas.ci, N, N), osa)
    C = C.copy()
    C[:, :N] = C[:, :N].dot(U)
    c, h, v, _ = build3(Downfold(mol, C, 0, N, N), occ, 1., **KW)
    return cas.e_tot, ActiveSpace(N, (N // 2, N // 2), osa, 0).solve(c, h, v, None)[0], hf


def iao_protocol(R, basis):
    mol, hf = chain(N, R, basis)
    C = units(spaces(mol, hf), 2, 'canon')[0]
    e_cas, w, U = casci(mol, hf, C, N, N)
    C = C.copy()
    C[:, :N] = C[:, :N].dot(U)
    c, h, v, _ = build3(Downfold(mol, C, 0, N, N), w, 1., **KW)
    return e_cas, ActiveSpace(N, (N // 2, N // 2)).solve(c, h, v, None)[0]


if __name__ == '__main__':
    out_path, basis = sys.argv[1], sys.argv[2]
    Rs = [float(x) for x in sys.argv[3].split(',')]
    ref = fci_table() if basis == 'cc-pvdz' else {}
    out = json.load(open(out_path)) if os.path.exists(out_path) else []
    done = {(x['basis'], x['R']) for x in out}
    for R in Rs:
        if (basis, R) in done:
            continue
        t0 = time.time()
        res = {'basis': basis, 'R': R}
        res['CASCI_sym'], res['eOBDF3_sym'], hf = sym_protocol(R, basis)
        res['CASCI_iao'], res['eOBDF3_iao'] = iao_protocol(R, basis)
        if basis == 'cc-pvdz':
            res['FCI'] = ref[round(R, 4)]
        else:
            cis = fci.FCI(hf)
            cis.conv_tol, cis.max_cycle = 1e-11, 500
            res['FCI'] = cis.kernel()[0]
            assert cis.converged
        f = res['FCI']
        print('%s R=%.2f ' % (basis, R) + ' '.join(
            '%s %.2f' % (k, (res[k] - f) * 1e3) for k in res if k[:2] in ('CA', 'eO'))
            + '  %.0fs' % (time.time() - t0), flush=True)
        out.append(res)
        json.dump(out, open(out_path, 'w'), indent=1)
