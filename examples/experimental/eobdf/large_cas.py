'''eOBDF with a large active space solved by DMRG: N2/cc-pVDZ, N 1s frozen, CAS(10,20)
(8 valence + 12 lowest virtual orbitals, fixed irrep counts), vs frozen-core FCI.
    python large_cas.py R1,R2,... out.json [M]'''
import json
import sys
import time
import warnings

import numpy
from pyscf import ao2mo, gto, lib, mcscf, scf, symm

import run3
from dmrg_eff import solve, spinfree
from obdf2 import Downfold
from cas_select import lambda_pairs
from obdf3 import build_exact, sym_eigh
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)
CAS_IRREP = {'Ag': 5, 'B1u': 4, 'B2u': 3, 'B3u': 3, 'B2g': 2, 'B3g': 2, 'B1g': 1}
NCAS, NEL = 20, 10


def run(r, M):
    mol = gto.M(atom='N 0 0 0; N 0 0 %.4f' % r, basis='cc-pvdz', symmetry='D2h', verbose=0)
    hf = scf.RHF(mol)
    hf.irrep_nelec = {'Ag': 6, 'B1u': 4, 'B2u': 2, 'B3u': 2}
    hf.run(conv_tol=1e-11)
    cas = mcscf.CASCI(hf, NCAS, NEL)
    C, swaps = lambda_pairs(cas, hf.mo_coeff, CAS_IRREP, {'Ag': 1, 'B1u': 1})   # complete delta pairs (19/12)
    orbsym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    osa = orbsym[2:2 + NCAS]
    # bare CASCI(10,20) by DMRG -> gamma
    h1, ecore = cas.get_h1eff(C)
    g2 = ao2mo.restore(1, ao2mo.full(mol, C[:, 2:2 + NCAS]), NCAS)
    t0 = time.time()
    e_cas, dm = solve(h1, g2, ecore, NCAS, NEL, osa, M=M, tag='cas%.3f' % r)
    occ, U = sym_eigh(dm, osa)
    C = C.copy()
    C[:, 2:2 + NCAS] = C[:, 2:2 + NCAS].dot(U)
    df = Downfold(mol, C, 2, NCAS, NEL)
    df.frozen_idx = numpy.array([0, 1])
    res = {'R': r, 'ref': run3.FCI_N2FC.get(r), 'CASCI(10,20)': e_cas, 'n': occ.tolist(),
           'cas_rule': 'lambda_pairs', 'swaps': swaps}
    for key, build in (('eOBDF2', lambda: build_exact(df, occ, s=1., keep3=False)[:3]),
                       ('eOBDF3', lambda: build3(df, occ, 1., singles1=True, singles2=True)[:3])):
        c, h, v = build()
        c0, h1e, g2e, err = spinfree(c, h, v, NCAS)
        assert err < 1e-8, err
        res[key] = solve(h1e, g2e, c0, NCAS, NEL, osa, M=M, tag='%s%.3f' % (key, r))[0]
    ref = res['ref']
    print('R=%.4f ' % r + ' '.join('%s %.2f' % (k, (res[k] - ref) * 1e3)
                                    for k in ('CASCI(10,20)', 'eOBDF2', 'eOBDF3'))
          + '  n=%s  %.0fs' % (numpy.round(occ[:10], 3), time.time() - t0), flush=True)
    return res


if __name__ == '__main__':
    rs = [float(x) for x in sys.argv[1].split(',')]
    M = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    out = []
    for r in rs:
        out.append(run(r, M))
        json.dump(out, open(sys.argv[2], 'w'), indent=1)
