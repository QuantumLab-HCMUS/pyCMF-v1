'''gamma-only eOBDF3 with large active spaces solved by DMRG (block2): NF X 3Sigma- and a 1Delta (A1
component) at r = 1.3170 A, cc-pVDZ, N and F 1s frozen; CAS(12,8) full valence, CAS(12,16) and CAS(12,20)
(valence plus the lowest virtuals per irrep, the C2v images of the F2 sets of large_cas2.py).
Orbitals, frozen core and target symmetry are those of st_gap.py (ROHF of the 3Sigma- configuration for
both states), so the energies compare with the frozen-core SHCI references of st_shci_fc.py.
Only the 1-RDM of the bare CASCI state enters H_eff (no 2-, 3- or 4-RDM).
    python large_cas_nf.py NCAS LABEL[,LABEL] out.json [M]      (NCAS = 8, 16 or 20; LABEL 3Sigma-, 1Delta)'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import ao2mo, lib, mcscf, symm

import st_gap
from dmrg_eff import solve, spinfree
from obdf2 import Downfold
from obdf3 import sym_eigh
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)
NAME = 'NF'
CAS_IRREP = {8: {'A1': 4, 'B1': 2, 'B2': 2},
             16: {'A1': 7, 'B1': 4, 'B2': 4, 'A2': 1},
             20: {'A1': 9, 'B1': 5, 'B2': 5, 'A2': 1}}


def run(ncas, label, M):
    m = st_gap.MOL[NAME]
    nfz, nel = m['nfz'], m['nact'][0]
    mol, mf, orbsym = st_gap.scf_state(NAME, label)
    spin, wfnsym = st_gap.target(NAME, label, mol, mf, orbsym)
    cas = mcscf.CASCI(mf, ncas, st_gap.nelec(nel, spin))
    C = mcscf.sort_mo_by_irrep(cas, mf.mo_coeff, CAS_IRREP[ncas], m['core_irrep'])
    osa = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))[nfz:nfz + ncas]
    t0 = time.time()
    h1, ecore = cas.get_h1eff(C)
    g2 = ao2mo.restore(1, ao2mo.full(mol, C[:, nfz:nfz + ncas]), ncas)
    tag = '%s%s_%d' % (NAME, label, ncas)
    e_cas, dm = solve(h1, g2, ecore, ncas, nel, osa, M=M, tag='c' + tag, spin=spin, wfnsym=wfnsym,
                      lowmem=True)
    occ, U = sym_eigh(dm, osa)
    C = C.copy()
    C[:, nfz:nfz + ncas] = C[:, nfz:nfz + ncas].dot(U)
    df = Downfold(mol, C, nfz, ncas, nel)
    df.frozen_idx = numpy.arange(nfz)
    c, h, v = build3(df, occ, 1., singles1=True, singles2=True)[:3]
    c0, h1e, g2e, err = spinfree(c, h, v, ncas)
    assert err < 1e-8, err
    e3 = solve(h1e, g2e, c0, ncas, nel, osa, M=M, tag='e' + tag, spin=spin, wfnsym=wfnsym, lowmem=True)[0]
    res = {'mol': NAME, 'state': label, 'spin': spin, 'wfnsym': wfnsym, 'NCAS': ncas, 'M': M,
           'E_scf': mf.e_tot, 'CASCI': e_cas, 'eOBDF3': e3, 'n': occ.tolist(), 't': time.time() - t0}
    print('NF %s CAS(12,%d) M=%d  CASCI %.8f  eOBDF3 %.8f  n=%s  %.0f s'
          % (label, ncas, M, e_cas, e3, numpy.round(occ[:10], 3).tolist(), res['t']), flush=True)
    return res


if __name__ == '__main__':
    ncas, labels, out = int(sys.argv[1]), sys.argv[2].split(','), sys.argv[3]
    M = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
    res = json.load(open(out)) if os.path.exists(out) else []
    done = {(x['NCAS'], x['state']) for x in res}
    for label in labels:
        if (ncas, label) in done:
            continue
        res.append(run(ncas, label, M))
        json.dump(res, open(out, 'w'), indent=1)
