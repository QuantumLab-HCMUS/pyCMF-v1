'''gamma-only eOBDF3 with large active spaces solved by DMRG (block2), on RHF orbitals: F2/cc-pVDZ, F 1s
frozen, CAS(14,8) full valence, CAS(14,16) and CAS(14,20) (valence plus the lowest virtuals per irrep, the
irrep counts of large_cas.py for N2), against the frozen-core DMRG references of dmrg_f2_ccpvdz.json (M=1500).
Only the 1-RDM of the bare CASCI state enters H_eff (no 2-, 3- or 4-RDM); SC-NEVPT2/CASPT2 with exact RDMs
would need the 4-RDM of the active space (20 orbitals: 2.6e10 elements).
Root following (18/12): with the valence pi orbitals active, the lowest root of H_eff can be an intruder
(CAS(14,8), R >= 2.0 A: pi-hole Ag singlets from F(2P)+F(2P), 1-RDM far from gamma, overlap 0 with the bare
CASCI state).  'eOBDF3' stays the lowest root; when its 1-RDM deviates from gamma by more than TRK, the
lowest NTRK roots are computed (dmrg_eff.solve_track) and 'eOBDF3_trk' is the root closest to gamma (the
criterion of obdf3.ActiveSpace.solve(ref_dm=...)); otherwise 'eOBDF3_trk' = 'eOBDF3'.
    python large_cas2.py NCAS R1,R2,... out.json [M]      (NCAS = 8, 16 or 20)'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import ao2mo, gto, lib, mcscf, scf, symm

from dmrg_eff import solve, solve_track, spinfree
from obdf2 import Downfold
from cas_select import lambda_pairs
from obdf3 import sym_eigh
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)
D = os.path.dirname(os.path.abspath(__file__))
OCC = {'Ag': 6, 'B1u': 4, 'B2u': 2, 'B3u': 2, 'B2g': 2, 'B3g': 2}
CORE = {'Ag': 1, 'B1u': 1}
CAS_IRREP = {8: {'Ag': 2, 'B1u': 2, 'B2u': 1, 'B3u': 1, 'B2g': 1, 'B3g': 1},
             16: {'Ag': 4, 'B1u': 3, 'B2u': 2, 'B3u': 2, 'B2g': 2, 'B3g': 2, 'B1g': 1},
             20: {'Ag': 5, 'B1u': 4, 'B2u': 3, 'B3u': 3, 'B2g': 2, 'B3g': 2, 'B1g': 1}}
NFZ, NEL = 2, 14
TRK, NTRK = .2, 4
REF = {round(x['R'], 4): x['DMRG_fc'] for x in json.load(open(os.path.join(D, 'dmrg_f2_ccpvdz.json')))}


def run(ncas, r, M):
    mol = gto.M(atom='F 0 0 0; F 0 0 %.4f' % r, basis='cc-pvdz', symmetry='D2h', verbose=0)
    hf = scf.RHF(mol)
    hf.irrep_nelec = OCC
    hf.run(conv_tol=1e-11)
    cas = mcscf.CASCI(hf, ncas, NEL)
    C, swaps = lambda_pairs(cas, hf.mo_coeff, CAS_IRREP[ncas], CORE)   # complete delta pairs (19/12)
    orbsym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    act = slice(NFZ, NFZ + ncas)
    osa = orbsym[act]
    t0 = time.time()
    h1, ecore = cas.get_h1eff(C)
    g2 = ao2mo.restore(1, ao2mo.full(mol, C[:, act]), ncas)
    e_cas, dm = solve(h1, g2, ecore, ncas, NEL, osa, M=M, tag='f2cas%d_%.3f' % (ncas, r), lowmem=True)
    occ, U = sym_eigh(dm, osa)
    C = C.copy()
    C[:, act] = C[:, act].dot(U)
    df = Downfold(mol, C, NFZ, ncas, NEL)
    df.frozen_idx = numpy.arange(NFZ)
    c, h, v = build3(df, occ, 1., singles1=True, singles2=True)[:3]
    c0, h1e, g2e, err = spinfree(c, h, v, ncas)
    assert err < 1e-8, err
    e3, dm3 = solve(h1e, g2e, c0, ncas, NEL, osa, M=M, tag='f2e3_%d_%.3f' % (ncas, r), lowmem=True)
    dev0 = float(abs(dm3 - numpy.diag(occ)).max())
    e3t, trk = e3, None
    if dev0 > TRK:
        # diagnostics of the roots: overlap with the bare CASCI state (same natural orbitals) and <L_z^2>
        hb, eb = cas.get_h1eff(C)
        gb = ao2mo.restore(1, ao2mo.full(mol, C[:, act]), ncas)
        with mol.with_common_orig((0, 0, 0)):
            lz = C[:, act].T.dot(mol.intor('int1e_cg_irxp', comp=3)[2]).dot(C[:, act])
        es, _, dev, k, dg = solve_track(h1e, g2e, c0, ncas, NEL, osa, numpy.diag(occ), nroots=NTRK, M=M,
                                        tag='f2trk_%d_%.3f' % (ncas, r), lowmem=True, bare=(hb, gb, eb),
                                        lz=lz)
        e3t, trk = es[k], dict(dg, E=es, dev=dev, isel=k, ok=bool(dev[k] <= TRK and k < NTRK - 1))
    ref = REF.get(round(r, 4))
    res = {'R': r, 'NCAS': ncas, 'M': M, 'ref_DMRG_fc': ref, 'E_RHF': hf.e_tot, 'CASCI': e_cas, 'eOBDF3': e3,
           'dev0': dev0, 'eOBDF3_trk': e3t, 'trk': trk, 'n': occ.tolist(), 't': time.time() - t0,
           'cas_rule': 'lambda_pairs', 'swaps': swaps}
    tx = '' if trk is None else ' (root %d of %d, dev %.3f, overlap %.3f, Lz2 %.2f%s; roots %s)' % (
        trk['isel'] + 1, NTRK, trk['dev'][trk['isel']], trk['ovlp'][trk['isel']], trk['lz2'][trk['isel']],
        '' if trk['ok'] else ', NOT OK', ' '.join('%+.2f/%.3f/%.2f' % ((e - ref) * 1e3, o, x) for e, o, x in
                                                  zip(trk['E'], trk['ovlp'], trk['lz2'])))
    print('F2 CAS(14,%d) R=%.4f  CASCI %+.2f  eOBDF3 %+.2f (1-RDM dev %.3f)  tracked %+.2f%s mEh vs DMRG ref'
          '   n=%s  %.0f s' % (ncas, r, (e_cas - ref) * 1e3, (e3 - ref) * 1e3, dev0, (e3t - ref) * 1e3, tx,
                              numpy.round(occ[:10], 3), res['t']), flush=True)
    return res


if __name__ == '__main__':
    ncas = int(sys.argv[1])
    rs = [float(x) for x in sys.argv[2].split(',')]
    M = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
    out = json.load(open(sys.argv[3])) if os.path.exists(sys.argv[3]) else []
    done = {(x['NCAS'], round(x['R'], 4)) for x in out}
    for r in rs:
        if (ncas, round(r, 4)) in done:
            continue
        out.append(run(ncas, r, M))
        json.dump(out, open(sys.argv[3], 'w'), indent=1)
