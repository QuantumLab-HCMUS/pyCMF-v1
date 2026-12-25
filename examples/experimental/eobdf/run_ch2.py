'''CH2 singlet-triplet gap (cc-pVDZ, C 1s frozen, full-valence CAS(6,6))
against frozen-core FCI.  Each state has its own (state-specific) ensemble.
    python run_ch2.py out.json'''
import json
import sys
import time
import warnings

import numpy
from pyscf import gto, lib, mcscf, mrpt, scf, symm

from obdf2 import Downfold
from obdf3 import ActiveSpace, bare3, build_exact, build_order3, sym_eigh
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)
# FCI-quality geometries (Sherrill et al., JCP 108, 1040 (1998))
GEOM = {'3B1': (1.0753, 133.93), '1A1': (1.1089, 101.89)}
NCORE, NCAS, NEL = 1, 6, 6


def molecule(state):
    r, th = GEOM[state]
    t = numpy.radians(th / 2)
    return gto.M(atom='C 0 0 0; H 0 %.6f %.6f; H 0 %.6f %.6f' % (
        r * numpy.sin(t), r * numpy.cos(t), -r * numpy.sin(t), r * numpy.cos(t)),
        basis='cc-pvdz', symmetry='C2v', spin=2 if state[0] == '3' else 0, verbose=0)


def run(state, s=.5, orb='hf', fci_ref=None, keeps=(False, True), ipea=0., wfac=0., wsemi=True,
        maxit=60):
    mol = molecule(state)
    triplet = state[0] == '3'
    mf = (scf.ROHF if triplet else scf.RHF)(mol).run(conv_tol=1e-11)
    orbsym = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff)
    wfnsym = 0
    if triplet:
        for k in numpy.where(mf.mo_occ == 1)[0]:
            wfnsym ^= orbsym[k]
    nel = (4, 2) if triplet else (3, 3)
    res = {'state': state, 'wfnsym': int(wfnsym)}
    # frozen-core FCI
    t0 = time.time()
    if fci_ref is not None:
        res['FCI'] = fci_ref
    fc = None if fci_ref is not None else mcscf.CASCI(mf, mol.nao - NCORE, nel)
    if fc is not None:
        fc.fcisolver.wfnsym = wfnsym
        fc.fcisolver.conv_tol = 1e-10
        if triplet:
            fc.fcisolver.spin = 2
        res['FCI'] = fc.kernel()[0]
    res['t_fci'] = time.time() - t0
    # CASSCF / NEVPT2 (all-electron PT, C 1s frozen in NEVPT2 is not default)
    mc = mcscf.CASSCF(mf, NCAS, nel)
    mc.fcisolver.wfnsym = wfnsym
    mc.conv_tol = 1e-9
    mc.kernel()
    res['CASSCF'] = mc.e_tot
    res['NEVPT2'] = mc.e_tot + mrpt.NEVPT(mc).kernel()
    # downfolding on ROHF/RHF orbitals
    if orb == 'cas':
        C = mc.mo_coeff.copy()
        dm = mc.fcisolver.make_rdm1(mc.ci, NCAS, nel)
        orbsym = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C)
    else:
        cas = mcscf.CASCI(mf, NCAS, nel)
        cas.fcisolver.wfnsym = wfnsym
        cas.kernel()
        dm = cas.fcisolver.make_rdm1(cas.ci, NCAS, nel)
        C = mf.mo_coeff.copy()
    osa = numpy.asarray(orbsym[NCORE:NCORE + NCAS])
    occ, U = sym_eigh(dm, osa)
    C[:, NCORE:NCORE + NCAS] = C[:, NCORE:NCORE + NCAS].dot(U)
    asp = ActiveSpace(NCAS, nel, osa, wfnsym)
    for keep3 in keeps:
        df = Downfold(mol, C.copy(), NCORE, NCAS, NEL)
        df.frozen = NCORE
        nact, e_old = occ.copy(), None
        for it in range(maxit):
            if keep3 == 'o3':
                c, h, v, w3 = build_order3(df, nact, s=s)
            elif keep3 in ('o3w', 'o3d'):
                c, h, v, w3 = build3(df, nact, s, singles1=True, singles2=True, keep3=True)
                if keep3 == 'o3d':
                    dc, dh, dv = bare3(w3, df.occupations(nact)[df.act])
                    c, h, v, w3 = c - dc, h - dh, v - dv, None
            else:
                c, h, v, w3 = build_exact(df, nact, s=s, keep3=keep3, ipea=ipea, wfac=wfac,
                                          wsemi=wsemi)
            e, vec, dm1 = asp.solve(c, h, v, w3, target_s=1. if triplet else 0.)
            g = .5 * numpy.diag(nact) + .5 * dm1 if it else dm1
            o2, U2 = sym_eigh(g, osa)
            df._rotate_active(U2)
            done = e_old is not None and abs(e - e_old) < 1e-7 and abs(o2 - nact).max() < 1e-5
            nact = o2
            if done:
                break
            e_old = e
        key = keep3 if isinstance(keep3, str) else ('exact3' if keep3 else 'drop3')
        res[key] = e
        res['n_' + key] = nact.tolist()
    print(json.dumps(res), flush=True)
    return res


if __name__ == '__main__':
    out = [run(st) for st in ('3B1', '1A1')]
    t, sgl = out
    for k in ('FCI', 'CASSCF', 'NEVPT2', 'drop3', 'exact3'):
        print('%-7s E(3B1) %.8f  E(1A1) %.8f  gap %.2f mEh  (%.3f kcal/mol)' % (
            k, t[k], sgl[k], (sgl[k] - t[k]) * 1e3, (sgl[k] - t[k]) * 627.5095))
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
