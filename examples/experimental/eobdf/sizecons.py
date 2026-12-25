'''Size-consistency of eOBDF: HF(r1) ... HF(r2) at a large separation vs the two monomers.
6-31G, CAS(2,2) (sigma, sigma*) per monomer (CAS(4,4) for the dimer), RHF orbitals, s=1.'''
import sys
import warnings

import numpy
from pyscf import gto, lib, mcscf, scf, symm

from obdf2 import Downfold
from obdf3 import ActiveSpace, bare3, build_exact, sym_eigh
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(1)


def energies(atoms, nmono):
    mol = gto.M(atom=atoms, basis='6-31g', symmetry='C2v', verbose=0)
    hf = scf.RHF(mol)
    hf.irrep_nelec = {'A1': 6 * nmono, 'B1': 2 * nmono, 'B2': 2 * nmono}
    hf.run(conv_tol=1e-12)
    ncore, ncas, nel = 4 * nmono, 2 * nmono, 2 * nmono
    cas = mcscf.CASCI(hf, ncas, nel)
    cas.fcisolver.wfnsym = 0
    C = mcscf.sort_mo_by_irrep(cas, hf.mo_coeff, {'A1': 2 * nmono},
                               {'A1': 2 * nmono, 'B1': nmono, 'B2': nmono})
    cas.fcisolver.conv_tol = 1e-12
    cas.kernel(C)
    dm = cas.fcisolver.make_rdm1(cas.ci, ncas, nel)
    orbsym = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C)
    osa = numpy.asarray(orbsym[ncore:ncore + ncas])
    occ, U = sym_eigh(dm, osa)
    C = C.copy()
    C[:, ncore:ncore + ncas] = C[:, ncore:ncore + ncas].dot(U)
    asp = ActiveSpace(ncas, (nel // 2,) * 2, osa, 0)
    df = Downfold(mol, C, ncore, ncas, nel)
    na = df.occupations(occ)[df.act]
    e = {'CASCI': cas.e_tot}
    e['eOBDF2'] = asp.solve(*build_exact(df, occ, s=1., keep3=False))[0]
    e['eOBDF2+W3'] = asp.solve(*build_exact(df, occ, s=1., keep3=True))[0]
    c, h, v, w3 = build3(df, occ, 1., singles1=True, singles2=True, keep3=True)
    dc, dh, dv = bare3(w3, na)
    e3, vec, _ = asp.solve(c - dc, h - dh, v - dv, None)
    e['eOBDF3'] = e3
    w = w3 if 3 in asp.a else None   # the pure 3-body part vanishes for < 3 electrons
    e['eOBDF3+<W3>'] = e3 + vec.dot(asp.operator(dc, dh, dv, w)).dot(vec)
    return e


r1, r2, d = 0.917, 2.5, float(sys.argv[1]) if len(sys.argv) > 1 else 100.
eA = energies('F 0 0 0; H 0 0 %.4f' % r1, 1)
eB = energies('F 0 0 0; H 0 0 %.4f' % r2, 1)
eAB = energies('F 0 0 0; H 0 0 %.4f; F 0 0 %.4f; H 0 0 %.4f' % (r1, d, d + r2), 2)
print('HF(%.3f) + HF(%.3f) at %.0f A, 6-31G, CAS(2,2)+CAS(2,2)=CAS(4,4)' % (r1, r2, d))
for k in eA:
    dev = (eAB[k] - eA[k] - eB[k]) * 1e3
    print('%-12s E(A)=%.10f E(B)=%.10f E(AB)=%.10f  E(AB)-E(A)-E(B) = %+.2e mEh'
          % (k, eA[k], eB[k], eAB[k], dev))
