'''Linear H6/6-31G, CAS(6,6) (all minimal-basis sigma orbitals), vs FCI: three bonds
broken at once (N2-like) in a Fock space small enough for exact checks.
    python run_h6.py R1,R2,... out.json s'''
import json
import sys
import warnings

import numpy
from pyscf import fci, gto, lib, mcscf, scf, symm

from obdf2 import Downfold
from obdf3 import ActiveSpace, bare3, build_exact, sym_eigh
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)


def setup(r):
    mol = gto.M(atom=';'.join('H 0 0 %.6f' % (k * r) for k in range(6)), basis='6-31g',
                symmetry='D2h', verbose=0)
    hf = scf.RHF(mol).run(conv_tol=1e-11)
    cas = mcscf.CASCI(hf, 6, 6)
    cas.fcisolver.wfnsym = 0
    C = mcscf.sort_mo_by_irrep(cas, hf.mo_coeff, {'Ag': 3, 'B1u': 3})
    cas.kernel(C)
    dm = cas.fcisolver.make_rdm1(cas.ci, 6, 6)
    orbsym = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C)
    osa = numpy.asarray(orbsym[:6])
    occ, U = sym_eigh(dm, osa)
    C = C.copy()
    C[:, :6] = C[:, :6].dot(U)
    e_fci = fci.FCI(hf).kernel()[0]
    return mol, C, occ, osa, e_fci, cas.e_tot


if __name__ == '__main__':
    s = float(sys.argv[3])
    out = []
    for r in [float(x) for x in sys.argv[1].split(',')]:
        mol, C, n0, osa, e_fci, e_cas = setup(r)
        asp = ActiveSpace(6, (3, 3), osa, 0)
        df = Downfold(mol, C, 0, 6, 6)
        na = df.occupations(n0)[df.act]
        e = {'CASCI': e_cas, 'eDF2': asp.solve(*build_exact(df, n0, s=s, keep3=False))[0]}
        for key, kw in (('eDF3', {}), ('wact0', dict(wact=0.)), ('ext', dict(wact='ext'))):
            c, h, v, w3 = build3(df, n0, s, singles1=True, singles2=True, keep3=True, **kw)
            dc, dh, dv = bare3(w3, na)
            e[key] = asp.solve(c - dc, h - dh, v - dv, None)[0]
            e[key + '+w3'] = asp.solve(c, h, v, w3)[0]
        print('R=%.2f n=%s ' % (r, numpy.round(n0, 2)) + ' '.join(
            '%s %.2f' % (k, (x - e_fci) * 1e3) for k, x in e.items()), flush=True)
        out.append({'R': r, 'FCI': e_fci, **e, 'n': n0.tolist()})
        json.dump(out, open(sys.argv[2], 'w'), indent=1)
