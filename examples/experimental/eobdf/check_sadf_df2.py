'''DF error of sadf.build3 (consistent fit, exact_occ=False) along a PES: absolute and relative to
the first geometry. Auxiliary bases: RI of the same cardinal number, one higher, pyscf autoaux.
Reference: sadf exact integrals (= oodf to 1e-12, flow/test_sadf2.log).  N2 r in bohr from the
Li-Evangelista grid (n2setup.RB) at full precision; H6 chain model.
    python check_sadf_df2.py'''
import time
import warnings

from pyscf import gto, lib
from pyscf.df.autoaux import autoaux

import sadf
from check_sadf import hchain, setup

warnings.simplefilter('ignore')
lib.num_threads(int(__import__('os').environ.get('OMP_NUM_THREADS', 1)))


def n2(rb):
    return 'N 0 0 0; N 0 0 %r' % (rb * lib.param.BOHR)


SETS = [('H6/cc-pVDZ (6,6)', [(R, hchain(R)) for R in (1.0, 2.0, 3.0)], 'cc-pvdz', 0, 6, 6, (),
         ['cc-pvdz-ri', 'cc-pvtz-ri', 'auto']),
        ('N2/cc-pVDZ (6,6) fz2', [(rb, n2(rb)) for rb in (2.118, 3.6)], 'cc-pvdz', 4, 6, 6, (0, 1),
         ['cc-pvdz-ri', 'cc-pvtz-ri', 'auto']),
        ('N2/cc-pVTZ (6,6) fz2', [(rb, n2(rb)) for rb in (2.118, 3.6)], 'cc-pvtz', 4, 6, 6, (0, 1),
         ['cc-pvtz-ri', 'cc-pvqz-ri', 'auto'])]

if __name__ == '__main__':
    for name, geoms, basis, ncore, ncas, nel, frozen, auxs in SETS:
        d0 = {}
        for R, atom in geoms:
            mol, C, w = setup(atom, basis, ncore, ncas, nel)
            e_ref = sadf.fci_singlet(*sadf.build3(mol, C, ncore, ncas, w, frozen=frozen), ncas,
                                     nel)[0]
            out = []
            for aux in auxs:
                ab = autoaux(mol) if aux == 'auto' else aux
                naux = gto.M(atom=atom, basis=ab, verbose=0).nao
                t0 = time.time()
                h = sadf.build3(mol, C, ncore, ncas, w, frozen=frozen, auxbasis=ab)
                t = time.time() - t0
                de = (sadf.fci_singlet(*h, ncas, nel)[0] - e_ref) * 1e3
                d0.setdefault(aux, de)
                out.append('%s(%d) %+.3f rel %+.3f %.1fs' % (aux, naux, de, de - d0[aux], t))
            print('%-22s R %.3f nmo %3d | dE mEh: ' % (name, R, C.shape[1]) + ' | '.join(out),
                  flush=True)
