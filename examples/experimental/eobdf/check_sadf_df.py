'''DF error of sadf.build3 against its exact-integral build (validated against oodf to 1e-12,
flow/test_sadf2.log): RI vs JK-fit auxiliary basis, with/without exact no-virtual blocks.
    python check_sadf_df.py'''
import time
import warnings

from pyscf import lib

import sadf
from check_sadf import N2, hchain, setup

warnings.simplefilter('ignore')
lib.num_threads(int(__import__('os').environ.get('OMP_NUM_THREADS', 1)))
CASES = [('H6/6-31G (6,6) R=2.0', hchain(2.0), '6-31g', 0, 6, 6, (), 'cc-pvdz'),
         ('H6/cc-pVDZ (6,6) R=2.0', hchain(2.0), 'cc-pvdz', 0, 6, 6, (), 'cc-pvdz'),
         ('N2/cc-pVDZ (6,6) fz2', N2, 'cc-pvdz', 4, 6, 6, (0, 1), 'cc-pvdz'),
         ('N2/cc-pVTZ (6,6) fz2', N2, 'cc-pvtz', 4, 6, 6, (0, 1), 'cc-pvtz')]

if __name__ == '__main__':
    for name, atom, basis, ncore, ncas, nel, frozen, fit in CASES:
        mol, C, w = setup(atom, basis, ncore, ncas, nel)
        t0 = time.time()
        ref = sadf.build3(mol, C, ncore, ncas, w, frozen=frozen)
        t_ex = time.time() - t0
        e_ref = sadf.fci_singlet(*ref, ncas, nel)[0]
        out = []
        for aux in (fit + '-ri', fit + '-jkfit'):
            for occ in (False, True):
                t0 = time.time()
                h = sadf.build3(mol, C, ncore, ncas, w, frozen=frozen, auxbasis=aux, exact_occ=occ)
                t = time.time() - t0
                de = sadf.fci_singlet(*h, ncas, nel)[0] - e_ref
                out.append('%s%s %+.3f (%.1fs)' % (aux.split('-')[-1], '+occ' if occ else '',
                                                    de * 1e3, t))
        print('%-24s nmo %3d exact %.1fs | dE(mEh) ' % (name, C.shape[1], t_ex) + ' | '.join(out),
              flush=True)
