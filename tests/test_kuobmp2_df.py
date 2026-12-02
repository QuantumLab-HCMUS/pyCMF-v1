'''Tests for the DF-based unrestricted k-point OBMP2 (KUOBMP2).

The main consistency check: on a closed-shell system, KUOBMP2 should give
the same energy as KOBMP2 (restricted).
'''

import unittest
import numpy
from pyscf.pbc import gto, scf


class TestKUOBMP2DF(unittest.TestCase):
    '''KUOBMP2 on a hydrogen chain (closed shell, STO-3G).'''

    @classmethod
    def setUpClass(cls):
        cell = gto.Cell()
        cell.atom = 'H 0 0 0; H 0 0 1.4'
        cell.basis = 'sto-3g'
        cell.a = numpy.diag([10., 10., 2.8])
        cell.unit = 'bohr'
        cell.verbose = 0
        cell.build()
        cls.cell = cell

        nk = 3
        kpts = cell.make_kpts([1, 1, nk])

        # Restricted HF
        mf_r = scf.KRHF(cell, kpts)
        mf_r.verbose = 0
        mf_r.kernel()
        cls.mf_r = mf_r

        # Unrestricted HF (from RHF → UHF)
        mf_u = mf_r.to_uhf()
        cls.mf_u = mf_u

    def test_energy_vs_kobmp2(self):
        '''KUOBMP2 on closed shell == KOBMP2.'''
        from pycmf.pbc.kobmp2 import KOBMP2
        from pycmf.pbc.kuobmp2_df import KUOBMP2

        # Restricted KOBMP2
        mp_r = KOBMP2(self.mf_r)
        mp_r.verbose = 0
        mp_r.bch_order = 1
        mp_r.max_cycle = 100
        mp_r.conv_tol = 1e-11
        mp_r.kpt_symmetry = False
        e_r = mp_r.kernel()

        # Unrestricted KUOBMP2
        mp_u = KUOBMP2(self.mf_u)
        mp_u.verbose = 0
        mp_u.bch_order = 1
        mp_u.max_cycle = 100
        mp_u.conv_tol = 1e-11
        e_u = mp_u.kernel()

        self.assertTrue(mp_r.converged, 'KOBMP2 did not converge')
        self.assertTrue(mp_u.converged, 'KUOBMP2 did not converge')
        # same working equations and the same threshold: the iterations coincide
        self.assertAlmostEqual(e_r, e_u, places=8,
                               msg=f'KOBMP2 E={e_r:.12f} vs KUOBMP2 E={e_u:.12f}')

    def test_multiorbital_first_cycle(self):
        '''Diamond (4 occupied, 12 virtual per k-point): one cycle from the
        same orbitals must give the restricted energy.  The H2 cell has one
        occupied and one virtual orbital per k-point and cannot detect index
        errors in the exchange amplitudes.'''
        from pycmf.pbc.kobmp2 import KOBMP2
        from pycmf.pbc.kuobmp2_df import KUOBMP2
        cell = gto.Cell()
        cell.atom = 'C 0 0 0; C 0.89175 0.89175 0.89175'
        cell.a = numpy.array([[0, 1.7835, 1.7835], [1.7835, 0, 1.7835], [1.7835, 1.7835, 0]])
        cell.basis = 'gth-szv'
        cell.pseudo = 'gth-pade'
        cell.verbose = 0
        cell.build()
        mf = scf.KRHF(cell, cell.make_kpts([2, 2, 2])).density_fit()
        mf.kernel()
        e = []
        for mp in (KOBMP2(mf), KUOBMP2(mf.to_uhf())):
            mp.verbose = 0
            mp.bch_order = 1
            mp.max_cycle = 3
            mp.kpt_symmetry = False
            e.append(mp.kernel())
        self.assertAlmostEqual(e[0], e[1], places=9)

    def test_first_iteration_energy(self):
        '''First build (without orbital optimisation) gives the correlation energy.'''
        from pycmf.pbc.kuobmp2_df import KUOBMP2

        mp = KUOBMP2(self.mf_u)
        mp.verbose = 0
        mp.bch_order = 1

        (mo_energy_a, mo_coeff_a, nocc_a,
         mo_energy_b, mo_coeff_b, nocc_b) = mp._init_orbitals()

        mo_energy_chan = mo_energy_a + mo_energy_b
        mo_coeff_chan = mo_coeff_a + mo_coeff_b
        nocc_chan = nocc_a + nocc_b

        im = mp.build(mo_energy_chan, mo_coeff_chan, nocc_chan)
        self.assertIsNotNone(im)
        self.assertLess(im.e_corr, 0, 'Correlation energy should be negative')
        self.assertAlmostEqual(im.e_hf, self.mf_r.e_tot, places=8,
                               msg='HF energy mismatch')


if __name__ == '__main__':
    unittest.main()
