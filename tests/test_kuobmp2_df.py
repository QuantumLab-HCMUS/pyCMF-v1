'''Tests for the DF-based unrestricted k-point OBMP2 (KUOBMP2).

* closed shell: KUOBMP2(mf.to_uhf()) == KOBMP2(mf), BCH orders 1 and 2,
  with and without spin-component scaling and k-point symmetry, energies,
  bands and IPEA corrections;
* open shell: an n x 1 x 1 k-mesh equals the Gamma point of the n x 1 x 1
  supercell (energy per cell), the Gamma point equals the molecular UOBMP2
  with the same density-fitted integrals, and the result does not depend on
  which spin is called alpha.
'''

import unittest
import warnings

import numpy
from pyscf.pbc import gto, scf


def _run(cls, mf, **kw):
    mp = cls(mf)
    mp.verbose = 0
    mp.conv_tol = 1e-10
    for key, val in kw.items():
        setattr(mp, key, val)
    mp.kernel()
    return mp


def _max_band_diff(mp_u, mp_r):
    return max(abs(mp_u.mo_energy[s][k] - mp_r.mo_energy[k]).max()
               for s in (0, 1) for k in range(len(mp_r.mo_energy)))


class TestClosedShellH2(unittest.TestCase):
    '''H2 chain (STO-3G), three k-points: KUOBMP2 == KOBMP2.'''

    @classmethod
    def setUpClass(cls):
        warnings.simplefilter('ignore')
        cell = gto.Cell()
        cell.atom = 'H 0 0 0; H 0 0 1.4'
        cell.basis = 'sto-3g'
        cell.a = numpy.diag([10., 10., 2.8])
        cell.unit = 'bohr'
        cell.verbose = 0
        cell.build()
        mf = scf.KRHF(cell, cell.make_kpts([1, 1, 3]))
        mf.conv_tol = 1e-11
        mf.kernel()
        cls.mf = mf

    def _compare(self, **kw):
        from pycmf.pbc.kobmp2 import KOBMP2
        from pycmf.pbc.kuobmp2_df import KUOBMP2
        r = _run(KOBMP2, self.mf, **kw)
        u = _run(KUOBMP2, self.mf.to_uhf(), **kw)
        self.assertTrue(r.converged and u.converged)
        self.assertAlmostEqual(r.e_tot, u.e_tot, places=9)
        self.assertLess(_max_band_diff(u, r), 1e-7)
        self.assertAlmostEqual(r.band_gap(), u.band_gap(), places=7)
        return r, u

    def test_bch2(self):
        self._compare(kpt_symmetry=False)

    def test_bch2_symmetry(self):
        self._compare(kpt_symmetry=True)

    def test_bch1(self):
        self._compare(kpt_symmetry=False, bch_order=1)

    def test_scs(self):
        self._compare(kpt_symmetry=False, c_os=1.2, c_ss=1 / 3.)

    def test_sos(self):
        self._compare(kpt_symmetry=False, c_os=1.3, c_ss=0.)

    def test_ipea(self):
        for c_os, c_ss in ((1., 1.), (1.2, 1 / 3.)):
            r, u = self._compare(kpt_symmetry=False, c_os=c_os, c_ss=c_ss)
            gr, gu = r.ipea(nvir=1), u.ipea(nvir=1)
            self.assertAlmostEqual(gr, gu, places=8)
            for s in (0, 1):
                for k in range(3):
                    self.assertLess(abs(u.ip[s][k] - r.ip[k]).max(), 1e-8)
                    self.assertLess(abs(u.ea[s][k] - r.ea[k]).max(), 1e-8)

    def test_first_iteration_energy(self):
        '''One cycle of BCH order 2 at the Hartree-Fock orbitals: negative
        correlation energy, HF energy of the mean field.'''
        from pycmf.pbc.kuobmp2_df import KUOBMP2
        mp = _run(KUOBMP2, self.mf.to_uhf(), max_cycle=1, kpt_symmetry=False)
        im = mp._last
        self.assertLess(im.e_corr, 0)
        self.assertAlmostEqual(im.e_hf, self.mf.e_tot, places=8)


class TestClosedShellDiamond(unittest.TestCase):
    '''Diamond, gth-szv, 2x2x2 (4 occupied and 4 virtual bands): the H2 cell
    cannot detect index errors in the exchange amplitudes.  Three cycles from
    the same orbitals, with the little-group reduction of the k-point sums.'''

    def test_bch2_symmetry_ipea(self):
        from pycmf.pbc.kobmp2 import KOBMP2
        from pycmf.pbc.kuobmp2_df import KUOBMP2
        warnings.simplefilter('ignore')
        cell = gto.Cell()
        cell.atom = 'C 0 0 0; C 0.89175 0.89175 0.89175'
        cell.a = numpy.array([[0, 1.7835, 1.7835], [1.7835, 0, 1.7835], [1.7835, 1.7835, 0]])
        cell.basis = 'gth-szv'
        cell.pseudo = 'gth-pade'
        cell.verbose = 0
        cell.build()
        mf = scf.KRHF(cell, cell.make_kpts([2, 2, 2])).density_fit()
        mf.kernel()
        for c_os, c_ss in ((1., 1.), (1.2, 1 / 3.)):
            r = _run(KOBMP2, mf, max_cycle=3, c_os=c_os, c_ss=c_ss)
            u = _run(KUOBMP2, mf.to_uhf(), max_cycle=3, c_os=c_os, c_ss=c_ss)
            self.assertAlmostEqual(r.e_tot, u.e_tot, places=9)
            self.assertLess(_max_band_diff(u, r), 1e-8)
            self.assertAlmostEqual(r.ipea(nvir=1), u.ipea(nvir=1), places=8)


def _chain(n):
    """H2 + H per cell (sto-3g; 2 alpha and 1 beta electron per cell, i.e.
    ferromagnetic order of the H atoms), n x 1 x 1 k-mesh."""
    cell = gto.Cell()
    cell.atom = 'H 0 0 0; H 1.4 0 0; H 4.7 0 0'
    cell.basis = 'sto-3g'
    cell.a = numpy.diag([8.0, 5., 5.])
    cell.unit = 'bohr'
    cell.spin = 1
    cell.verbose = 0
    cell.build()
    kmf = scf.KUHF(cell, cell.make_kpts([n, 1, 1])).density_fit()
    kmf.nelec = (2 * n, n)
    kmf.conv_tol = 1e-11
    kmf.kernel()
    return kmf


def _supercell(kmf):
    """Gamma point of the supercell with the orbitals of the k-mesh (k2gamma),
    without a new SCF, which could leave the translation-symmetric state."""
    from pyscf.pbc.tools import k2gamma
    smf0 = k2gamma.k2gamma(kmf)
    smf = scf.KUHF(smf0.cell, numpy.zeros((1, 3))).density_fit()
    smf.mo_coeff = [[numpy.asarray(c)] for c in smf0.mo_coeff]
    smf.mo_occ = [[numpy.asarray(o)] for o in smf0.mo_occ]
    smf.mo_energy = [[numpy.asarray(e)] for e in smf0.mo_energy]
    smf.e_tot = smf.energy_tot(smf.make_rdm1())
    return smf


class TestOpenShell(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        warnings.simplefilter('ignore')
        cls.n = 3
        cls.kmf = _chain(cls.n)

    def test_kmesh_equals_supercell(self):
        """n x 1 x 1 k-mesh == Gamma point of the n x 1 x 1 supercell, per
        cell: first-cycle and self-consistent correlation energies (the
        density-fitting difference of the HF energies, 2e-9 Ha, cancels)."""
        n = self.n
        smf = _supercell(self.kmf)
        self.assertAlmostEqual(smf.e_tot / n, self.kmf.e_tot, places=7)
        # (1.2, 1/3): unequal spin scaling, so that the alpha and beta blocks of the open shell differ
        for sc in ({}, {'c_os': 1.2, 'c_ss': 1 / 3.}):
            self._kmesh_supercell(smf, sc)

    def _kmesh_supercell(self, smf, sc):
        from pycmf.pbc.kuobmp2_df import KUOBMP2
        n = self.n
        for kw in ({'max_cycle': 1}, {}):
            kw = dict(kw, **sc)
            k = _run(KUOBMP2, self.kmf, kpt_symmetry=False, **kw)
            g = _run(KUOBMP2, smf, **kw)
            if 'max_cycle' in kw:
                self.assertAlmostEqual(g._last.e_corr / n, k._last.e_corr, places=10)
            else:
                self.assertTrue(k.converged and g.converged)
                self.assertAlmostEqual((g.e_tot - smf.e_tot) / n, k.e_tot - self.kmf.e_tot,
                                       places=10)
                self.assertAlmostEqual(g.e_tot / n, k.e_tot, places=7)
                self.assertAlmostEqual(g.band_gap(), k.band_gap(), places=7)
                if sc:
                    ga, ka = g.ipea(nvir=1), k.ipea(nvir=1)
                    self.assertAlmostEqual(ga, ka, places=7)

    def test_gamma_equals_molecular(self):
        """Gamma-point KUOBMP2 == molecular UOBMP2 on the PBC UHF object with
        the same Gaussian density fitting (same integrals)."""
        from pycmf.mol.obmp2 import UOBMP2
        from pycmf.pbc.kuobmp2_df import KUOBMP2
        kmf = _chain(1)
        gmf = scf.UHF(kmf.cell).density_fit()
        gmf.with_df = kmf.with_df
        gmf.conv_tol = 1e-11
        gmf.kernel(dm0=numpy.asarray(kmf.make_rdm1())[:, 0].real)
        self.assertAlmostEqual(gmf.e_tot, kmf.e_tot, places=9)
        for sc in ({}, {'c_os': 1.2, 'c_ss': 1 / 3.}):
            g = _run(KUOBMP2, kmf, **sc)
            m = _run(UOBMP2, gmf, **sc)
            self.assertAlmostEqual(g.e_tot, m.e_tot, places=9)

    def test_spin_swap(self):
        from pycmf.pbc.kuobmp2_df import KUOBMP2
        kmf = self.kmf
        for sc in ({}, {'c_os': 1.2, 'c_ss': 1 / 3.}):
            a = _run(KUOBMP2, kmf, **sc)
            b = _run(KUOBMP2, kmf, mo_coeff=[kmf.mo_coeff[1], kmf.mo_coeff[0]],
                     mo_occ=[kmf.mo_occ[1], kmf.mo_occ[0]],
                     mo_energy=[kmf.mo_energy[1], kmf.mo_energy[0]], **sc)
            self.assertAlmostEqual(a.e_tot, b.e_tot, places=9)
            self.assertAlmostEqual(a.band_gap(), b.band_gap(), places=8)
            self.assertAlmostEqual(a.ipea(nvir=1), b.ipea(nvir=1), places=8)


class TestExport(unittest.TestCase):

    def test_export(self):
        import pycmf.pbc
        from pycmf.pbc import kuobmp2, kuobmp2_df
        self.assertIs(pycmf.pbc.KUOBMP2, kuobmp2_df.KUOBMP2)
        self.assertIs(pycmf.pbc.KUOBMP2_v02, kuobmp2.KUOBMP2)

    def test_v02_is_deprecated(self):
        from pycmf.pbc import KUOBMP2_v02
        cell = gto.M(atom='H 0 0 0; H 0 0 1.4', basis='sto-3g', a=numpy.diag([6., 6., 2.8]),
                     unit='bohr', verbose=0)
        mf = scf.KUHF(cell, cell.make_kpts([1, 1, 2]))
        mf.mo_coeff = mf.mo_occ = mf.mo_energy = [numpy.zeros((2, 2, 2))] * 2
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                KUOBMP2_v02(mf)
            except Exception:
                pass
        self.assertTrue(any(issubclass(x.category, DeprecationWarning) for x in w))


if __name__ == '__main__':
    unittest.main()
