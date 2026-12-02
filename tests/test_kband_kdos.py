#!/usr/bin/env python
'''Tests for the band structure and DOS modules (kband, kdos, kwannier).'''
import unittest
import numpy
from pyscf.pbc import gto, scf


def _diamond_cell():
    a0 = 3.5668
    cell = gto.M(
        atom='C 0 0 0; C %f %f %f' % (a0/4, a0/4, a0/4),
        a=[[0, a0/2, a0/2], [a0/2, 0, a0/2], [a0/2, a0/2, 0]],
        basis='gth-szv', pseudo='gth-pade', verbose=0,
    )
    return cell


class TestInferKmesh(unittest.TestCase):
    def test_cubic_221(self):
        from pycmf.pbc.kband import _infer_kmesh
        cell = _diamond_cell()
        kpts = cell.make_kpts([2, 2, 1])
        km = _infer_kmesh(cell, kpts)
        self.assertEqual(km, [2, 2, 1])

    def test_cubic_222(self):
        from pycmf.pbc.kband import _infer_kmesh
        cell = _diamond_cell()
        kpts = cell.make_kpts([2, 2, 2])
        km = _infer_kmesh(cell, kpts)
        self.assertEqual(km, [2, 2, 2])


class TestBandStructure(unittest.TestCase):
    def test_fourier_interpolation(self):
        '''Test that Fourier interpolation recovers mesh eigenvalues.'''
        cell = _diamond_cell()
        kpts = cell.make_kpts([2, 2, 1])
        mf = scf.KRHF(cell, kpts, exxdiv=None).density_fit().run(conv_tol=1e-10)

        from pycmf.pbc import KOBMP2
        mp = KOBMP2(mf)
        mp.verbose = 0
        mp.kernel()

        ham = mp.downfold(ncas=6, nelecas=6)
        ham.scf()

        # Test band structure creation
        from pycmf.pbc.kband import BandStructure, _infer_kmesh
        kmesh = _infer_kmesh(cell, mp.kpts)
        self.assertEqual(kmesh, [2, 2, 1])

        # Create band structure with explicit k-points = mesh k-points
        # (fractional coordinates)
        scaled_kpts = cell.get_scaled_kpts(mp.kpts)
        bs = BandStructure(ham, frac_kpts=scaled_kpts, methods=['fock'])
        bs.kernel()

        # The interpolated eigenvalues at mesh k-points should reproduce
        # the h1eff eigenvalues
        h1, _ = ham.get_h1eff()
        ref_eig = numpy.array([numpy.linalg.eigvalsh(h1[k]) for k in range(len(kpts))])
        interp_eig = bs.bands['fock'] / 27.211386245988  # back to Hartree

        # Sort and compare
        for k in range(len(kpts)):
            numpy.testing.assert_allclose(
                numpy.sort(interp_eig[k]),
                numpy.sort(ref_eig[k]),
                atol=1e-8,
                err_msg=f'Fourier interpolation mismatch at k-point {k}')


class TestDOS(unittest.TestCase):
    def test_dos_runs(self):
        '''Test that DOS computation runs without error.'''
        cell = _diamond_cell()
        kpts = cell.make_kpts([2, 2, 1])
        mf = scf.KRHF(cell, kpts, exxdiv=None).density_fit().run(conv_tol=1e-10)

        from pycmf.pbc import KOBMP2
        mp = KOBMP2(mf)
        mp.verbose = 0
        mp.kernel()

        ham = mp.downfold(ncas=6, nelecas=6)
        ham.scf()

        from pycmf.pbc.kdos import DOS
        dos = DOS(ham, kmesh=[4, 4, 2], ngrid=200)
        egrid, dos_tot = dos.kernel()

        self.assertEqual(len(egrid), 200)
        self.assertEqual(len(dos_tot), 200)
        self.assertTrue(numpy.all(dos_tot >= 0))
        self.assertIsNotNone(dos.gaps)
        self.assertGreater(dos.gaps['indirect_gap'], 0)


class TestKwannier(unittest.TestCase):
    def test_generate_r_grid(self):
        from pycmf.pbc.kwannier import generate_r_grid
        R = generate_r_grid([2, 2, 2])
        self.assertEqual(len(R), 8)
        # Should contain (0,0,0)
        self.assertIn((0, 0, 0), R)
        # For 2x2x2: ix in {0,1}, mapped to {0, -1} for ix > nk//2=1
        # Actually ix=0 → 0, ix=1 → 1 (since 1 <= 2//2=1), so values are 0 and 1... no
        # nk//2 = 1; ix=0: 0<=1 → 0; ix=1: 1<=1 → 1; so values 0,1
        for r in R:
            for ri in r:
                self.assertIn(ri, [0, 1])

    def test_k_to_r_one_body_roundtrip(self):
        '''Test that k → R → k is an identity.'''
        from pycmf.pbc.kwannier import generate_r_grid, k_to_r_one_body
        nk = 8
        n = 3
        # Random Hermitian matrices at each k-point
        rng = numpy.random.RandomState(42)
        h_k = numpy.zeros((nk, n, n), dtype=numpy.complex128)
        for k in range(nk):
            a = rng.randn(n, n) + 1j * rng.randn(n, n)
            h_k[k] = (a + a.conj().T) / 2

        # Identity rotation
        V_k = numpy.array([numpy.eye(n, dtype=numpy.complex128)] * nk)

        # Cubic k-mesh 2x2x2
        kpts = numpy.array([[i/2, j/2, k/2] for i in range(2)
                            for j in range(2) for k in range(2)], dtype=numpy.float64)
        R_phys = generate_r_grid([2, 2, 2])
        lattice = numpy.eye(3) * 2 * numpy.pi  # Simple cubic

        _, h_R = k_to_r_one_body(h_k, V_k, kpts, R_phys, lattice)

        # Reconstruct h(k) from h(R)
        R_cart = numpy.array([rx * lattice[0] + ry * lattice[1] + rz * lattice[2]
                              for rx, ry, rz in R_phys], dtype=numpy.float64)
        for ik in range(nk):
            phase = numpy.exp(1j * numpy.dot(kpts[ik], R_cart.T))
            h_recon = numpy.einsum('r,rpq->pq', phase, h_R)
            numpy.testing.assert_allclose(h_recon, h_k[ik], atol=1e-10)


if __name__ == '__main__':
    unittest.main()
