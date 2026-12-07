'''Coupled-perturbed OBMP2 (level B) for imaginary perturbations and the PSO
term of the g-tensor, unrestricted and restricted open shell.'''

import numpy
import pytest
from pyscf import gto, scf

import pycmf
from pycmf.mol.roobmp2 import ROOBMP2
from pycmf.properties import cpobmp2, gtensor
from pycmf.properties.gtensor import g_tensor

pytestmark = pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')

H2O_CATION = 'O 0 0 0; H 0 0.7880 -0.5463; H 0 -0.7880 -0.5463'


@pytest.fixture(scope='module')
def h2o_cation():
    mol = gto.M(atom=H2O_CATION, charge=1, spin=1, basis='cc-pvdz', verbose=0)
    uhf = scf.UHF(mol).run(conv_tol=1e-12)
    rohf = scf.ROHF(mol).run(conv_tol=1e-12)
    return mol, uhf, rohf


def _operators(mol, ref):
    dma, dmb = [c[:, :n].dot(c[:, :n].T) for c, n in zip(ref.mo_coeff, ref.nocc)]
    origin = gtensor._charge_center(mol, dma + dmb)
    return gtensor.get_oz1e(mol, origin), gtensor.get_soc1e(mol), origin


def _pso_both_ways(mol, ref):
    '''PSO from the B response (contracted with h_SO) and from the SOC response
    (alpha +, beta -; contracted with h_OZ).'''
    h1, hso, _ = _operators(mol, ref)
    da, db = cpobmp2.solve(ref, h1, (1, 1), conv_tol=1e-11)
    g_b = numpy.einsum('xji,yij->xy', db - da, hso)
    sa, sb = cpobmp2.solve(ref, hso, (1, -1), conv_tol=1e-11)
    g_s = -numpy.einsum('yji,xij->xy', sa + sb, h1)
    return g_b, g_s


def test_unrestricted_equals_ucphf(h2o_cation):
    '''The unrestricted branch reproduces the UCPHF solver of gtensor._make_pso.'''
    mol, uhf, rohf = h2o_cation
    ref = cpobmp2.Reference.from_scf(uhf)
    h1, hso, _ = _operators(mol, ref)
    S = mol.spin * .5
    old = gtensor._make_pso(uhf, uhf.mo_energy, uhf.mo_coeff, mol.nelec, hso, h1, S,
                            conv_tol=1e-11)
    da, db = cpobmp2.solve(ref, h1, (1, 1), conv_tol=1e-11)
    new = numpy.einsum('xji,yij->xy', db - da, hso) / S / gtensor.MUB
    assert abs(new - old).max() < 1e-8


@pytest.mark.parametrize('kind', ['uhf', 'rohf'])
def test_interchange_hf_limit(h2o_cation, kind):
    '''For a Hartree-Fock reference the response matrix is the orbital Hessian:
    solving for B or for the spin-orbit perturbation gives the same tensor.'''
    mol, uhf, rohf = h2o_cation
    ref = cpobmp2.Reference.from_scf(uhf if kind == 'uhf' else rohf)
    g_b, g_s = _pso_both_ways(mol, ref)
    # limited by the HF convergence (|F_ov| ~ 1e-6)
    assert abs(g_b - g_s).max() < 1e-5 * abs(g_b).max()


def test_restricted_finite_field(h2o_cation):
    '''CP-ROHF equals the spin-density response of a complex ROHF calculation
    with the orbital-Zeeman field i*lambda*h added to the core Hamiltonian.'''
    mol, uhf, rohf = h2o_cation
    ref = cpobmp2.Reference.from_scf(rohf)
    h1, hso, _ = _operators(mol, ref)
    da, db = cpobmp2.solve(ref, h1, (1, 1), conv_tol=1e-11)
    g_cp = numpy.einsum('xji,yij->xy', da - db, hso)
    h0 = rohf.get_hcore()
    dm0 = rohf.make_rdm1() + 0j
    lam = 1e-3
    for k in (1, 2):
        sd = []
        for sign in (1, -1):
            mf = scf.ROHF(mol)
            mf.get_hcore = lambda *a: h0 + 1j * sign * lam * h1[k]
            mf.conv_tol = 1e-13
            mf.kernel(dm0)
            assert mf.converged
            dm = mf.make_rdm1()
            sd.append((dm[0] - dm[1]).imag)
        g_ff = numpy.einsum('ji,yij->y', (sd[0] - sd[1]) / (2 * lam), hso)
        # central difference: error ~ lambda^2
        assert abs(g_ff - g_cp[k]).max() < 2e-4 * abs(g_cp[k]).max()


def test_no_beta_electrons():
    '''Without beta electrons UHF and ROHF coincide, and so do their responses;
    UOBMP2 and RO-OBMP2 differ only by the choice of the virtual orbitals.'''
    mol = gto.M(atom='H 0 0 0; H 0 0 0.9', spin=2, basis='cc-pvdz', verbose=0)
    uhf = scf.UHF(mol).run(conv_tol=1e-12)
    rohf = scf.ROHF(mol).run(conv_tol=1e-12)
    gu, gr = g_tensor(uhf, verbose=0), g_tensor(rohf, verbose=0)
    assert abs(gu.dg_pso).max() > 1e-6
    assert abs(numpy.linalg.eigvalsh(gu.g.dot(gu.g.T))
               - numpy.linalg.eigvalsh(gr.g.dot(gr.g.T))).max() < 1e-9
    mpu = pycmf.OBMP2(uhf).run()
    mpr = ROOBMP2(rohf).run()
    pu = numpy.sort(numpy.diag(g_tensor(mpu, verbose=0).dg_pso))
    pr = numpy.sort(numpy.diag(g_tensor(mpr, verbose=0).dg_pso))
    assert abs(pu - pr).max() < 1e-3 * abs(pu).max()


def test_roobmp2_rotation_covariance():
    '''The RO-OBMP2 tensor rotates with the molecule.'''
    theta = .7
    rot = numpy.array([[1, 0, 0],
                       [0, numpy.cos(theta), -numpy.sin(theta)],
                       [0, numpy.sin(theta), numpy.cos(theta)]])
    rot = rot.dot(numpy.array([[numpy.cos(.4), 0, numpy.sin(.4)], [0, 1, 0],
                               [-numpy.sin(.4), 0, numpy.cos(.4)]]))
    coords = numpy.array([[0, 0, 0], [0, .7880, -.5463], [0, -.7880, -.5463]])
    out = []
    for c in (coords, coords.dot(rot.T)):
        mol = gto.M(atom=[('O', c[0]), ('H', c[1]), ('H', c[2])], charge=1, spin=1,
                    basis='6-31g', verbose=0)
        mp = ROOBMP2(scf.ROHF(mol).run(conv_tol=1e-12)).run(conv_tol=1e-10)
        out.append(g_tensor(mp, verbose=0).g)
    assert abs(rot.dot(out[0]).dot(rot.T) - out[1]).max() < 1e-6


def test_uhf_against_orca(h2o_cation):
    '''UHF/cc-pVDZ H2O+ against ORCA 4.1 (eprnmr, origin at the centre of
    electronic charge).  ORCA scales every term by g_e/2; pyCMF uses 1.
    ORCA SOCFlags 1,0,0,0 for the bare one-electron SOC and 1,2,4,0 (Coulomb and
    full exchange) for SOMF.  Values in ppm along the principal axes.'''
    mol, uhf, rohf = h2o_cation
    qed = gtensor.GE / 2
    r1 = g_tensor(uhf, verbose=0)
    rs = g_tensor(uhf, somf=True, amfi=False, verbose=0)
    pso_1e = numpy.sort(numpy.diag(r1.dg_pso)) * 1e6 * qed
    pso_somf = numpy.sort(numpy.diag(rs.dg_pso)) * 1e6 * qed
    rmc = r1.dg_rmc[0, 0] * 1e6 * qed
    assert abs(pso_1e - [60.7, 5214.8, 19745.9]).max() < 2.
    assert abs(pso_somf - [36.1, 3169.9, 12297.9]).max() < 2.
    assert abs(rmc - -327.9) < .2
