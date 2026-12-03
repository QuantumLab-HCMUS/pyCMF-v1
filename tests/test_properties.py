import numpy
import pytest
from pyscf import mp

import pycmf


def test_mp2_like_density_first_cycle(mf_cache):
    '''After one cycle the correlated density is the unrelaxed MP2 one.'''
    mf = mf_cache('oh')
    m = pycmf.OBMP2(mf, max_cycle=1)
    m.verbose = 0
    m.kernel()
    ref = numpy.array(mp.UMP2(mf).run().make_rdm1(ao_repr=True))
    assert abs(m.make_rdm1(correlated=True) - ref).max() < 1e-9
    assert abs(m.make_rdm1() - mf.make_rdm1()).max() < 1e-9

    mf = mf_cache('h2o', 'rhf')
    m = pycmf.OBMP2(mf, max_cycle=1)
    m.verbose = 0
    m.kernel()
    ref = mp.MP2(mf).run().make_rdm1(ao_repr=True)
    assert abs(m.make_rdm1(correlated=True) - ref).max() < 1e-9


def test_density_traces(mf_cache):
    mf = mf_cache('oh')
    s = mf.get_ovlp()
    for bch_order in (2, 1):
        m = pycmf.OBMP2(mf, bch_order=bch_order).run()
        for correlated in (False, True):
            dma, dmb = m.make_rdm1(correlated=correlated)
            assert abs(numpy.trace(dma.dot(s)) - 5) < 1e-9
            assert abs(numpy.trace(dmb.dot(s)) - 4) < 1e-9
            dm_mo = m.make_rdm1(ao_repr=False, correlated=correlated)
            assert abs(dm_mo[0] - dm_mo[0].T).max() < 1e-12


def test_spin_square(mf_cache):
    '''Reference values printed by the original implementation.'''
    mf = mf_cache('oh')
    m = pycmf.OBMP2(mf, conv_tol=1e-10).run()
    assert abs(m.spin_square()[0] - 0.752525) < 2e-6
    assert abs(m.spin_square(correlated=True)[0] - 0.75163026) < 2e-7
    assert m.spin_square()[0] < mf.spin_square()[0]
    assert pycmf.OBMP2(mf_cache('h2o', 'rhf')).spin_square() == (0., 1.)


def test_hyperfine_coupling(mf_cache):
    '''Fermi-contact couplings (MHz) of O and H in OH; original implementation.'''
    m = pycmf.OBMP2(mf_cache('oh'), conv_tol=1e-10).run()
    assert abs(m.hfcc() - numpy.array([-121.869926, -106.324312])).max() < 1e-3
    assert m.hfcc(atoms=[1], correlated=True).shape == (1,)


H2O_CATION = 'O 0 0 0; H 0 0.7880 -0.5463; H 0 -0.7880 -0.5463'


@pytest.fixture(scope='module')
def h2o_cation():
    '''OBMP2 on H2O+ (2B1, molecule in the yz plane, SOMO = O 2p_x).

    A non-degenerate radical: OH (2Pi) is unsuitable for perturbative
    g-tensors because the pi_x/pi_y near-degeneracy makes the response
    nearly singular.
    '''
    from pyscf import gto, scf
    mol = gto.M(atom=H2O_CATION, basis='6-31g', charge=1, spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    return pycmf.OBMP2(mf, conv_tol=1e-10, verbose=0).run()


def test_gtensor_h2o_cation(h2o_cation, mf_cache):
    '''g-tensor of H2O+ (6-31G): C2v axes, physical pattern, regression.'''
    from pycmf.properties.gtensor import g_tensor
    r = g_tensor(h2o_cation, verbose=0)
    # C2v: the tensor is diagonal in the molecular frame
    assert abs(r.g - numpy.diag(numpy.diag(r.g))).max() < 1e-10
    dg = numpy.diag(r.dg) * 1e6
    # SOMO is O 2p_x: L_y couples it to the in-plane 3a1 orbital (largest
    # positive shift), L_x does not couple it (small negative RMC-dominated shift)
    assert dg[1] > dg[2] > 0 > dg[0]
    assert abs(dg - [-148.420, 17471.275, 4391.246]).max() < 0.05
    ru = g_tensor(h2o_cation, cphf=False, verbose=0)
    assert abs(numpy.diag(ru.dg) * 1e6 - [-187.431, 1889.486, 1187.444]).max() < 0.05
    assert abs(r.dg_rmc - ru.dg_rmc).max() < 1e-14
    with pytest.raises(ValueError):
        g_tensor(pycmf.OBMP2(mf_cache('h2o', 'rhf')).run())


def test_gtensor_somf(h2o_cation):
    '''SOMF: the 2e SOC screens the 1e SOC; AMFI close to the full 2e SOMF.'''
    from pycmf.properties.gtensor import g_tensor
    r1e = g_tensor(h2o_cation, verbose=0)
    r_somf = g_tensor(h2o_cation, somf=True, verbose=0)
    r_full = g_tensor(h2o_cation, somf=True, amfi=False, verbose=0)
    dg1e, dgs, dgf = (numpy.diag(x.dg_pso) for x in (r1e, r_somf, r_full))
    assert 0.5 < dgs[1] / dg1e[1] < 0.8
    assert abs(dgs[1] - dgf[1]) / abs(dgf[1]) < 0.05
    assert abs(numpy.diag(r_somf.dg) * 1e6 - [-177.667, 11151.789, 2812.479]).max() < 0.05


def test_gtensor_rotation_covariance():
    '''g transforms as R g R^T when the molecule is rotated by R.'''
    from pyscf import gto, scf
    from pycmf.properties.gtensor import g_tensor
    R = numpy.linalg.qr(numpy.random.RandomState(7).randn(3, 3))[0]
    if numpy.linalg.det(R) < 0:
        R[:, 0] *= -1
    xyz = numpy.array([[0, 0, 0], [0, 0.7880, -0.5463], [0, -0.7880, -0.5463]])
    gs = []
    for coords in (xyz, xyz.dot(R.T)):
        mol = gto.M(atom=list(zip('OHH', coords)), basis='6-31g', charge=1,
                    spin=1, verbose=0)
        m = pycmf.OBMP2(scf.UHF(mol).run(conv_tol=1e-12), conv_tol=1e-10,
                        verbose=0).run()
        gs.append([g_tensor(m, verbose=0, **kw).g for kw in
                   ({}, {'cphf': False}, {'somf': True})])
    for g0, g1 in zip(*gs):
        assert abs(R.dot(g0).dot(R.T) - g1).max() < 1e-7


def test_gtensor_hydrogen_atom():
    '''Breit limit for H: RMC = -alpha^2, DSO = +alpha^2/3, PSO = 0.'''
    from pyscf import gto, scf
    from pyscf.data import nist
    from pycmf.properties.gtensor import g_tensor
    a2 = nist.ALPHA ** 2
    basis = gto.uncontract(gto.load('aug-cc-pvqz', 'H'))
    mol = gto.M(atom='H 0 0 0', basis=basis, spin=1, verbose=0)
    m = pycmf.OBMP2(scf.UHF(mol).run(), verbose=0).run()
    r = g_tensor(m, gauge_origin=(0, 0, 0), verbose=0)
    assert abs(r.dg_rmc / a2 + numpy.eye(3)).max() < 1e-3
    assert abs(r.dg_dso / a2 - numpy.eye(3) / 3).max() < 1e-3
    assert abs(r.dg_pso).max() < 1e-12


def test_gtensor_pso_vs_ghf_finite_field():
    '''Coupled PSO column z equals <L>/S from a complex GHF calculation with
    the 1e SOC sigma_z (i h_z) in the core Hamiltonian (Hellmann-Feynman).'''
    import scipy.linalg
    from pyscf import gto, scf
    from pycmf.properties import gtensor
    mol = gto.M(atom=H2O_CATION, basis='6-31g', charge=1, spin=1, verbose=0)
    uhf = scf.UHF(mol).run(conv_tol=1e-12)
    dma, dmb = uhf.make_rdm1()
    origin = gtensor._charge_center(mol, dma + dmb)
    hso = gtensor.get_soc1e(mol)
    h1 = gtensor.get_oz1e(mol, origin)
    g_cphf = gtensor._make_pso(uhf, uhf.mo_energy, uhf.mo_coeff, mol.nelec,
                               hso, h1, 0.5, conv_tol=1e-12)
    hcore = scipy.linalg.block_diag(uhf.get_hcore(), uhf.get_hcore())
    L = [scipy.linalg.block_diag(2j * h1[k], 2j * h1[k]) for k in range(3)]
    lz = []
    for lam in (1, -1):
        ghf = scf.GHF(mol)
        hc = hcore + lam * scipy.linalg.block_diag(1j * hso[2], -1j * hso[2])
        ghf.get_hcore = lambda *args, hc=hc: hc
        ghf.conv_tol = 1e-12
        ghf.kernel(scipy.linalg.block_diag(dma, dmb).astype(complex))
        dm = ghf.make_rdm1()
        lz.append(numpy.array([numpy.einsum('ij,ji->', dm, x).real for x in L]))
    g_ghf = (lz[0] - lz[1]) / 2 / 0.5
    assert abs(g_ghf - g_cphf[:, 2]).max() < 1e-3 * abs(g_cphf).max()


def test_dipole_and_koopmans(mf_cache):
    m = pycmf.OBMP2(mf_cache('h2o', 'rhf'), conv_tol=1e-10).run()
    dip = m.dip_moment(verbose=0)
    assert abs(dip[:2]).max() < 1e-8 and 2.0 < abs(dip[2]) < 3.0
    assert abs(m.ip_koopmans() + m.mo_energy[4]) < 1e-12
    assert abs(m.ea_koopmans() + m.mo_energy[5]) < 1e-12
    mu = pycmf.OBMP2(mf_cache('h2o', 'uhf'), conv_tol=1e-10).run()
    assert abs(mu.ip_koopmans()[0] - m.ip_koopmans()) < 1e-6
    assert abs(numpy.linalg.norm(mu.dip_moment(verbose=0)) - numpy.linalg.norm(dip)) < 1e-5
