'''State-specific calculations started from a non-Aufbau determinant.'''

import pytest
from pyscf import scf

import pycmf
from pycmf.core import occupation
from conftest import make_mol

# original implementation, alpha HOMO -> LUMO excited determinant of water
E_MOM_UHF = -75.71282685909686
E_OBMP2 = -75.8094975850136
E_O2BMP2 = -75.78376321621603


@pytest.fixture(scope='module')
def mf_excited():
    mol = make_mol('h2o')
    mf0 = scf.UHF(mol).run(conv_tol=1e-12)
    occ = mf0.mo_occ.copy()
    occ[0][4], occ[0][5] = 0, 1
    mf = scf.addons.mom_occ(scf.UHF(mol), mf0.mo_coeff, occ)
    mf.conv_tol = 1e-12
    mf.kernel(mf.make_rdm1(mf0.mo_coeff, occ))
    assert abs(mf.e_tot - E_MOM_UHF) < 1e-7
    return mf


@pytest.mark.parametrize('scheme', ['imom', 'mom'])
def test_excited_state(mf_excited, scheme):
    m = pycmf.OBMP2(mf_excited, occupation=scheme, conv_tol=1e-10).run()
    assert m.converged
    assert abs(m.e_tot - E_OBMP2) < 1e-7
    assert m.spin_square()[0] > 0.9  # spin-mixed open-shell determinant


def test_excited_state_o2bmp2(mf_excited):
    m = pycmf.O2BMP2(mf_excited, c_os=1.2, occupation='imom', conv_tol=1e-10).run()
    assert abs(m.e_tot - E_O2BMP2) < 1e-7


def test_non_aufbau_start_is_reordered(mf_cache):
    '''A determinant given by mo_occ is used even if it is not Aufbau.'''
    mf = mf_cache('h2o')
    occ = mf.mo_occ.copy()
    occ[0][4], occ[0][5] = 0, 1
    m = pycmf.OBMP2(mf, mo_occ=occ, max_cycle=1, occupation='imom')
    m.verbose = 0
    m.kernel()
    assert m.e_ref > mf.e_tot + 0.1


def test_select():
    import numpy
    e = numpy.arange(4.)
    c = numpy.eye(4)
    ref = c[:, [0, 2]]
    e2, c2 = occupation.select(e, c, 2, 'imom', ref, numpy.eye(4))
    assert list(e2) == [0., 2., 1., 3.]
    assert occupation.lost_overlap(c2, 2, ref, numpy.eye(4)) < 1e-12


# ---- Ms = 1 triplets and the Ziegler sum rule

# full CI of water/6-31G (geometry 'h2o' of conftest), symmetry- and
# spin-resolved: lowest 3B1 and 1B1 (channel 1b1 -> 4a1, orbitals 4 -> 5),
# excitation energies from the 1A1 ground state in eV
FCI_3B1, FCI_1B1 = 7.757, 8.489
# the same sum rule evaluated with separate MOM-UHF/UOBMP2 calculations in
# symmetry-adapted orbitals (independent script of the NOCI/Ziegler report)
ZIEGLER_3B1, ZIEGLER_1B1 = 7.899, 8.640


def test_mom_triplet(mf_cache):
    from pycmf.mol import excited
    mf = mf_cache('h2o')
    t = excited.mom_triplet(mf, 4, 5)
    assert t.converged
    assert t.mol.spin == 2 and t.mol.nelec == (6, 4) and mf.mol.spin == 0
    assert abs(t.spin_square()[0] - 2) < 1e-2
    # the target occupation: beta hole 4 empty, alpha particle 5 filled
    occ = t.mo_occ
    assert occ[0].sum() == 6 and occ[1].sum() == 4
    with pytest.raises(ValueError):
        excited.mom_triplet(mf, 5, 6)     # 5 is empty for beta
    with pytest.raises(ValueError):
        excited.mom_triplet(mf, 4, 3)     # 3 is occupied for alpha


@pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')
def test_ziegler_h2o(mf_cache):
    from pyscf.data import nist
    from pycmf.mol import excited
    mf = mf_cache('h2o')
    gs, (rec,) = excited.ziegler(mf, [(4, 5)])
    assert rec['converged'] and not rec['error']
    assert rec['grad'] < 1e-7
    assert abs(rec['spin_square_mix'] - 1) < .02
    assert abs(rec['spin_square_triplet'] - 2) < .01
    assert abs(rec['e_singlet'] - (2 * rec['e_mix'] - rec['e_triplet'])) < 1e-12
    et, es = rec['exc_triplet'] * nist.HARTREE2EV, rec['exc_singlet'] * nist.HARTREE2EV
    assert abs(et - ZIEGLER_3B1) < 2e-3 and abs(es - ZIEGLER_1B1) < 2e-3
    # within 0.2 eV of full CI; the splitting within 0.05 eV
    assert abs(et - FCI_3B1) < .2 and abs(es - FCI_1B1) < .2
    assert abs((es - et) - (FCI_1B1 - FCI_3B1)) < .05
    # the Ms = 0 determinant is the one of noci.make_basis
    from pycmf.mol import noci
    labels, states = noci.make_basis(mf, [(4, 5)], spins=(0,))
    assert abs(states[1].e_tot - rec['e_mix']) < 1e-8
    assert abs(states[0].e_tot - gs.e_tot) < 1e-10


@pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')
def test_ziegler_input(mf_cache):
    from pycmf.mol import excited
    with pytest.raises(ValueError):
        excited.ziegler(mf_cache('oh'), [(4, 5)])
    assert abs(excited.ziegler_singlet(-1., -1.2) - (-.8)) < 1e-15
