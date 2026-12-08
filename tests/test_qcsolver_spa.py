'''qcsolver: pair encoding, SPA circuits, Pauli estimator and SPA-OO on OBDF.'''

import numpy
import pytest
import scipy.linalg

pytest.importorskip('openfermion')
pytest.importorskip('qiskit')
pytest.importorskip('qiskit_aer')

from pyscf import ao2mo, fci, gto, scf  # noqa: E402
from pyscf.fci import cistring  # noqa: E402

import pycmf  # noqa: E402
from pycmf.qcsolver import pair, spa  # noqa: E402
from pycmf.qcsolver.estimator import PauliEstimator, fold_cx, ideal_energy  # noqa: E402
from pycmf.qcsolver.mapping import qubit_hamiltonian  # noqa: E402

NO_NOISE = dict(p_dep_1q=0, p_dep_2q=0, T1=None, p_meas_1_given_0=0, p_meas_0_given_1=0)


def _random_ham(norb, seed):
    rng = numpy.random.RandomState(seed)
    h1 = rng.randn(norb, norb)
    h1 = h1 + h1.T
    npair = norb * (norb + 1) // 2
    h2 = rng.randn(npair, npair) * .3
    h2 = ao2mo.restore(1, h2 + h2.T, norb)
    return h1, h2


def _doci_block(h1, h2, norb, npair):
    '''Seniority-zero block of the FCI Hamiltonian in PySCF's determinant basis.'''
    strs = cistring.make_strings(range(norb), npair)
    nelec = (npair, npair)
    h2e = fci.direct_spin1.absorb_h1e(h1, h2, norb, nelec, .5)
    m = numpy.zeros((len(strs),) * 2)
    for k in range(len(strs)):
        v = numpy.zeros((len(strs),) * 2)
        v[k, k] = 1
        m[:, k] = numpy.diag(fci.direct_spin1.contract_2e(h2e, v, norb, nelec))
    return [int(s) for s in strs], m


@pytest.mark.parametrize('norb,npair', [(4, 2), (5, 2), (6, 3)])
def test_pair_hamiltonian_is_seniority_zero_block(norb, npair):
    h1, h2 = _random_ham(norb, 11 + norb)
    idx, m = _doci_block(h1, h2, norb, npair)
    hp = pair.pair_hamiltonian(h1, h2, .7).to_matrix().real
    assert abs(hp[numpy.ix_(idx, idx)] - .7 * numpy.eye(len(idx)) - m).max() < 1e-12
    assert abs(pair.doci_energy(h1, h2, .7, npair) - numpy.linalg.eigvalsh(m)[0] - .7) < 1e-12


def test_rdm_energy_and_jordan_wigner_equivalence():
    h1, h2 = _random_ham(4, 3)
    pairs = [(0, 3), (1, 2)]
    theta = numpy.array([.7, -1.3])
    qc = pair.spa_circuit(4, pairs)
    e_pair = ideal_energy(qc, pair.pair_hamiltonian(h1, h2, .2), theta)
    est = PauliEstimator(qc, pair.pair_observables(4))
    dm1, dm2 = pair.pair_rdms(est.expectations(theta), 4)
    assert abs(pair.energy_from_rdms(h1, h2, .2, dm1, dm2) - e_pair) < 1e-12
    assert abs(numpy.trace(dm1) - 4) < 1e-12
    hjw = qubit_hamiltonian(h1, h2, .2)[0]
    qjw = pair.spa_circuit_jw(4, pairs)
    assert abs(ideal_energy(qjw, hjw, theta) - e_pair) < 1e-12
    assert abs(PauliEstimator(qjw, hjw).energy(theta) - e_pair) < 1e-12
    assert len(est.groups) == 3


def test_orbital_gradient_and_step():
    h1, h2 = _random_ham(4, 5)
    qc = pair.spa_circuit(4, [(0, 2), (1, 3)])
    est = PauliEstimator(qc, pair.pair_observables(4))
    dm1, dm2 = pair.pair_rdms(est.expectations([.4, .9]), 4)
    g = pair.orbital_gradient(h1, h2, dm1, dm2)
    for p in range(4):
        for q in range(p):
            def e(x):
                k = numpy.zeros((4, 4))
                k[p, q], k[q, p] = x, -x
                a1, a2 = pair.rotate_integrals(h1, h2, scipy.linalg.expm(k))
                return pair.energy_from_rdms(a1, a2, 0., dm1, dm2)
            assert abs((e(1e-5) - e(-1e-5)) / 2e-5 - g[p, q]) < 1e-7
    u, e_new = pair.orbital_step(h1, h2, 0., dm1, dm2)
    assert e_new < pair.energy_from_rdms(h1, h2, 0., dm1, dm2)
    a1, a2 = pair.rotate_integrals(h1, h2, u)
    assert abs(pair.energy_from_rdms(a1, a2, 0., dm1, dm2) - e_new) < 1e-12
    assert abs(pair.orbital_gradient(a1, a2, dm1, dm2)).max() < 1e-6
    assert abs(u.T.dot(u) - numpy.eye(4)).max() < 1e-12


def test_estimator_modes_and_folding():
    h1, h2 = _random_ham(4, 7)
    qc = pair.spa_circuit(4, [(0, 3), (1, 2)])
    hp = pair.pair_hamiltonian(h1, h2, 0.)
    x = numpy.array([.5, -.8])
    e = ideal_energy(qc, hp, x)
    est = PauliEstimator(qc, hp, NO_NOISE)
    for mode in ('raw', 'readout', 'zne'):
        assert abs(est.energy(x, mode) - e) < 1e-10
    # readout errors only: the readout correction is exact
    ro = dict(NO_NOISE, p_meas_1_given_0=.03, p_meas_0_given_1=.05)
    est = PauliEstimator(qc, hp, ro)
    assert abs(est.energy(x, 'raw') - e) > 1e-3
    assert abs(est.energy(x, 'readout') - e) < 1e-10
    # CNOT folding: same state without noise, three times the CNOTs
    f3 = fold_cx(qc, 3)
    assert f3.count_ops()['cx'] == 3 * qc.count_ops()['cx']
    assert abs(ideal_energy(f3, hp, x) - e) < 1e-12
    with pytest.raises(ValueError):
        fold_cx(qc, 2)
    # default noise: ZNE reduces the error of the readout-corrected energy
    est = PauliEstimator(qc, hp, {})
    err = {m: abs(est.energy(x, m) - e) for m in ('raw', 'readout', 'zne')}
    assert err['zne'] < err['readout'] < err['raw']


def test_pairing_and_circuit_resources():
    h1, h2 = _random_ham(4, 9)
    pairs, theta0 = pair.spa_pairing(h1, h2, 2)
    assert sorted(i for i, _ in pairs) == [0, 1]
    assert sorted(a for _, a in pairs) == [2, 3]
    assert theta0.shape == (2,)
    pairs_doci, _ = pair.spa_pairing(h1, h2, 2, 'doci')
    assert len(pairs_doci) == 2
    r = spa.circuit_resources(pair.spa_circuit(4, pairs))
    assert (r['nqubits'], r['ncx'], r['depth_2q']) == (4, 2, 1)
    r = spa.circuit_resources(pair.spa_circuit_jw(4, pairs))
    assert (r['nqubits'], r['ncx']) == (8, 6)
    with pytest.raises(ValueError):
        pair.spa_pairing(h1, h2, 3)


@pytest.fixture(scope='module')
def h4():
    mol = gto.M(atom=[('H', (0, 0, i * 3.0)) for i in range(4)], basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    mp = pycmf.OBMP2(mf)
    mp.conv_tol = 1e-9
    mp.max_cycle = 300
    mp.verbose = 0
    mp.kernel()
    return mp


def test_canonical_active_space_is_standard_obdf(h4):
    e_std = pycmf.OBDF(h4, 4, 4).kernel()
    obdf = spa.obdf_active_space(h4, 4, 4, orbitals='canonical')
    assert abs(obdf.kernel() - e_std) < 1e-8


def test_spaoo_h4(h4):
    obdf = spa.obdf_active_space(h4, 4, 4)
    assert obdf.active_info['occupations'][0] < 2
    mc = spa.SPAOO.from_obdf(obdf)
    mc.verbose = 0
    e = mc.kernel()
    e0 = mc.e_exact()
    assert abs(e0 - obdf.kernel()) < 1e-10
    assert mc.converged
    # reference: joint BFGS minimisation over (theta, kappa) with 6 starts
    assert abs((e - e0) * 1e3 - 0.639) < 0.01
    assert abs(mc.doci() - e) < 1e-4
    # plain SPA in the natural orbitals is much worse
    m0 = spa.SPAOO.from_obdf(obdf)
    m0.verbose = 0
    m0.orbital_opt = False
    assert m0.kernel() - e > 5e-3
    # pair and Jordan-Wigner circuits give the same energy at the optimum
    assert abs(mc.energy(encoding='jw') - e) < 1e-10
    assert mc.hamiltonian('jw').num_qubits == 8


@pytest.fixture(scope='module')
def hf_obdf():
    mol = gto.M(atom='H 0 0 0; F 0 0 1.3', basis='6-31g', symmetry='C2v', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    mp = pycmf.OBMP2(mf)
    mp.verbose = 0
    mp.kernel()
    return spa.obdf_active_space(mp, 2, 2, irreps={'A1': (1, 1)})


def test_spaoo_exact_for_one_pair(hf_obdf):
    assert hf_obdf.active_info['irreps'] == ['A1', 'A1']
    mc = spa.SPAOO.from_obdf(hf_obdf)
    mc.verbose = 0
    e = mc.kernel()
    assert abs(e - mc.e_exact()) < 1e-8


def test_noisy_spaoo_one_pair(hf_obdf):
    mc = spa.SPAOO.from_obdf(hf_obdf)
    mc.verbose = 0
    e = mc.kernel()
    err = {}
    for mode in ('raw', 'readout', 'zne'):
        m = spa.SPAOO.from_obdf(hf_obdf)
        m.verbose = 0
        m.noise_params = {}
        m.mode = mode
        m.pairs = mc.pairs
        en = m.kernel(u0=mc.u, theta0=mc.theta)
        err[mode] = en - e
        # the noisy optimum is close to the ideal one: its ideal energy is near e
        ideal = spa.SPAOO(m.h1, m.h2, m.e_core, m.nelec)
        ideal.pairs = m.pairs
        assert ideal.energy(theta=m.theta) - e < 2e-3
    assert 0 < err['zne'] < err['readout'] < err['raw']
    # fixed-angle evaluation agrees with the noisy SPA-OO energy at its own optimum
    assert abs(mc.energy(noise_params={}, mode='raw') - e - err['raw']) < 5e-3
