'''qcsolver: qubit mapping, A-gate ansatz, estimators and VQE on OBDF.'''

import warnings

import numpy
import pytest

pytest.importorskip('openfermion')
pytest.importorskip('qiskit')
pytest.importorskip('qiskit_aer')

from pyscf import ao2mo, fci, gto, scf  # noqa: E402
from pyscf.fci import cistring  # noqa: E402
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Operator, Statevector  # noqa: E402

import pycmf  # noqa: E402
from pycmf.qcsolver import VQE, ansatz, casci_guided_mapping, mapping  # noqa: E402
from pycmf.qcsolver.estimator import NoisyEstimator, ideal_energy  # noqa: E402


def _random_ham(norb, seed):
    rng = numpy.random.RandomState(seed)
    h1 = rng.randn(norb, norb)
    h1 = h1 + h1.T
    npair = norb * (norb + 1) // 2
    h2 = rng.randn(npair, npair) * .3
    h2 = ao2mo.restore(1, h2 + h2.T, norb)
    return h1, h2


@pytest.fixture(scope='module')
def h2_obdf():
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='6-31g', verbose=0)
    mp = pycmf.OBMP2(scf.RHF(mol).run(conv_tol=1e-12), verbose=0).run()
    ham = pycmf.OBDF(mp, ncas=2, nelecas=2)
    return ham, ham.kernel()


@pytest.mark.parametrize('nelec', [(1, 1), (2, 1), (2, 2)])
def test_qubit_hamiltonian_sector_equals_fci(nelec):
    '''Lowest sector eigenvalue of the JW Hamiltonian = FCI, any ordering.'''
    norb = 3
    h1, h2 = _random_ham(norb, 3)
    e_fci = fci.direct_spin1.kernel(h1, h2, norb, nelec)[0] + 0.7
    orders = [mapping.default_qubit_order(norb)]
    perm = numpy.random.RandomState(1).permutation(2 * norb)
    orders.append([orders[0][p] for p in perm])
    for order in orders:
        H, nq = mapping.qubit_hamiltonian(h1, h2, 0.7, order)
        sec = mapping.sector_indices(nq, nelec, order)
        e = numpy.linalg.eigvalsh(H.to_matrix()[numpy.ix_(sec, sec)])[0]
        assert abs(e - e_fci) < 1e-10
    with pytest.raises(ValueError):
        mapping.qubit_hamiltonian(h1, h2, 0.7, orders[0][:-1])


def test_a_gate_decomposition_and_number_conservation():
    for theta, phi in [(0.3, 0.0), (1.1, 0.7)]:
        qc = QuantumCircuit(2)
        ansatz.add_a_gate(qc, theta, phi, 0, 1)
        u = Operator(qc).reverse_qargs().data
        assert abs(u - ansatz.a_matrix(theta, phi)).max() < 1e-12
    qc = QuantumCircuit(2)
    ansatz.add_a_zero(qc, 0, 1)
    assert abs(Operator(qc).reverse_qargs().data - ansatz.a_matrix(0)).max() < 1e-12
    assert ansatz.hea_circuit(4, [0, 1, 1, 0]).count_ops()['cx'] == 14

    ref = [0, 1, 1, 0, 1, 0]
    qc = ansatz.hea_brick(6, ref, nlayers=2)
    x = numpy.random.RandomState(0).uniform(-3, 3, qc.num_parameters)
    psi = Statevector(qc.assign_parameters(x)).data
    weight = numpy.array([bin(j).count('1') for j in range(64)])
    assert abs(psi[weight != sum(ref)]).max() < 1e-12


def test_extract_excitations_uses_pyscf_string_order():
    '''CI rows follow PySCF cistring order: for 4 orbitals and 2 electrons
    address 2 is orbitals {1, 2}, not itertools' {0, 3}.'''
    ncas, nelec = 4, (2, 2)
    na = cistring.num_strings(ncas, 2)
    ci = numpy.zeros((na, na))
    ci[0, 0] = .9
    ci[2, 0] = .4
    assert cistring.make_strings(range(ncas), 2)[2] == 0b0110
    exc = mapping._extract_excitations(ci, ncas, nelec, threshold=0.01)
    assert len(exc) == 1
    ann, cre, w = exc[0]
    assert ann == [(0, 'a')] and cre == [(2, 'a')] and abs(w - .16) < 1e-12


def test_casci_guided_mapping():
    h1, h2 = _random_ham(3, 5)
    order, info = mapping.casci_guided_mapping(h1, h2, 0., (2, 1), threshold=1e-3,
                                               verbose=False)
    assert sorted(order) == sorted((i, s) for i in range(3) for s in 'ab')
    assert info['optimal_locality'] <= info['default_locality'] + 1e-12
    assert info['n_orderings_searched'] == 720
    e_fci = fci.direct_spin1.kernel(h1, h2, 3, (2, 1))[0]
    assert abs(info['e_casci'] - e_fci) < 1e-10


def test_vqe_ideal_reproduces_obdf_casci(h2_obdf):
    ham, e_ref = h2_obdf
    for kw in ({'ansatz': 'paired'}, {'ansatz': 'brick'}, {'qubit_order': 'casci'}):
        v = VQE(ham, **kw)
        e = v.kernel()
        assert abs(v.e_exact - e_ref) < 1e-10
        assert abs(e - e_ref) < 1e-6
        assert abs(v.e_cas + ham.e_core - e) < 1e-12
    order, _ = casci_guided_mapping(obdf=ham, verbose=False)
    assert abs(VQE(ham, qubit_order=order).kernel() - e_ref) < 1e-6
    with pytest.raises(ValueError):
        VQE(ham, qubit_order='other').kernel()


def test_noisy_estimator_readout_correction(h2_obdf):
    '''Noise-free model = ideal energy; with readout noise only, the analytic
    readout correction recovers the ideal energy exactly (infinite shots).'''
    ham, _ = h2_obdf
    h1, h2, e_core, nelec = mapping.obdf_integrals(ham)
    order = mapping.default_qubit_order(2)
    H, nq = mapping.qubit_hamiltonian(h1, h2, e_core, order)
    qc = ansatz.hea_circuit(nq, mapping.reference_state(nelec, order))
    x = numpy.array([0.3, -0.2, 0.5, 0.1])
    e_ideal = ideal_energy(qc, H, x)
    clean = dict(p_dep_1q=0, p_dep_2q=0, T1=None, p_meas_1_given_0=0,
                 p_meas_0_given_1=0)
    assert abs(NoisyEstimator(qc, H, clean).energy(x) - e_ideal) < 1e-10
    readout = dict(clean, p_meas_1_given_0=0.05, p_meas_0_given_1=0.08)
    est = NoisyEstimator(qc, H, readout)
    e = est.evaluate(x, ('raw', 'readout', 'calibrated'))
    assert abs(e['raw'] - e_ideal) > 1e-3
    assert abs(e['readout'] - e_ideal) < 1e-10
    assert abs(e['calibrated'] - e_ideal) < 1e-10
    # default readout errors are used for the correction when not given
    est = NoisyEstimator(qc, H, dict(p_dep_1q=0, p_dep_2q=0, T1=None))
    assert abs(est.energy(x, 'readout') - e_ideal) < 1e-10
    with pytest.raises(ValueError):
        NoisyEstimator(qc, H, dict(p_dep2q=0))


def test_vqe_rejects_unrestricted_obdf():
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='6-31g', verbose=0)
    mp = pycmf.OBMP2(scf.UHF(mol).run(), verbose=0).run()
    ham = pycmf.OBDF(mp, ncas=2, nelecas=2)
    with pytest.raises(NotImplementedError):
        VQE(ham).kernel()


@pytest.mark.slow
def test_vqe_noisy_runs(h2_obdf):
    ham, e_ref = h2_obdf
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        v = VQE(ham, noise_params={}, mitigation='readout', ansatz='paired', nstarts=2)
        e = v.kernel()
    assert abs(v.e_ideal - e_ref) < 1e-6
    assert e > e_ref
