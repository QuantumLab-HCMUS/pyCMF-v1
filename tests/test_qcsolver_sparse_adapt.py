"""Sparse-wavefunction ADAPT-VQE against PySCF FCI and the state-vector ADAPT code
(H2O/6-31G stretched, CAS(6e,6o))."""

import numpy as np
import pytest

pytest.importorskip('numba')
pytest.importorskip('openfermion')
from pyscf import ao2mo, fci, gto, mcscf, scf  # noqa: E402
from pyscf.fci import cistring  # noqa: E402

from pycmf.qcsolver import adapt as sv  # noqa: E402
from pycmf.qcsolver.sparse_adapt import FastADAPT, SpaceADAPT, SparseADAPT, T2SparseADAPT  # noqa: E402
from pycmf.qcsolver.sparse_adapt import core as sc  # noqa: E402

NORB, NELEC = 6, (3, 3)


@pytest.fixture(scope='module')
def system():
    mol = gto.M(atom='O 0 0 0; H 0 -1.2 0.9; H 0 1.2 0.9', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    mc = mcscf.CASCI(mf, NORB, 6)
    h1, ecore = mc.get_h1eff()
    eri = ao2mo.restore(1, mc.get_h2eff(), NORB)
    return mol, mf, h1, eri, ecore


@pytest.fixture(scope='module')
def obdf(system):
    import pycmf
    from pycmf.qcsolver.mapping import obdf_integrals

    mp = pycmf.OBMP2(system[1], verbose=0)
    mp.kernel()
    ham = pycmf.OBDF(mp, ncas=NORB, nelecas=6)
    ham.verbose = 0
    h1, h2, ec, _ = obdf_integrals(ham)
    t2op = sv.t2_operator(sv.obmp2_active_t2(ham), NELEC[0])
    return h1, h2, ec, t2op


def full_space():
    s = cistring.make_strings(range(NORB), NELEC[0])
    return np.array(sorted(int(a) | (int(b) << sc.SHIFT) for a in s for b in s), np.int64)


def test_hamiltonian_kernel_matches_fci(system):
    _, _, h1, eri, _ = system
    e, ci = fci.direct_spin1.FCI().kernel(h1, eri, NORB, NELEC)
    s = cistring.make_strings(range(NORB), NELEC[0])
    k = np.array([int(a) | (int(b) << sc.SHIFT) for a in s for b in s], np.int64)
    c = ci.ravel().copy()
    assert abs(float(c @ sc.sigma_target(k, c, k, h1, eri, NORB, *NELEC)) - e) < 1e-11


def test_energy_gradients_match_statevector(system):
    _, _, h1, eri, ecore = system
    fops, sec, gens, _ = sv.pool_matrices('GSD', NORB, NELEC)
    hmat = sv.sector_hamiltonian(h1, eri, sec)
    ref = np.zeros(len(sec))
    ref[np.searchsorted(sec, sv.reference_index(NORB, NELEC))] = 1.0
    rng = np.random.default_rng(1)
    ops = list(rng.choice(len(fops), 8, replace=False))
    theta = rng.normal(scale=0.3, size=8)
    e_sv, g_sv = sv.energy_and_gradient(theta[::-1], [gens[i] for i in ops[::-1]], hmat, ref)
    spa = SparseADAPT(h1, eri, ecore, NORB, NELEC, fops, trunc=0.0)
    spa.ops = ops
    e_s, g_s = spa.energy_and_gradient(theta)
    assert abs(e_s - e_sv - ecore) < 1e-11
    assert np.abs(g_s - g_sv[::-1]).max() < 1e-11
    k, c = spa.state(theta)
    gp = spa.pool_gradients(k, c, np.arange(len(fops)))
    psi = sv.prepare_state([gens[i] for i in ops[::-1]], theta[::-1], ref)
    gp_sv = np.array([2 * hmat.dot(psi).dot(g.dot(psi)) for g in gens])
    assert np.abs(gp - gp_sv).max() < 1e-10


def test_t2_screen_importance_matches_statevector(obdf):
    from scipy.sparse.linalg import expm_multiply

    h1, h2, ec, t2op = obdf
    fops, sec, gens, _ = sv.pool_matrices('GSD', NORB, NELEC)
    ref = np.zeros(len(sec))
    ref[np.searchsorted(sec, sv.reference_index(NORB, NELEC))] = 1.0
    st = expm_multiply(sv.sector_operator(t2op, NORB, sec), ref)
    st /= np.linalg.norm(st)
    imp_sv = sv.obdf_importance(gens, sv.sector_hamiltonian(h1, h2, sec), st)
    imp_sp = SparseADAPT(h1, h2, ec, NORB, NELEC, fops, trunc=0.0).set_t2_screen(t2op, frac=0.3)
    assert np.abs(imp_sp - imp_sv).max() < 1e-10


def test_projected_space_equals_plain_adapt_on_full_space(obdf):
    h1, h2, ec, t2op = obdf
    fops = sv.singlet_gsd_pool(NORB)
    rng = np.random.default_rng(3)
    ops = list(rng.choice(len(fops), 6, replace=False))
    theta = rng.normal(scale=0.3, size=6)
    ref = SparseADAPT(h1, h2, ec, NORB, NELEC, fops, trunc=0.0)
    ref.ops = ops
    e0, g0 = ref.energy_and_gradient(theta)
    t = T2SparseADAPT(h1, h2, ec, NORB, NELEC, fops)
    t.set_t2_space(t2op, eta=1e-3)
    t.V = full_space()
    t.ops = ops
    e1, g1 = t.energy_and_gradient(theta)
    assert abs(e1 - e0) < 1e-12 and np.abs(g1 - g0).max() < 1e-12


def test_restricted_space_gradient_finite_difference(obdf):
    h1, h2, ec, t2op = obdf
    fops = sv.singlet_gsd_pool(NORB)
    rng = np.random.default_rng(3)
    t = T2SparseADAPT(h1, h2, ec, NORB, NELEC, fops)
    t.set_t2_space(t2op, eta=2e-3)
    t.ops = list(rng.choice(len(fops), 6, replace=False))
    theta = rng.normal(scale=0.3, size=6)
    _, g = t.energy_and_gradient(theta)
    fd = np.array(
        [
            (t.energy_and_gradient(theta + d)[0] - t.energy_and_gradient(theta - d)[0]) / 2e-6
            for d in np.eye(6) * 1e-6
        ]
    )
    assert np.abs(g - fd).max() < 1e-7


def test_space_adapt_t2_hb_and_fast_adapt(obdf):
    h1, h2, ec, t2op = obdf
    e_ex = fci.direct_spin1.FCI().kernel(h1, h2, NORB, NELEC)[0] + ec
    fops = sv.singlet_gsd_pool(NORB)
    a = SpaceADAPT(h1, h2, ec, NORB, NELEC, fops)
    a.set_space('t2', ('t2', 'proj', 'hb'), t2_fop=t2op, eta=1e-4, eps_hb=3e-4)
    e_a = a.kernel(max_ops=60, gtol=1e-4, verbose=False)
    assert e_a - e_ex > -1e-10 and e_a - e_ex < 5e-5  # variational and close
    b = FastADAPT(h1, h2, ec, NORB, NELEC, fops)  # no new option: identical path
    b.set_space('t2', ('t2', 'proj', 'hb'), t2_fop=t2op, eta=1e-4, eps_hb=3e-4)
    e_b = b.kernel(max_ops=60, gtol=1e-4, verbose=False)
    assert abs(e_b - e_a) < 1e-10 and b.ops == a.ops
    c = FastADAPT(h1, h2, ec, NORB, NELEC, fops)  # screen + local optimisation + nadd
    c.set_space('t2', ('t2', 'proj', 'hb'), t2_fop=t2op, eta=1e-4, eps_hb=3e-4)
    c.set_screen_V(frac=0.1, sweep=10)
    e_c = c.kernel(max_ops=80, gtol=1e-4, verbose=False, nlocal=10, full_every=10, nadd=3)
    assert c.converged and e_c - e_ex > -1e-10 and e_c - e_ex < 5e-5
