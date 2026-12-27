"""qcsolver.adapt: pools, sector matrices, H_kk selection and ADAPT-VQE on OBDF."""

from math import comb

import numpy
import pytest

pytest.importorskip('openfermion')
pytest.importorskip('qiskit')

import openfermion  # noqa: E402
from pyscf import ao2mo, fci, gto, scf  # noqa: E402
from scipy.sparse.linalg import expm_multiply  # noqa: E402

import pycmf  # noqa: E402
from pycmf.qcsolver import ADAPTVQE  # noqa: E402
from pycmf.qcsolver import adapt  # noqa: E402


def _random_ham(norb, seed):
    rng = numpy.random.RandomState(seed)
    h1 = rng.randn(norb, norb)
    h1 = h1 + h1.T
    npair = norb * (norb + 1) // 2
    h2 = rng.randn(npair, npair) * 0.3
    return h1, ao2mo.restore(1, h2 + h2.T, norb)


def _random_state(n, seed):
    v = numpy.random.RandomState(seed).randn(n)
    return v / numpy.linalg.norm(v)


@pytest.fixture(scope='module')
def h4_obdf():
    mol = gto.M(atom=[['H', (0, 0, 0.9 * i)] for i in range(4)], basis='6-31g', verbose=0)
    mp = pycmf.OBMP2(scf.RHF(mol).run(conv_tol=1e-12), verbose=0).run()
    ham = pycmf.OBDF(mp, ncas=4, nelecas=4)
    return ham, ham.kernel()


@pytest.mark.parametrize('nelec', [(1, 1), (2, 1), (2, 2)])
def test_sector_hamiltonian_equals_fci(nelec):
    norb = 4
    h1, h2 = _random_ham(norb, 5)
    sec = adapt.sector_basis(norb, nelec)
    assert sec.size == comb(norb, nelec[0]) * comb(norb, nelec[1])
    hmat = adapt.sector_hamiltonian(h1, h2, sec)
    assert abs(hmat - hmat.T).max() < 1e-12
    e_fci = fci.direct_spin1.kernel(h1, h2, norb, nelec)[0]
    assert abs(numpy.linalg.eigvalsh(hmat.toarray())[0] - e_fci) < 1e-10

    occ = [2 * i for i in range(nelec[0])] + [2 * i + 1 for i in range(nelec[1])]
    ket = openfermion.jw_configuration_state(occ, 2 * norb)
    assert numpy.argmax(abs(ket)) == adapt.reference_index(norb, nelec)
    assert adapt.reference_index(norb, nelec) in sec


def test_active_fock_reproduces_reference_energy():
    norb, nocc = 4, 2
    h1, h2 = _random_ham(norb, 2)
    f = adapt.active_fock(h1, h2, nocc)
    e_ref = sum(h1[i, i] + f[i, i] for i in range(nocc))
    sec = adapt.sector_basis(norb, (nocc, nocc))
    hmat = adapt.sector_hamiltonian(h1, h2, sec)
    k = numpy.searchsorted(sec, adapt.reference_index(norb, (nocc, nocc)))
    assert abs(hmat[k, k] - e_ref) < 1e-10


@pytest.mark.parametrize('kind', ['SD', 'GSD'])
def test_pools_are_normalised_antihermitian_singlets(kind):
    norb, nocc = 4, 2
    ops = adapt.singlet_sd_pool(norb, nocc) if kind == 'SD' else adapt.singlet_gsd_pool(norb)
    if kind == 'SD':
        nvir = norb - nocc
        npo, npv = nocc * (nocc + 1) // 2, nvir * (nvir + 1) // 2
        assert len(ops) == nocc * nvir + npo * npv + comb(nocc, 2) * comb(nvir, 2)
    nq = 2 * norb
    sec = adapt.sector_basis(norb, (nocc, nocc))
    outside = numpy.setdiff1d(numpy.arange(1 << nq), sec)
    s2 = adapt.sector_operator(openfermion.s_squared_operator(norb), norb, sec).toarray()
    for op in ops:
        assert abs(sum(c * c for c in op.terms.values()) - 1) < 1e-12
        assert (
            openfermion.normal_ordered(op + openfermion.hermitian_conjugated(op))
            == openfermion.FermionOperator()
        )
        leak = openfermion.get_sparse_operator(op, n_qubits=nq).tocsr()[outside][:, sec]
        assert leak.nnz == 0 or abs(leak).max() < 1e-14
        a = adapt.sector_operator(op, norb, sec).toarray()
        assert abs(a + a.T).max() < 1e-12
        assert abs(s2.dot(a) - a.dot(s2)).max() < 1e-12


def test_energy_gradient_matches_finite_difference():
    norb, nelec = 4, (2, 2)
    h1, h2 = _random_ham(norb, 7)
    sec = adapt.sector_basis(norb, nelec)
    hmat = adapt.sector_hamiltonian(h1, h2, sec)
    ops = adapt.singlet_gsd_pool(norb)
    gens = [adapt.sector_operator(ops[i], norb, sec) for i in (3, 11, 20, 0)]
    ref = numpy.zeros(sec.size)
    ref[numpy.searchsorted(sec, adapt.reference_index(norb, nelec))] = 1
    theta = numpy.array([0.3, -0.2, 0.5, 0.1])
    e, g = adapt.energy_and_gradient(theta, gens, hmat, ref)
    psi = adapt.prepare_state(gens, theta, ref)
    assert abs(e - psi.dot(hmat.dot(psi))) < 1e-12
    h = 1e-5
    for k in range(theta.size):
        tp, tm = theta.copy(), theta.copy()
        tp[k] += h
        tm[k] -= h
        fd = (
            adapt.energy_and_gradient(tp, gens, hmat, ref)[0]
            - adapt.energy_and_gradient(tm, gens, hmat, ref)[0]
        ) / (2 * h)
        assert abs(fd - g[k]) < 1e-8


def test_operator_quantities_are_line_derivatives():
    """g and H_kk are the first and second derivatives of E(t) along exp(t A)."""
    norb, nelec = 4, (2, 2)
    h1, h2 = _random_ham(norb, 9)
    sec = adapt.sector_basis(norb, nelec)
    hmat = adapt.sector_hamiltonian(h1, h2, sec)
    psi = _random_state(sec.size, 1)
    sig = hmat.dot(psi)
    for op in adapt.singlet_gsd_pool(norb)[::7]:
        a = adapt.sector_operator(op, norb, sec)
        g, n, hkk = adapt.operator_quantities(a, psi, sig, hmat)

        def e(t):
            v = expm_multiply(t * a, psi)
            return v.dot(hmat.dot(v))

        h = 1e-4
        assert abs((e(h) - e(-h)) / (2 * h) - g) < 1e-7
        assert abs((e(h) - 2 * e(0) + e(-h)) / h**2 - hkk) < 1e-5
        assert abs(n - a.dot(psi).dot(a.dot(psi))) < 1e-12


def test_two_level_model_is_exact_for_h2():
    """Minimal-basis H2: HF and the double excitation span the singlet space,
    so the two-level lowering of the pair double is E_FCI - E_HF."""
    mol = gto.M(atom='H 0 0 0; H 0 0 0.8', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    c = mf.mo_coeff
    h1 = c.T.dot(mf.get_hcore()).dot(c)
    h2 = ao2mo.restore(1, ao2mo.kernel(mol, c), 2)
    sec = adapt.sector_basis(2, (1, 1))
    hmat = adapt.sector_hamiltonian(h1, h2, sec)
    ref = numpy.zeros(sec.size)
    ref[numpy.searchsorted(sec, adapt.reference_index(2, (1, 1)))] = 1
    e_hf = ref.dot(hmat.dot(ref))
    e_fci = fci.direct_spin1.kernel(h1, h2, 2, (1, 1))[0]
    ops = adapt.singlet_sd_pool(2, 1)
    a = adapt.sector_operator(ops[1], 2, sec)
    de, theta = adapt.two_level(*adapt.operator_quantities(a, ref, hmat.dot(ref), hmat))
    assert abs(e_hf + de - e_fci) < 1e-10
    e = adapt.energy_and_gradient(numpy.array([theta]), [a], hmat, ref)[0]
    assert abs(e - e_fci) < 1e-10

    av = ADAPTVQE.from_integrals(h1, h2, 0.0, (1, 1), pool='SD', select='exact', verbose=0)
    assert abs(av.kernel() - e_fci) < 1e-9
    assert len(av.op_indices) == 1 and av.history[0]['nit'] <= 2


def test_adapt_grad_gsd_reaches_obdf_fci(h4_obdf):
    ham, e_obdf = h4_obdf
    av = ADAPTVQE(ham, pool='GSD', select='grad', conv_tol=1e-5)
    e = av.kernel()
    assert av.converged
    assert abs(av.e_fci - e_obdf) < 1e-9
    assert abs(e - e_obdf) < 1e-6
    assert abs(av.s2) < 1e-8
    assert len(av.theta) == len(av.op_indices) == len(av.history)
    gens = [adapt.sector_operator(av.pool_ops[i], 4, adapt.sector_basis(4, (2, 2))) for i in av.op_indices]
    sec = adapt.sector_basis(4, (2, 2))
    hmat = adapt.sector_hamiltonian(*adapt.obdf_integrals(ham)[:2], sec)
    ref = numpy.zeros(sec.size)
    ref[numpy.searchsorted(sec, adapt.reference_index(4, (2, 2)))] = 1
    # theta is aligned with op_indices; the first-added operator acts first
    psi = adapt.prepare_state(gens[::-1], av.theta[::-1], ref)
    assert abs(psi.dot(hmat.dot(psi)) + ham.e_core - e) < 1e-10


@pytest.mark.parametrize('select,pool', [('fock', 'SD'), ('exact', 'SD'), ('proj1', 'GSD'), ('grad', 'SD')])
def test_selection_modes_converge(h4_obdf, select, pool):
    ham, e_obdf = h4_obdf
    av = ADAPTVQE(ham, pool=pool, select=select, diagnose=True)
    e = av.kernel()
    assert av.converged and av.grad_norm < av.conv_tol
    assert -1e-9 < e - e_obdf < 2e-3
    assert all(-1 <= d['rho_grad'] <= 1 for d in av.diag)
    if select == 'exact':
        assert all(d['chosen'] == d['best_exact'] for d in av.diag)


def test_fock_scores_use_orbital_energy_gaps(h4_obdf):
    ham, _ = h4_obdf
    h1, h2, _, nelec = adapt.obdf_integrals(ham)
    eps = numpy.repeat(numpy.diag(adapt.active_fock(h1, h2, nelec[0])), 2)
    ops = adapt.singlet_sd_pool(4, 2)
    single = ops[0]  # 0 -> 2 single excitation
    assert abs(adapt.fock_delta(single, eps) - (eps[4] - eps[0])) < 1e-12
    double = ops[4]  # (0,0) -> (2,2) pair double
    assert abs(adapt.fock_delta(double, eps) - 2 * (eps[4] - eps[0])) < 1e-12
    av = ADAPTVQE(ham, pool='SD', select='fock', orbital_energies='obmp2', max_cycle=3)
    av.kernel()
    assert len(av.op_indices) == 3 and not av.converged


def test_input_validation(h4_obdf):
    ham, _ = h4_obdf
    with pytest.raises(ValueError):
        ADAPTVQE(ham, pool='GSD', select='fock').kernel()
    with pytest.raises(ValueError):
        ADAPTVQE(ham, select='hkk').kernel()
    h1, h2 = _random_ham(3, 1)
    with pytest.raises(ValueError):
        ADAPTVQE.from_integrals(
            h1, h2, 0.0, (1, 1), pool='SD', select='fock', orbital_energies='obmp2'
        ).kernel()
    # high-spin open shells: GSD pool with gradient selection only
    with pytest.raises(NotImplementedError):
        ADAPTVQE.from_integrals(h1, h2, 0.0, (2, 1), pool='SD').kernel()
    with pytest.raises(ValueError):
        ADAPTVQE.from_integrals(h1, h2, 0.0, (1, 2)).kernel()


def test_t2_operator_gives_mp2_energy():
    """<HF|H T2|HF> with canonical MP2 amplitudes is the MP2 energy: checks the
    opposite- and same-spin parts (signs and factors) of t2_operator."""
    from pyscf import mp

    mol = gto.M(atom=[['H', (0, 0, 0.8 * i)] for i in range(4)], basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    pt = mp.MP2(mf).run()
    norb, nocc = mf.mo_coeff.shape[1], mol.nelectron // 2
    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    h2 = ao2mo.restore(1, ao2mo.full(mol, mf.mo_coeff), norb)
    sec = adapt.sector_basis(norb, (nocc, nocc))
    hmat = adapt.sector_hamiltonian(h1, h2, sec)
    ref = numpy.zeros(sec.size)
    ref[numpy.searchsorted(sec, adapt.reference_index(norb, (nocc, nocc)))] = 1
    t2 = pt.t2.transpose(0, 2, 1, 3)  # t[i,a,j,b]
    tv = adapt.sector_operator(adapt.t2_operator(t2, nocc), norb, sec).dot(ref)
    assert abs(ref.dot(tv)) < 1e-14
    assert abs(ref.dot(hmat.dot(tv)) - pt.e_corr) < 1e-10


def test_symmetry_mask_excludes_only_vanishing_gradients(h4_obdf):
    ham, _ = h4_obdf
    h1, h2, _, nelec = adapt.obdf_integrals(ham)
    sec = adapt.sector_basis(4, nelec)
    hmat = adapt.sector_hamiltonian(h1, h2, sec)
    ref = numpy.zeros(sec.size)
    ref[numpy.searchsorted(sec, adapt.reference_index(4, nelec))] = 1
    gens = [adapt.sector_operator(op, 4, sec) for op in adapt.singlet_gsd_pool(4)]
    mask = adapt.symmetry_mask(gens, hmat, ref)
    assert 0 < mask.sum() < len(gens)
    psi = numpy.linalg.eigh(hmat.toarray())[1][:, 0]
    for p in (psi, expm_multiply(0.3 * gens[int(numpy.flatnonzero(mask)[0])], ref)):
        hp = hmat.dot(p)
        g = numpy.array([2.0 * hp.dot(a.dot(p)) for a in gens])
        assert abs(g[~mask]).max() < 1e-10


@pytest.mark.parametrize('screen,sweep', [('symmetry', None), ('obdf', None), ('obdf', 3)])
def test_screened_adapt_keeps_energy_with_fewer_gradients(h4_obdf, screen, sweep):
    ham, e_obdf = h4_obdf
    ref = ADAPTVQE(ham, pool='GSD', conv_tol=1e-5)
    ref.kernel()
    av = ADAPTVQE(ham, pool='GSD', conv_tol=1e-5, screen=screen, screen_frac=0.3, screen_sweep=sweep)
    e = av.kernel()
    assert av.converged and abs(e - e_obdf) < 1e-6
    # the final (convergence) check is counted in n_grad but not in the history
    assert av.n_grad > sum(h['n_grad'] for h in av.history)
    assert av.n_grad < ref.n_grad
    if screen == 'symmetry':
        assert av.op_indices == ref.op_indices
    with pytest.raises(ValueError):
        ADAPTVQE(ham, select='exact', screen=screen).kernel()
    if sweep is not None:
        # every sweep-th step measures the whole allowed pool
        nall = max(h['n_grad'] for h in av.history)
        assert all(h['n_grad'] == nall for h in av.history[sweep - 1 :: sweep])
        with pytest.raises(ValueError):
            ADAPTVQE(ham, screen='obdf', screen_sweep=0).kernel()


def test_obdf_screen_state_from_amplitudes(h4_obdf):
    ham, _ = h4_obdf
    t2 = adapt.obmp2_active_t2(ham)
    assert t2.shape == (2, 2, 2, 2) and abs(t2).max() > 1e-3
    a = ADAPTVQE(ham, pool='GSD', screen='obdf', max_cycle=4)
    a.kernel()
    h1, h2, e_core, nelec = adapt.obdf_integrals(ham)
    b = ADAPTVQE.from_integrals(
        h1, h2, e_core, nelec, pool='GSD', screen='obdf', screen_state=t2, max_cycle=4
    )
    b.kernel()
    assert a.op_indices == b.op_indices and a.n_grad == b.n_grad
    with pytest.raises(ValueError):
        ADAPTVQE.from_integrals(h1, h2, e_core, nelec, screen='obdf').kernel()


@pytest.mark.slow
def test_h6_regression_against_legacy_code():
    """H6/6-31G, r = 1.0 A, OBDF(6o, 6e): the legacy ADAPT_VQE scripts give
    E = -3.3086488066 (fock, SD pool, hot start) with an OBDF-FCI of
    -3.3089228322; the residual 6e-9 Ha is the OBMP2 convergence of that run."""
    mol = gto.M(atom=[['H', (0, 0, i * 1.0)] for i in range(6)], basis='6-31g', verbose=0)
    mp = pycmf.OBMP2(scf.RHF(mol).run(conv_tol=1e-12), verbose=0).run()
    ham = pycmf.OBDF(mp, ncas=6, nelecas=6)
    av = ADAPTVQE(ham, pool='SD', select='fock')
    e = av.kernel()
    assert abs(av.e_fci - -3.3089228322028079) < 2e-8
    assert abs(e - -3.3086488066407544) < 2e-8
    assert len(av.op_indices) == 29


def test_point_group_mask_matches_krylov_mask():
    # H2O (C2v): canonical orbitals are symmetry adapted
    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='sto-3g', verbose=0)
    mp = pycmf.OBMP2(scf.RHF(mol).run(conv_tol=1e-12), verbose=0).run()
    ham = pycmf.OBDF(mp, ncas=5, nelecas=6)
    orbsym = adapt.obdf_active_orbsym(ham)
    h1, h2, _, nelec = adapt.obdf_integrals(ham)
    norb = h1.shape[0]
    fops = adapt.singlet_gsd_pool(norb)
    sec = adapt.sector_basis(norb, nelec)
    hmat = adapt.sector_hamiltonian(h1, h2, sec)
    gens = [adapt.sector_operator(op, norb, sec) for op in fops]
    ref = numpy.zeros(sec.size)
    ref[numpy.searchsorted(sec, adapt.reference_index(norb, nelec))] = 1.0
    pg = adapt.point_group_mask(fops, orbsym)
    assert 0 < pg.sum() < len(fops)
    assert (pg == adapt.symmetry_mask(gens, hmat, ref)).all()
    a = ADAPTVQE(ham, screen='symmetry', max_cycle=6)
    a.kernel()
    b = ADAPTVQE(ham, screen='symmetry', orbsym='auto', max_cycle=6)
    b.kernel()
    assert a.op_indices == b.op_indices and a.n_grad == b.n_grad


@pytest.fixture(scope='module')
def n2_obdf():
    # OBMP2 mixes the degenerate pi orbitals of N2: the raw labels fail
    mol = gto.M(atom='N 0 0 0; N 0 0 1.1', basis='sto-3g', verbose=0)
    mp = pycmf.OBMP2(scf.RHF(mol).run(conv_tol=1e-12), verbose=0).run()
    return pycmf.OBDF(mp, ncas=6, nelecas=6)


def test_rotate_sector_state_matches_fci_in_rotated_orbitals():
    norb, nelec = 4, (2, 2)
    h1, h2 = _random_ham(norb, 3)
    u = numpy.linalg.qr(numpy.random.RandomState(4).randn(norb, norb))[0]
    sec = adapt.sector_basis(norb, nelec)
    e0, v0 = numpy.linalg.eigh(adapt.sector_hamiltonian(h1, h2, sec).toarray())
    h1r = u.T @ h1 @ u
    h2r = numpy.einsum('pqrs,pi,qj,rk,sl->ijkl', h2, u, u, u, u)
    e1, v1 = numpy.linalg.eigh(adapt.sector_hamiltonian(h1r, h2r, sec).toarray())
    assert numpy.allclose(e0, e1)
    w = adapt.rotate_sector_state(v0[:, 0], u, norb, nelec, sec)
    assert abs(abs(w.dot(v1[:, 0])) - 1) < 1e-10


@pytest.mark.parametrize('orbitals', ['sym', 'nosym'])
def test_symmetry_adapted_orbitals_give_point_group_mask(n2_obdf, orbitals):
    with pytest.raises(ValueError):
        adapt.obdf_active_orbsym(n2_obdf)
    u, orbsym, occ = adapt.active_orbital_rotation(n2_obdf, orbitals)
    assert numpy.allclose(u.T @ u, numpy.eye(6))
    assert (occ is None) == (orbitals == 'sym')
    if occ is not None:
        # decreasing; the active trace is not exactly 6 (correlation with the
        # inactive orbitals)
        assert (numpy.diff(occ) <= 1e-12).all() and abs(occ.sum() - 6) < 0.05
        assert ((occ > 0) & (occ < 2)).all()
    else:  # 'sym' only mixes occupied with occupied, virtual with virtual
        assert numpy.allclose(u[:3, 3:], 0) and numpy.allclose(u[3:, :3], 0)
    h1, h2, _, nelec = adapt.obdf_integrals(n2_obdf)
    h1 = u.T @ h1 @ u
    h2 = numpy.einsum('pqrs,pi,qj,rk,sl->ijkl', h2, u, u, u, u)
    fops = adapt.singlet_gsd_pool(6)
    sec = adapt.sector_basis(6, nelec)
    hmat = adapt.sector_hamiltonian(h1, h2, sec)
    gens = [adapt.sector_operator(op, 6, sec) for op in fops]
    ref = numpy.zeros(sec.size)
    ref[numpy.searchsorted(sec, adapt.reference_index(6, nelec))] = 1.0
    pg = adapt.point_group_mask(fops, orbsym)
    assert 0 < pg.sum() < len(fops)
    assert (pg == adapt.symmetry_mask(gens, hmat, ref)).all()


def test_adapt_in_natural_orbitals(n2_obdf):
    base = ADAPTVQE(n2_obdf, screen='symmetry')
    base.verbose = 0
    base.kernel()
    av = ADAPTVQE(n2_obdf, orbitals='nosym', screen='obdf', orbsym='auto', screen_frac=0.2, screen_sweep=5)
    av.verbose = 0
    av.kernel()
    assert av.converged and abs(av.e_fci - base.e_fci) < 1e-9
    assert abs(av.e_tot - av.e_fci) < 1e-5
    assert len(av.op_indices) <= len(base.op_indices)
    assert av.n_grad < base.n_grad
    assert av.mo_rotation is not None and av.no_occ is not None
    with pytest.raises(ValueError):
        ADAPTVQE(n2_obdf, orbitals='nosym', orbital_energies='obmp2').check_sanity()
    with pytest.raises(ValueError):
        ADAPTVQE(n2_obdf, orbitals='bad').check_sanity()


def test_expmv_matches_expm_multiply():
    norb, nelec = 4, (2, 2)
    sec = adapt.sector_basis(norb, nelec)
    rng = numpy.random.default_rng(3)
    v = rng.normal(size=sec.size)
    v /= numpy.linalg.norm(v)
    for op in adapt.singlet_gsd_pool(norb)[::11]:
        a = adapt.sector_operator(op, norb, sec)
        for t in (0.0, 1e-3, -0.37, 2.5):
            ref = expm_multiply(t * a, v)
            assert numpy.abs(adapt.expmv(a, t, v) - ref).max() < 1e-13


def test_pool_matrices_cached_and_stacked():
    norb, nelec = 4, (2, 2)
    fops, sec, gens, stack = adapt.pool_matrices('GSD', norb, nelec)
    assert adapt.pool_matrices('GSD', norb, nelec)[2] is gens
    assert stack.shape == (len(gens) * sec.size, sec.size)
    rng = numpy.random.default_rng(5)
    psi = rng.normal(size=sec.size)
    ref = numpy.array([g.dot(psi) for g in gens])
    assert numpy.abs(stack.dot(psi).reshape(len(gens), sec.size) - ref).max() < 1e-14
