"""qcsolver.oo_adapt: ADAPT-VQE as CASSCF solver, OBDF at OO orbitals, open shells."""

import pytest

pytest.importorskip('openfermion')
pytest.importorskip('qiskit')

from pyscf import fci, gto, mcscf, scf  # noqa: E402

from pycmf.qcsolver import ADAPTVQE  # noqa: E402
from pycmf.qcsolver import adapt  # noqa: E402
from pycmf.qcsolver.oo_adapt import OOADAPTOBDF, active_integrals, obdf_at_orbitals  # noqa: E402


def _h4(spin=0, r=1.5):
    mol = gto.M(atom=[['H', (0, 0, r * i)] for i in range(4)], basis='6-31g', spin=spin, verbose=0)
    return (scf.ROHF if spin else scf.RHF)(mol).run(conv_tol=1e-12)


def test_oo_adapt_equals_casscf_and_obdf_adapt_exact():
    mf = _h4()
    ref = mcscf.CASSCF(mf, 4, 4)
    ref.verbose = 0
    ref.kernel()
    run = OOADAPTOBDF(mf, 4, 4)
    run.verbose = 0
    run.kernel()
    assert abs(run.e_oo - ref.e_tot) < 1e-6
    assert abs(run.e_obdf - run.e_obdf_exact) < 1e-5
    assert run.oo_n_grad > 0 and run.adapt.n_grad > 0
    # the exact OBDF energy at CASSCF orbitals matches the 'fci' path
    exact = OOADAPTOBDF(mf, 4, 4)
    exact.verbose = 0
    exact.oo_solver = exact.final_solver = 'fci'
    exact.kernel()
    assert abs(exact.e_obdf - run.e_obdf_exact) < 1e-5


def test_sector_to_civec_energy():
    mf = _h4(r=1.2)
    cas = mcscf.CASCI(mf, 4, 4)
    h1, ecore = cas.get_h1eff()
    h2 = cas.get_h2eff()
    av = ADAPTVQE.from_integrals(h1, h2, ecore, (2, 2), verbose=0)
    e = av.kernel()
    ci = adapt.sector_to_civec(av.psi, 4, (2, 2))
    from pyscf import ao2mo

    e_ci = fci.direct_spin1.energy(h1, ao2mo.restore(1, h2, 4), ci, 4, (2, 2)) + ecore
    assert abs(e_ci - e) < 1e-10


def test_high_spin_adapt_reaches_triplet_fci():
    mf = _h4(r=1.2)
    cas = mcscf.CASCI(mf, 4, 4)
    h1, ecore = cas.get_h1eff()
    h2 = cas.get_h2eff()
    av = ADAPTVQE.from_integrals(h1, h2, ecore, (3, 1), conv_tol=1e-6, verbose=0)
    e = av.kernel()
    assert abs(e - av.e_fci) < 1e-7
    assert abs(av.s2 - 2.0) < 1e-8
    with pytest.raises(NotImplementedError):
        ADAPTVQE.from_integrals(h1, h2, ecore, (3, 1), pool='SD', verbose=0).kernel()


def test_triplet_uobdf_common_basis_spin_pure():
    mf = _h4(spin=2)
    mc = mcscf.CASSCF(mf, 4, (3, 1))
    mc.verbose, mc.natorb = 0, True
    mc.kernel()
    ham = obdf_at_orbitals(mf, mc.mo_coeff, 4, (3, 1), mc.ncore)
    h1, h2, ecore, nel = active_integrals(ham, mc.mo_coeff[:, mc.ncore : mc.ncore + 4])
    assert h1.shape == (2, 4, 4)
    # unconstrained exact energy in the common basis = OBDF's own (direct_uhf)
    assert abs(ham.kernel() - fci.direct_uhf.kernel((h1[0], h1[1]), (h2, h2, h2), 4, nel)[0] - ecore) < 1e-8
    av = ADAPTVQE.from_integrals(h1, h2, ecore, nel, screen='symmetry', conv_tol=1e-6, verbose=0)
    e = av.kernel()
    assert abs(av.s2 - 2.0) < 1e-8
    assert av.e_fci - 1e-9 < e < av.e_fci + 2e-3


def test_shot_noise_selection():
    mf = _h4(r=1.2)
    cas = mcscf.CASCI(mf, 4, 4)
    h1, ecore = cas.get_h1eff()
    h2 = cas.get_h2eff()
    exact = ADAPTVQE.from_integrals(h1, h2, ecore, (2, 2), verbose=0)
    exact.kernel()
    # huge shot count = exact selection
    big = ADAPTVQE.from_integrals(h1, h2, ecore, (2, 2), shots=10**14, shot_seed=0, verbose=0)
    big.kernel()
    assert big.op_indices == exact.op_indices
    assert abs(big.e_tot - exact.e_tot) < 1e-9
    assert big.n_shots == big.n_grad * 10**14
    # reproducible with a seed; few shots stop earlier (gradient below the noise)
    runs = []
    for _ in range(2):
        av = ADAPTVQE.from_integrals(h1, h2, ecore, (2, 2), shots=100, shot_seed=3, verbose=0)
        av.kernel()
        runs.append(av)
    assert runs[0].op_indices == runs[1].op_indices
    assert len(runs[0].op_indices) <= len(exact.op_indices)
    assert runs[0].e_est_err > 0


def test_adapt_warm_start_reoptimise_only():
    mf = _h4()
    mc = mcscf.CASCI(mf, 4, 4)
    h1, ecore = mc.get_h1eff()
    h2 = mc.get_h2eff()
    a = ADAPTVQE.from_integrals(h1, h2, ecore, (2, 2), verbose=0, conv_tol=1e-5)
    e = a.kernel()
    assert a.n_fev > 0
    # same ansatz, perturbed amplitudes, no growth: back to the same energy, no gradients
    b = ADAPTVQE.from_integrals(
        h1, h2, ecore, (2, 2), verbose=0, init_ops=a.op_indices, init_theta=a.theta * 0.8, grow=False
    )
    assert abs(b.kernel() - e) < 1e-8
    assert b.n_grad == 0 and b.converged is None and b.op_indices == a.op_indices
    # warm start with growth: nothing left to add
    c = ADAPTVQE.from_integrals(
        h1, h2, ecore, (2, 2), verbose=0, conv_tol=1e-5, init_ops=a.op_indices, init_theta=a.theta
    )
    assert abs(c.kernel() - e) < 1e-8 and len(c.op_indices) == len(a.op_indices)


@pytest.mark.parametrize('lazy', [None, 1e-5])
def test_oo_adapt_warm_relax_matches_original(lazy):
    mf = _h4()
    ref = OOADAPTOBDF(mf, 4, 4)
    ref.verbose = 0
    ref.screen = None
    ref.kernel()
    run = OOADAPTOBDF(mf, 4, 4)
    run.verbose = 0
    run.start, run.oo_warm, run.oo_lazy_tol, run.oo_screen = 'obmp2_no', True, lazy, 'symmetry'
    run.final_solver = 'relax'
    run.kernel()
    assert abs(run.e_oo - ref.e_oo) < 1e-5
    assert abs(run.e_obdf_exact - ref.e_obdf_exact) < 1e-5
    assert abs(run.e_obdf - run.e_obdf_exact) < 1e-4
    assert run.n_grad == 0
    assert run.oo_n_grad < ref.oo_n_grad + ref.adapt.n_grad


def test_oo_check_agrees_with_casscf():
    mf = _h4()
    run = OOADAPTOBDF(mf, 4, 4)
    run.verbose = 0
    run.oo_check = True
    run.final_solver = 'fci'
    run.kernel()
    assert run.oo_converged
    assert abs(run.e_oo - run.e_casscf) < 1e-6
