"""Permanent (state) dipoles of NOCI roots: mu_k = Tr(D_k mu), with D_k built from the
nonorthogonal transition densities of all basis pairs.

Exact check: for HeH+ in 6-31G (2 electrons, 4 orbitals) 16 random nonorthogonal determinants
span the whole FCI space (1 alpha x 1 beta orbital), so NOCI over them must reproduce every FCI
energy and every FCI permanent dipole (polar, nondegenerate states).
"""

import numpy as np
from pyscf import ao2mo, fci, gto, scf
from scipy.linalg import expm

from pycmf.mol.noci_pt import fci_check, models, wick_pair


def _random_orbitals(c, rng, amp=1.0):
    k = rng.standard_normal((c.shape[1], c.shape[1])) * amp
    return c @ expm(k - k.T)


def test_noci_spanning_fci_space_reproduces_fci_state_dipoles():
    mol = gto.M(atom='He 0 0 0; H 0 0 1.4', basis='6-31g', charge=1, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    c = mf.mo_coeff
    norb, nelec = c.shape[1], mol.nelec
    rng = np.random.default_rng(11)
    ndet = norb**2
    states = [
        fci_check.random_state(
            mol, f'd{k}', [_random_orbitals(c, rng), _random_orbitals(c, rng)], list(nelec), rng
        )
        for k in range(ndet)
    ]
    sys_ = wick_pair.System(mol)
    S = np.zeros((ndet, ndet))
    H = np.zeros_like(S)
    M = np.zeros((3, ndet, ndet))
    for i in range(ndet):
        for j in range(i, ndet):
            el = wick_pair.pair_elements(sys_, states[i], states[j], ('PP',))
            S[i, j] = S[j, i] = el[('S', 'PP')]
            H[i, j] = H[j, i] = el[('H', 'PP')]
            M[:, i, j] = M[:, j, i] = el[('M', 'PP')]
    assert np.linalg.eigvalsh(S).min() > 1e-8  # the 16 determinants span the space
    e, cv = models.solve(H, S, lindep=1e-12)
    mu = models.state_dipoles(cv, M, sys_.nuc_dip)

    solver = fci.direct_spin1.FCI(mol)  # spin1: all 16 roots, triplet Ms=0 included
    h1 = c.T @ mf.get_hcore() @ c
    eri = ao2mo.full(mol, c)
    e_fci, v_fci = solver.kernel(h1, eri, norb, nelec, nroots=ndet, ecore=mol.energy_nuc())
    dip_mo = np.array([c.T @ d @ c for d in sys_.dip])  # electronic operator -r
    mu_fci = np.array(
        [np.einsum('xpq,qp->x', dip_mo, solver.make_rdm1(v, norb, nelec)) + sys_.nuc_dip for v in v_fci]
    )
    assert np.allclose(e, e_fci, atol=1e-9)
    assert np.allclose(mu.T, mu_fci, atol=1e-7)
    # excited-to-excited transition dipoles (ESA), up to the phases of the roots
    tdm = models.transition_dipole_matrix(cv, M)
    t_fci = np.array(
        [[np.einsum('xpq,qp->x', dip_mo, solver.trans_rdm1(v, w, norb, nelec)) for w in v_fci] for v in v_fci]
    ).transpose(2, 0, 1)
    off = ~np.eye(ndet, dtype=bool)
    assert np.allclose(abs(tdm[:, off]), abs(t_fci[:, off]), atol=1e-7)
    assert abs(t_fci[:, 1:, 1:][:, ~np.eye(ndet - 1, dtype=bool)]).max() > 0.1  # nonzero ESA elements
    assert np.ptp(mu_fci[:, 2]) > 0.1  # the test is not trivially satisfied by symmetry


def test_state_dipole_of_root_equals_diagonal_transition_formula():
    """state_dipoles (electronic part) equals the TDM formula evaluated from a root to itself."""
    rng = np.random.default_rng(3)
    n = 6
    a = rng.standard_normal((n, n))
    s = a @ a.T + n * np.eye(n)
    h = rng.standard_normal((n, n))
    h = h + h.T
    m = rng.standard_normal((3, n, n))
    m = m + m.transpose(0, 2, 1)
    e, c = models.solve(h, s)
    mu = models.state_dipoles(c, m)
    for k in range(n):
        assert np.allclose(mu[:, k], np.einsum('p,xpq,q->x', c[:, k], m, c[:, k]))
    assert np.allclose(c.T @ s @ c, np.eye(n), atol=1e-10)
