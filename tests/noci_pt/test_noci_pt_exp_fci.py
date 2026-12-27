"""Tests of the exact e^{T - T^dag} Phi construction (noci_pt.exp_fci) and of the psi_norm model.

LiH/6-31G (FCI dim 55 x 55), random nonorthogonal determinants with random amplitudes.
"""

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.fci import cistring
from scipy.linalg import expm

from pycmf.mol.noci_pt import exp_fci, fci_check, models

from test_noci_pt_engine import _rotate


@pytest.fixture(scope='module', params=[(1.0, 1.0), (1.2, 0.0)], ids=lambda p: f'cos{p[0]}-css{p[1]}')
def case(request):
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='6-31g', verbose=0)
    c = scf.RHF(mol).run(conv_tol=1e-10).mo_coeff
    rng = np.random.default_rng(7)
    na, nb = mol.nelec
    states = [
        fci_check.random_state(
            mol,
            f's{k}',
            [_rotate(c, na, rng, 0.1), _rotate(c, nb, rng, 0.1)],
            [na, nb],
            rng,
            *request.param,
            scale=0.1,
        )
        for k in range(3)
    ]
    c0 = fci_check.common_basis(mol)
    return mol, states, c0


def test_phi_and_t_phi_match_oracle(case):
    mol, states, c0 = case
    V = fci_check.embed(mol, states, c0)
    n = len(states)
    for k, st in enumerate(states):
        v = exp_fci.state_vectors(mol, st, c0)
        assert abs(v['phi'] - V[k]).max() < 1e-12
        assert abs(v['t1'] - V[n + k]).max() < 1e-12


def _dense(op, shape):
    dim = shape[0] * shape[1]
    T = np.empty((dim, dim))
    Td = np.empty((dim, dim))
    for p in range(dim):
        e = np.zeros(dim)
        e[p] = 1
        T[:, p] = op.T(e.reshape(shape)).ravel()
        Td[:, p] = op.Tdag(e.reshape(shape)).ravel()
    return T, Td


@pytest.mark.slow
def test_tdag_is_adjoint_and_exp_is_exact(case):
    mol, states, c0 = case
    norb = c0.shape[1]
    st = states[1]
    shape = tuple(len(cistring.gen_occslst(range(norb), x)) for x in st.nocc)
    op = exp_fci.StateOperator(st, norb)
    T, Td = _dense(op, shape)
    assert abs(Td - T.T).max() < 1e-14
    phi = np.zeros(shape)
    phi[0, 0] = 1
    ex, _ = op.expA(phi)
    ref = expm(T - Td) @ phi.ravel()
    assert abs(ex.ravel() - ref).max() < 1e-12
    assert abs(np.linalg.norm(ex) - 1) < 1e-12


def test_second_order_expansion(case):
    """e^A Phi - [(1 - n/2) Phi + T Phi + T^2 Phi / 2] = O(T^3): halving T divides the error by 8."""
    mol, states, c0 = case
    st = states[2]
    err = []
    for lam in (1.0, 0.5):
        s = fci_check.random_state(mol, 'x', st.coeff, st.nocc, np.random.default_rng(0))  # container
        s.tensors = {k: lam * t for k, t in st.tensors.items()}
        v = exp_fci.state_vectors(mol, s, c0)
        n = v['t1'] @ v['t1']
        err.append(np.linalg.norm(v['exp'] - ((1 - n / 2) * v['phi'] + v['t1'] + v['t2'])))
    assert 6 < err[0] / err[1] < 10


def test_psi_norm_model_matches_fci_space(case):
    mol, states, c0 = case
    n = len(states)
    V = fci_check.embed(mol, states, c0)
    S, H, M = fci_check.exact_matrices(mol, V, c0)
    h, s, m, _ = models.build('psi_norm', S, H, M, np.zeros(n))
    nq = np.diag(S)[n:]
    W = (1 - 0.5 * nq)[:, None] * V[:n] + V[n:]
    S1, H1, M1 = fci_check.exact_matrices(mol, W, c0)
    assert abs(s - S1).max() < 1e-12 and abs(h - H1).max() < 1e-10 and abs(m - M1).max() < 1e-12
