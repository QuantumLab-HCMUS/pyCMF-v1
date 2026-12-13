"""Exact reference for small systems: embed Phi_I and T_I Phi_I in the FCI space and build S, H, M.

Used by the tests (random nonorthogonal determinants and random amplitudes) and by the examples.
Conventions are those of oracle_fci.py and wick_pair.py: order [P | Q], H includes E_nuc, M is the
electronic dipole -r (origin 0).
"""

import numpy as np
from pyscf import ao2mo
from pyscf.fci import cistring, direct_spin1

from .amplitudes import StateFunction, amplitude_tensors
from .oracle_fci import correlated_vectors


def common_basis(mol):
    """Orthonormal Lowdin orbitals of the AO basis (any orthonormal basis of the AO span works)."""
    s = mol.intor_symmetric('int1e_ovlp')
    w, v = np.linalg.eigh(s)
    return v @ np.diag(w**-0.5) @ v.T


def embed(mol, states, c0):
    """(2N, dim) FCI vectors [Phi_1..Phi_N, T_1 Phi_1..T_N Phi_N] in the orthonormal basis c0."""
    s = mol.intor_symmetric('int1e_ovlp')
    occlst = [cistring.gen_occslst(range(c0.shape[1]), n) for n in mol.nelec]
    x_of = lambda c: c0.T @ s @ c
    phis, psis = [], []
    for st in states:
        phi, psi1 = correlated_vectors(st.coeff, st.nocc, st.blocks, x_of, occlst)
        phis.append(phi.ravel())
        psis.append(psi1.ravel())
    return np.array(phis + psis)


def exact_matrices(mol, V, c0):
    norb, nelec = c0.shape[1], mol.nelec
    h1 = c0.T @ (mol.intor_symmetric('int1e_kin') + mol.intor_symmetric('int1e_nuc')) @ c0
    eri = ao2mo.restore(1, ao2mo.full(mol, c0), norb)
    h2 = direct_spin1.absorb_h1e(h1, eri, norb, nelec, 0.5)
    S = V @ V.T
    HV = np.array([direct_spin1.contract_2e(h2, v, norb, nelec).ravel() for v in V])
    H = V @ HV.T + mol.energy_nuc() * S
    M = np.empty((3,) + S.shape)
    for x, d in enumerate(-mol.intor_symmetric('int1e_r')):
        dm = c0.T @ d @ c0
        MV = np.array([direct_spin1.contract_1e(dm, v, norb, nelec).ravel() for v in V])
        M[x] = V @ MV.T
    return S, H, M


def random_state(mol, label, coeff, nocc, rng, c_os=1.0, c_ss=1.0, scale=0.05):
    """StateFunction with given orbitals and random first-order-like amplitudes.

    Same-spin plain amplitudes have the pair symmetry t[i,a,j,b] = t[j,b,i,a] of real MP1 amplitudes
    (the engine and the oracle antisymmetrize them); the opposite-spin block is stored as (0,1) and its
    transpose (1,0), as pyCMF does.
    """
    s = mol.intor_symmetric('int1e_ovlp')
    blocks = []
    nv = [c.shape[1] - n for c, n in zip(coeff, nocc)]
    if c_ss:
        for x in (0, 1):
            t = rng.standard_normal((nocc[x], nv[x], nocc[x], nv[x])) * scale * c_ss
            blocks.append((x, x, t + t.transpose(2, 3, 0, 1), True))
    if c_os:
        t = rng.standard_normal((nocc[0], nv[0], nocc[1], nv[1])) * scale * c_os
        blocks += [(0, 1, t, False), (1, 0, t.transpose(2, 3, 0, 1), False)]
    st = StateFunction(label, 0.0, list(coeff), [None, None], list(nocc), blocks)
    st.sc = [s @ c for c in coeff]
    st.tensors = amplitude_tensors(blocks)
    return st
