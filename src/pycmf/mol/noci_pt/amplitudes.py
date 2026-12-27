"""State-specific determinants and their first-order (OBMP2/MP1) doubles amplitudes.

A NOCI basis function I is a UHF-like determinant Phi_I with occupied orbitals saved by the
pyCMF NOCI driver (basis_orbitals.npz: occ_alpha_I, occ_beta_I and, for correlated determinants,
the converged correlated Fock operator fock_alpha_I, fock_beta_I in the AO basis).

For each determinant we rebuild the full orbital set [occ | vir] that diagonalizes fbar_I inside
the occupied and the virtual spaces (fbar_I is block diagonal at convergence), with the orbital
energies e_I.  The first-order amplitudes are exactly pyCMF's (core/amplitudes.py):

    t[i,a,j,b] = c (ia|jb) / (e_i - e_a + e_j - e_b)          c = c_ss (same spin) or c_os
    tbar       = t - t.transpose(0,3,2,1)   (same spin),   tbar = t   (opposite spin)
    |Psi1_I> = sum_{s, i<j, a<b} tbar_s[i,a,j,b] |Phi_I(i->a, j->b)>
             + sum_{i in a, a in a, j in b, b in b} t_ab[i,a,j,b] |Phi_I(i_a->a_a, j_b->b_b)>

where Phi(i->a) replaces occupied column i by virtual a *in place* (= a+_a a_i Phi).
For HF determinants (no fock_* saved) fbar is the UHF Fock operator of the determinant and the
amplitudes are ordinary MP1 amplitudes (c_os = c_ss = 1).
"""

from dataclasses import dataclass, field

import numpy as np
from pyscf import scf

from pycmf.mol import obmp2


@dataclass
class StateFunction:
    label: str
    energy: float  # saved state energy (OBMP2 or HF), Eh
    coeff: list  # [C_alpha, C_beta], (nao, nmo) canonical [occ | vir]
    mo_energy: list  # [e_alpha, e_beta]
    nocc: list  # [n_alpha, n_beta]
    blocks: list = field(default_factory=list)  # pyCMF amplitude blocks (x, y, t, same_spin)
    max_fock_ov: float = 0.0  # |fbar_ov| left after canonicalization (convergence check)
    sc: list = field(default_factory=list)  # [S @ C_alpha, S @ C_beta]
    tensors: dict = field(default_factory=dict)  # {(0,0): tbar_aa, (1,1): tbar_bb, (0,1): t_ab}


def amplitude_tensors(blocks):
    """pyCMF blocks -> {(x, y): tensor} used by the Wick engine (tbar for same spin, (0,1) once)."""
    out = {}
    for x, y, t, same in blocks:
        if same:
            out[(x, x)] = t - t.transpose(0, 3, 2, 1)
        elif (x, y) == (0, 1):
            out[(0, 1)] = t
    return out


def canonical_orbitals(mol, occ, fock_ao):
    """[occ | vir] orbitals diagonalizing fock_ao in each subspace; keeps the phase of `occ`."""
    s = mol.intor_symmetric('int1e_ovlp')
    nao, nocc = occ.shape
    w, v = np.linalg.eigh(occ.T @ s @ occ)
    occ_on = occ @ v @ np.diag(w**-0.5) @ v.T
    ws, vs = np.linalg.eigh(s)
    x = (np.eye(nao) - occ_on @ occ_on.T @ s) @ vs @ np.diag(ws**-0.5)
    u, sv, _ = np.linalg.svd(x.T @ s @ x)
    vir = x @ u[:, : nao - nocc] / np.sqrt(sv[: nao - nocc])
    vir = vir @ np.linalg.inv(np.linalg.cholesky(vir.T @ s @ vir)).T
    blocks, energies = [], []
    for c in (occ_on, vir):
        e, r = np.linalg.eigh(c.T @ fock_ao @ c)
        blocks.append(c @ r)
        energies.append(e)
    if np.linalg.det(blocks[0].T @ s @ occ) < 0:  # same determinant as the saved one, same sign
        blocks[0][:, 0] *= -1
    coeff = np.hstack(blocks)
    assert abs(coeff.T @ s @ coeff - np.eye(nao)).max() < 1e-8
    return coeff, np.concatenate(energies), float(abs(blocks[0].T @ fock_ao @ blocks[1]).max())


def load_state_functions(mol, basis_npz, c_os, c_ss, max_dets=0, with_amplitudes=True):
    """Read basis_orbitals.npz and return one StateFunction per determinant."""
    b = np.load(basis_npz)
    labels = [str(x) for x in b['labels']]
    if max_dets:
        labels = labels[:max_dets]
    has_fock = 'fock_alpha_0' in b.files
    uhf = scf.UHF(mol)
    mp = obmp2.UOBMP2(uhf)
    mp.c_os, mp.c_ss = c_os, c_ss
    s1e = mol.intor_symmetric('int1e_ovlp')
    out = []
    for k, lab in enumerate(labels):
        occ = [b[f'occ_alpha_{k}'], b[f'occ_beta_{k}']]
        if has_fock:
            fock = [b[f'fock_alpha_{k}'], b[f'fock_beta_{k}']]
        else:
            fock = list(uhf.get_fock(dm=np.array([o @ o.T for o in occ])))
        cs, es, offs = zip(*[canonical_orbitals(mol, occ[s], fock[s]) for s in (0, 1)])
        nocc = [occ[0].shape[1], occ[1].shape[1]]
        sf = StateFunction(lab, float(b['energies_Eh'][k]), list(cs), list(es), nocc, max_fock_ov=max(offs))
        sf.sc = [s1e @ c for c in cs]
        if with_amplitudes:
            mp.mo_coeff = list(cs)
            sf.blocks = mp.make_amplitudes(list(es), list(cs), nocc)
            sf.tensors = amplitude_tensors(sf.blocks)
        out.append(sf)
    return out
