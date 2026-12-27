"""Exact OBMP2-type state functions e^{A_I} Phi_I, A_I = T_I - T_I^dag, in the FCI space (small systems).

Each state is handled in its own orthonormal orbital basis [occ | vir] (alpha and beta separately),
where Phi_I is the first string pair and T_I is a sum of products of excitation operators E_ai:

    same spin      T = 1/4 sum tbar[i,a,j,b] E_ai E_bj      (E_ai E_bj = a_a^+ a_b^+ a_j a_i)
    opposite spin  T =     sum t[i,a,j,b]   E^alpha_ai E^beta_bj

The CI matrix C (n_alpha_strings, n_beta_strings) is propagated by a Taylor series of e^A (A is
anti-Hermitian, so the norm stays 1) and then transformed to the common orthonormal basis c0 by the
string-overlap matrices W[K, L] = det(X[occ_K, occ_L]),  X = c0^T S C_state.

Also returned, for the same state: Phi, T Phi, T^2 Phi / 2 (in the c0 basis), so that the truncated
expansions can be compared with the exponential.
"""

import numpy as np
import scipy.sparse as sp
from pyscf.fci import cistring


def excitation_ops(norb, nel, nocc):
    """Sparse string-space matrices E_ai (a >= nocc > i): dict (i, a-nocc) -> csr."""
    link = cistring.gen_linkstr_index(range(norb), nel)
    nstr = link.shape[0]
    rows, cols, vals = {}, {}, {}
    for s in range(nstr):
        for a, i, s1, sign in link[s]:
            if i < nocc <= a:
                key = (i, a - nocc)
                rows.setdefault(key, []).append(s1)
                cols.setdefault(key, []).append(s)
                vals.setdefault(key, []).append(sign)
    return {k: sp.csr_matrix((vals[k], (rows[k], cols[k])), shape=(nstr, nstr)) for k in rows}


class StateOperator:
    """A = T - T^dag of one state, acting on CI matrices in the state's own orbital basis."""

    def __init__(self, st, norb):
        self.no = st.nocc
        self.E = [excitation_ops(norb, self.no[s], self.no[s]) for s in (0, 1)]
        self.same = []
        for s in (0, 1):
            tb = st.tensors.get((s, s))
            if tb is None:
                self.same.append(None)
                continue
            no, nv = tb.shape[0], tb.shape[1]
            ops = self.E[s]
            tot = sp.csr_matrix(ops[(0, 0)].shape)
            for i in range(no):
                for a in range(nv):
                    k = sum(
                        0.25 * tb[i, a, j, b] * ops[(j, b)] for j in range(no) for b in range(nv) if j != i
                    )
                    tot = tot + ops[(i, a)] @ k
            self.same.append(tot.tocsr())
        self.os = []
        t = st.tensors.get((0, 1))
        if t is not None:
            for i in range(t.shape[0]):
                for a in range(t.shape[1]):
                    L = sum(
                        t[i, a, j, b] * self.E[1][(j, b)]
                        for j in range(t.shape[2])
                        for b in range(t.shape[3])
                    )
                    self.os.append((self.E[0][(i, a)], L.tocsr()))

    def T(self, c):
        out = np.zeros_like(c)
        if self.same[0] is not None:
            out += self.same[0] @ c
        if self.same[1] is not None:
            out += (self.same[1] @ c.T).T
        for ea, L in self.os:
            out += ea @ (L @ c.T).T
        return out

    def Tdag(self, c):
        out = np.zeros_like(c)
        if self.same[0] is not None:
            out += self.same[0].T @ c
        if self.same[1] is not None:
            out += (self.same[1].T @ c.T).T
        for ea, L in self.os:
            out += ea.T @ (L.T @ c.T).T
        return out

    def expA(self, c, tol=1e-13, kmax=60):
        out, term = c.copy(), c.copy()
        for k in range(1, kmax):
            term = (self.T(term) - self.Tdag(term)) / k
            out += term
            if np.abs(term).max() < tol:
                return out, k
        raise RuntimeError('Taylor series of e^A did not converge')


def string_overlap(x, occ):
    """W[K, L] = det(x[occ_K, occ_L]) for all string pairs (x: common x state orbital overlap)."""
    n = len(occ)
    W = np.empty((n, n))
    for K in range(n):
        W[K] = np.linalg.det(x[occ[K]][:, occ].transpose(1, 0, 2))
    return W


def state_vectors(mol, st, c0):
    """FCI vectors (c0 basis, flattened) of Phi, T Phi, T^2 Phi / 2 and e^A Phi for one state."""
    s = mol.intor_symmetric('int1e_ovlp')
    norb = c0.shape[1]
    assert all(c.shape[1] == norb for c in st.coeff), 'state orbitals must span the full AO space'
    occ = [cistring.gen_occslst(range(norb), n) for n in st.nocc]
    W = [string_overlap(c0.T @ s @ st.coeff[k], occ[k]) for k in (0, 1)]
    op = StateOperator(st, norb)
    phi = np.zeros((len(occ[0]), len(occ[1])))
    phi[0, 0] = 1
    t1 = op.T(phi)
    t2 = op.T(t1) / 2
    ex, nterm = op.expA(phi)
    to_c0 = lambda c: (W[0] @ c @ W[1].T).ravel()
    return dict(
        phi=to_c0(phi),
        t1=to_c0(t1),
        t2=to_c0(t2),
        exp=to_c0(ex),
        nterm=nterm,
        norm_t1=float((t1 * t1).sum()),
        norm_exp=float((ex * ex).sum()),
        c_ref=float(ex[0, 0]),
    )
