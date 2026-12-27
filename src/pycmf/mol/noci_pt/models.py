"""NOCI models built from the blocks of the 2N space {Phi_I} U {Psi1_I = T_I Phi_I}.

Input (from the FCI oracle or, later, from wick_pair.py): symmetric 2N x 2N matrices S, H and
M (3 components), ordered [P = Phi_1..Phi_N | Q = Psi1_1..Psi1_N], plus the saved state energies.

Models (report Sec. 3):
  bare      P block, physical H
  ovl_sym   P block, H_IJ + (D_I + D_J) S_IJ / 2,  D_I = E_I - H_II          (current paper)
  pt2_half  first-order coupled:  X = X_PP + (X_PQ + X_QP)/2  for X = H, S, M  (no QQ block, ~N^5)
  pt2_ovl   pt2_half with the diagonal shifted to the saved state energies (MSDFT-like on top)
  psi_mu1   psi for H and S, but mu without the QQ block (is M^QQ needed?)
  psi       variational NOCI over Psi_I = Phi_I + Psi1_I (all blocks, ~N^6)
  ext       variational NOCI over the 2N functions
"""

import numpy as np

HARTREE2EV = 27.211386245988
MODELS = ('bare', 'ovl_sym', 'pt2_half', 'pt2_ovl', 'psi_mu1', 'psi', 'ext')


def solve(h, s, lindep=1e-7):
    """H C = S C E by canonical orthogonalization (drop eigenvalues of S below lindep)."""
    w, v = np.linalg.eigh(s)
    keep = w > lindep
    x = v[:, keep] / np.sqrt(w[keep])
    e, u = np.linalg.eigh(x.T @ h @ x)
    return e, x @ u


def build(name, S, H, M, energies):
    """Return (H, S, M, E) of a model in its own basis and the embedding E (2N x n) into the 2N space."""
    n2 = S.shape[0]
    n = n2 // 2
    P, Q = slice(0, n), slice(n, n2)
    one = np.vstack([np.eye(n), np.zeros((n, n))])
    both = np.vstack([np.eye(n), np.eye(n)])
    blk = lambda X: (X[..., P, P], X[..., P, Q], X[..., Q, P], X[..., Q, Q])
    if name in ('bare', 'ovl_sym'):
        h, s, m = H[P, P].copy(), S[P, P], M[:, P, P]
        if name == 'ovl_sym':
            d = energies - np.diag(h)
            h = h + 0.5 * (d[:, None] + d[None, :]) * s
        return h, s, m, one
    if name in ('pt2_half', 'pt2_ovl'):
        half = lambda X: blk(X)[0] + 0.5 * (blk(X)[1] + blk(X)[2])
        h, s, m = half(H), half(S), half(M)
        if name == 'pt2_ovl':
            d = energies - np.diag(h) / np.diag(s)
            h = h + 0.5 * (d[:, None] + d[None, :]) * s
        return h, s, m, one  # functions are Phi_I (+ implicit first-order dressing)
    if name == 'psi_norm':
        # Psi_I = (1 - n_I/2) Phi_I + T_I Phi_I,  n_I = <T_I Phi_I|T_I Phi_I>: e^{T-T^dag} Phi_I to second
        # order except the disconnected quadruples T_I^2 Phi_I / 2
        emb = np.vstack([np.diag(1 - 0.5 * np.diag(S[Q, Q])), np.eye(n)])
        return emb.T @ H @ emb, emb.T @ S @ emb, np.einsum('pi,xpq,qj->xij', emb, M, emb), emb
    if name in ('psi', 'psi_mu1'):
        h = sum(blk(H))
        s = sum(blk(S))
        m = sum(blk(M)) if name == 'psi' else sum(blk(M)[:3])
        return h, s, m, both
    if name == 'ext':
        return H, S, M, np.eye(n2)
    raise ValueError(name)


def fci_groups(e_eV, s2, tol_eV=1e-3, s2_max=0.1):
    """Degenerate groups of excited FCI singlet roots."""
    groups = []
    for r in range(1, len(e_eV)):
        if s2[r] > s2_max:
            continue
        if groups and abs(e_eV[r] - e_eV[groups[-1][-1]]) < tol_eV:
            groups[-1].append(r)
        else:
            groups.append([r])
    return groups


def state_dipoles(c, m, nuc_dip=None):
    """Permanent dipoles <Psi_k|mu|Psi_k> of S-orthonormal model roots c (columns), shape (3, n).

    m is the model's electronic dipole matrix (M convention: -r, origin 0).  This is Tr(D_k mu)
    with D_k the 1-RDM of root k; for a NOCI root it contains the nonorthogonal transition
    densities between all pairs of basis functions.  With nuc_dip (sum_A Z_A R_A, same origin)
    the total dipole is returned (c^T S c = 1, so the nuclear part enters once).
    """
    mu = np.einsum('pk,xpq,qk->xk', c, m, c)
    return mu if nuc_dip is None else mu + np.asarray(nuc_dip)[:, None]


def transition_dipole_matrix(c, m):
    """All <Psi_k|mu|Psi_l> of S-orthonormal roots c, shape (3, n, n), electronic operator (M
    convention).  Off-diagonal elements are the excited-to-excited transition dipoles (excited-state
    absorption, k, l > 0) and, in row 0, the usual transition dipoles from the ground root; they do
    not depend on the origin because the roots are orthogonal.  The diagonal is the electronic part of
    the permanent dipoles (state_dipoles).  Signs follow the arbitrary phases of the roots.
    """
    return np.einsum('pk,xpq,ql->xkl', c, m, c)


def model_state_dipoles(name, S, H, M, energies, nuc_dip, lindep=1e-7):
    """Roots of a model: energies (Eh) and total permanent dipoles (3, n) in a.u."""
    h, s, m, _ = build(name, S, H, M, energies)
    e, c = solve(h, s, lindep)
    return e, state_dipoles(c, m, nuc_dip)


def evaluate(name, S, H, M, energies, ov_fci, fci_e, fci_mu, fci_s2, lindep=1e-7, nuc_dip=None, fci_dip=None):
    """Solve a model and match its roots to the FCI singlet groups by subspace projection.

    ov_fci: (nroots, 2N) overlaps <FCI_r | basis function>.  For pt2_* models the eigenvectors
    are interpreted as coefficients of Phi_I (the first-order dressing is not a basis function),
    so the FCI overlaps of the Phi part are used for matching.

    With nuc_dip, each row also carries the permanent dipole of the matched roots ('dip', mean
    vector over the group, a.u.) and the ground-state dipole is returned ('dip0'); with fci_dip
    ((nroots, 3) total FCI dipoles, same origin) the FCI values are added ('fci_dip', 'fci_dip0').
    """
    h, s, m, emb = build(name, S, H, M, energies)
    e, c = solve(h, s, lindep)
    coef = emb @ c
    S2N = S
    nrm = np.sqrt(np.einsum('pk,pq,qk->k', coef, S2N, coef))
    ov = (ov_fci @ coef) / nrm
    dip = np.einsum('p,xpq,qk->xk', c[:, 0], m, c)
    sdip = None if nuc_dip is None else state_dipoles(c, m, nuc_dip)
    rows = []
    for g in fci_groups(fci_e, fci_s2):
        proj = (ov[g] ** 2).sum(axis=0)
        proj[0] = 0
        ks = list(np.argsort(proj)[::-1][: len(g)])
        de = [(e[k] - e[0]) * HARTREE2EV for k in ks]
        mus = [float(np.linalg.norm(dip[:, k])) for k in ks]
        row = dict(
            fci_roots=g,
            model_roots=[int(k) for k in ks],
            overlap2=float(np.mean(proj[ks])),
            e=float(np.mean(de)),
            mu=float(np.sqrt(np.mean(np.square(mus)))),
            fci_e=float(np.mean([fci_e[r] for r in g])),
            fci_mu=float(np.sqrt(np.mean([fci_mu[r] ** 2 for r in g]))),
        )
        if sdip is not None:
            row['dip'] = sdip[:, ks].mean(axis=1).tolist()
        if fci_dip is not None:
            row['fci_dip'] = np.asarray(fci_dip)[g].mean(axis=0).tolist()
        rows.append(row)
    out = dict(model=name, e0=float(e[0]), rows=rows)
    if sdip is not None:
        out['dip0'] = sdip[:, 0].tolist()
    if fci_dip is not None:
        out['fci_dip0'] = np.asarray(fci_dip)[0].tolist()
    return out
