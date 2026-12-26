"""Matrix elements between first-order correlated nonorthogonal state functions.

For two state functions I, J (amplitudes.StateFunction) and X in {S, H, M}:

    X^{PP}_{IJ} = <Phi_I|X|Phi_J>            X^{PQ}_{IJ} = <Phi_I|X T_J|Phi_J>
    X^{QP}_{IJ} = <Phi_I|T_I^+ X|Phi_J>      X^{QQ}_{IJ} = <Phi_I|T_I^+ X T_J|Phi_J>

H includes the nuclear repulsion (E_nuc * S); M is the *electronic* dipole operator -r (origin 0),
as in the FCI oracle.  All blocks are evaluated by the generalized Wick engine (wick.py) for every
pair, including zero-overlap pairs (analytic continuation in lam, see wick.py).

Two independent routes are kept for teaching and checking:
  * thouless_frame / overlap_first_order: the closed formula S^{PQ} = S_IJ [sum t z z + 1/2 sum tbar z z]
    (report Sec. 4.2), nonzero-overlap pairs only;
  * pair_elements: the general engine.
"""

import time

import numpy as np

from . import wick

ORDERS = {'PP': (False, False), 'PQ': (False, True), 'QP': (True, False), 'QQ': (True, True)}


class ZeroOverlap(Exception):
    """The pair has a (numerically) zero determinant overlap in at least one spin channel."""


class System:
    """AO integrals of a molecule needed for the matrix elements."""

    def __init__(self, mol):
        self.mol = mol
        self.S = mol.intor_symmetric('int1e_ovlp')
        self.Sinv = np.linalg.inv(self.S)
        self.h = mol.intor_symmetric('int1e_kin') + mol.intor_symmetric('int1e_nuc')
        self.eri = mol.intor('int2e', aosym='s1')
        self.dip = -mol.intor_symmetric('int1e_r')  # electronic dipole operator, origin 0
        self.enuc = mol.energy_nuc()
        self.nuc_dip = np.einsum('i,ix->x', mol.atom_charges(), mol.atom_coords())
        self.ev = wick.Evaluator()


# ---------------------------------------------------------------------------------------------
# worked example (report Sec. 4.2): closed formula for S^{PQ}


def thouless_frame(mol_ovlp, bra, ket, tol=1e-8):
    """Per-spin (det X, z) of bra Phi_I in the orbital basis of ket Phi_J:
    X = B^T S A, Y = V^T S A, z = Y X^-1.  Raises ZeroOverlap if X is singular."""
    out = []
    for s in (0, 1):
        n = ket.nocc[s]
        A = bra.coeff[s][:, : bra.nocc[s]]
        B, V = ket.coeff[s][:, :n], ket.coeff[s][:, n:]
        X = B.T @ mol_ovlp @ A
        if np.linalg.svd(X, compute_uv=False).min() < tol:
            raise ZeroOverlap(f'{bra.label}|{ket.label} spin {s}')
        Y = V.T @ mol_ovlp @ A
        out.append((np.linalg.det(X), Y @ np.linalg.inv(X)))
    return out


def overlap_first_order(mol_ovlp, bra, ket):
    """S^{PQ}_{IJ} = <Phi_I|T_J Phi_J> = S_IJ [sum t^ab z^a z^b + 1/2 sum_s tbar^ss z^s z^s]."""
    fr = thouless_frame(mol_ovlp, bra, ket)
    z = [fr[0][1], fr[1][1]]
    tot = 0.0
    for (x, y), t in ket.tensors.items():
        if x == y:
            tot += 0.5 * np.einsum('iajb,ai,bj->', t, z[x], z[x])
        else:
            tot += np.einsum('iajb,ai,bj->', t, z[0], z[1])
    return fr[0][0] * fr[1][0] * tot


# ---------------------------------------------------------------------------------------------
# general engine


def _singular_columns(sys, bra, ket, tol):
    """Per spin: None, or (U, idx) with U the left singular vectors of M = A^T S B and idx the
    columns with singular value < tol."""
    out = []
    for s in (0, 1):
        n = bra.nocc[s]
        if n == 0:
            out.append(None)
            continue
        M = bra.coeff[s][:, :n].T @ sys.S @ ket.coeff[s][:, :n]
        u, sv, wt = np.linalg.svd(M)
        idx = np.where(sv < tol)[0]
        out.append((u, wt.T, idx) if len(idx) else None)
    return out


def _evaluate(sys, frame, orders, ops):
    """Raw values (without det M) of the requested blocks in one frame."""
    out = {}
    for o in orders:
        bt, kt = ORDERS[o]
        s_val = sys.ev.value(wick.compile_terms(bt, None, kt), frame)
        if 'S' in ops:
            out[('S', o)] = s_val
        if 'H' in ops:
            out[('H', o)] = (
                sys.ev.value(wick.compile_terms(bt, 'op1', kt), frame, sys.h, 'h')
                + sys.ev.value(wick.compile_terms(bt, 'op2', kt), frame, sys.eri, 'eri')
                + sys.enuc * s_val
            )
        if 'M' in ops:
            t1 = wick.compile_terms(bt, 'op1', kt)
            out[('M', o)] = np.array([sys.ev.value(t1, frame, d, f'dip{x}') for x, d in enumerate(sys.dip)])
    return out


REAL_NODES_MAX_M = 4  # real nodes up to |lam| = 3: at most ~2 digits lost


def interpolation_nodes(m, radius=1.0, nodes='real'):
    """K = m + 1 nodes lam_k and weights w_k with p(0) = sum_k w_k p(lam_k) for deg p <= m.

    'real': lam = radius * (1, -1, 2, -2, 3, ...), Lagrange weights at 0 (real arithmetic, about
    3x cheaper than complex).  |lam| >= radius > zero_tol keeps every perturbed singular value
    sv_k + lam away from zero.  The real nodes lose about log10(max|lam|^m) digits, so for
    m > REAL_NODES_MAX_M they fall back to the circle.  'circle': K points on |lam| = radius,
    weights 1/K (the original route, kept for checking; complex arithmetic, no loss of digits).
    """
    K = m + 1
    if nodes == 'real' and m > REAL_NODES_MAX_M:
        nodes = 'circle'
    if nodes == 'circle':
        lam = radius * np.exp(2j * np.pi * (np.arange(K) + 0.5) / K)
        return lam, np.full(K, 1.0 / K)
    if nodes != 'real':
        raise ValueError(nodes)
    x = np.array([(k // 2 + 1) * (1 if k % 2 == 0 else -1) for k in range(K)], dtype=float)
    w = np.array([np.prod([-x[j] / (x[k] - x[j]) for j in range(K) if j != k]) for k in range(K)])
    return radius * x, w


def pair_elements(
    sys,
    bra,
    ket,
    orders=('PP', 'PQ', 'QP', 'QQ'),
    ops=('S', 'H', 'M'),
    zero_tol=1e-2,
    radius=1.0,
    nodes='real',
):
    """Blocks {(X, order): value} for the pair (bra I, ket J); M values are 3-vectors.

    Pairs whose occupied overlap matrix M = U diag(sv) W^T has singular values below zero_tol are
    evaluated by analytic continuation (wick.py): A -> A U + lam E, with E nonzero only in the m
    singular columns, E[:, k] = B w_k, so that those singular values become sv_k + lam.  The result
    is a polynomial of degree m in lam, evaluated at K = m + 1 nodes and interpolated to lam = 0
    (interpolation_nodes: real nodes by default, or the circle).
    """
    sing = _singular_columns(sys, bra, ket, zero_tol)
    if not any(x is not None for x in sing):
        fr = wick.PairFrame(sys, bra, ket)
        raw = _evaluate(sys, fr, orders, ops)
        return {k: fr.det * v for k, v in raw.items()}
    pert, m = [], 0
    for s in (0, 1):
        if sing[s] is None:
            pert.append(None)
            continue
        u, w, idx = sing[s]
        E = np.zeros_like(bra.coeff[s][:, : bra.nocc[s]])
        E[:, idx] = ket.coeff[s][:, : ket.nocc[s]] @ w[:, idx]  # M(lam)[idx] = (sv + lam) w^T
        pert.append((u, E))
        m += len(idx)
    acc = {}
    for lam, wk in zip(*interpolation_nodes(m, radius, nodes)):
        fr = wick.PairFrame(sys, bra, ket, lam, pert)
        for key, v in _evaluate(sys, fr, orders, ops).items():
            acc[key] = acc.get(key, 0) + wk * fr.det * v
    return {k: np.real(v) for k, v in acc.items()}


def build_matrices(sys, states, qq=True, ops=('S', 'H', 'M'), log=None):
    """2N x 2N matrices S, H, M (M: 3 x 2N x 2N) in the order [P | Q] (oracle convention).

    qq=False skips the second-order QQ block (enough for the pt2_* models; QQ entries are NaN).
    """
    n = len(states)
    S = np.full((2 * n, 2 * n), np.nan)
    H = S.copy()
    M = np.full((3, 2 * n, 2 * n), np.nan)
    mats = {'S': S, 'H': H, 'M': M}
    orders = ('PP', 'PQ', 'QP', 'QQ') if qq else ('PP', 'PQ', 'QP')
    off = {'P': 0, 'Q': n}
    t0 = time.time()
    for i in range(n):
        for j in range(i, n):
            el = pair_elements(sys, states[i], states[j], orders, ops)
            for (x, o), v in el.items():
                r, c = off[o[0]] + i, off[o[1]] + j
                if x == 'M':
                    M[:, r, c] = v
                    M[:, c, r] = v
                else:
                    mats[x][r, c] = v
                    mats[x][c, r] = v
        if log:
            log(f'row {i + 1}/{n} done, {time.time() - t0:.0f} s')
    return S, H, M


# ---------------------------------------------------------------------------------------------
# convenience wrappers (one block, one pair)


def _one(sys, bra, ket, x, order):
    return pair_elements(sys, bra, ket, (order,), (x,))[(x, order)]


def hamiltonian_first_order(sys, bra, ket):
    """H^{PQ}_{IJ} = <Phi_I|H T_J|Phi_J>."""
    return _one(sys, bra, ket, 'H', 'PQ')


def dipole_first_order(sys, bra, ket):
    """M^{PQ}_{IJ} = <Phi_I|mu T_J|Phi_J> (3 components, electronic)."""
    return _one(sys, bra, ket, 'M', 'PQ')


def overlap_second_order(sys, bra, ket):
    """S^{QQ}_{IJ} = <T_I Phi_I|T_J Phi_J>."""
    return _one(sys, bra, ket, 'S', 'QQ')


def hamiltonian_second_order(sys, bra, ket):
    """H^{QQ}_{IJ} = <T_I Phi_I|H T_J Phi_J>."""
    return _one(sys, bra, ket, 'H', 'QQ')


def dipole_second_order(sys, bra, ket):
    """M^{QQ}_{IJ} = <T_I Phi_I|mu T_J Phi_J>."""
    return _one(sys, bra, ket, 'M', 'QQ')
