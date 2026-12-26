"""Generalized Wick theorem for matrix elements between nonorthogonal (correlated) determinants.

Every quantity needed by NOCI over first-order correlated states has the form

    < Phi_I | [T_I^+]  O  [T_J] | Phi_J >          O in {1, h (one-body), v (two-body)}

where Phi_I, Phi_J are UHF-like determinants with *different* orbitals and T_I, T_J are doubles
operators defined in the orbitals of their own determinant.  Write every operator as a product of
elementary operators a+(phi), a(chi) of arbitrary orbitals (AO coefficient vectors).  For a pair with
an invertible occupied overlap M = A^T S B (A: bra occupied, B: ket occupied, per spin) the
generalized Wick theorem (Balian & Brezin 1969; Burton, JCP 154, 144109 (2021)) gives

    <Phi_I| O_1 ... O_2m |Phi_J> = det M_a det M_b * Pf[ <O_k O_l> ]_{k<l}

with the pair contractions (P = B M^-1 A^T, the AO transition density matrix)

    G1:  <a+(phi) a(chi)> = chi^T S P S phi                  (creator to the left)
    G2:  <a(chi) a+(phi)> = chi^T S phi - chi^T S P S phi    (annihilator to the left)

and zero for <a+ a+>, <a a> (particle-number conserving) and for different spins.

The Pfaffian is expanded symbolically once per operator product (all perfect matchings creator ->
annihilator, with the permutation sign), giving a list of terms; each term is one einsum of the
amplitude / integral tensors with contraction matrices.  The contraction matrices are formed per pair
from the orbital "spaces" of the slots:

    'Io', 'Iv'   occupied / virtual canonical orbitals of the bra state I    (T_I^+ slots)
    'Jo', 'Jv'   occupied / virtual canonical orbitals of the ket state J    (T_J slots)
    'ao'         dual AO functions S^-1 (integral operators written in the AO basis:
                 h = sum_{mn} h_mn a+(m*) a(n*),  v = 1/2 sum (mn|ls) a+(m*) a+(l*) a(s*) a(n*))

Zero-overlap pairs (M singular, typically by spatial symmetry) are handled exactly by analytic
continuation.  Rotate the bra occupied orbitals to the left singular vectors of M (A -> A U, which
multiplies the bra by det U = +-1) and perturb only the m columns with (near-)zero singular value,
A U -> A U + lam E.  The matrix element is multilinear in the columns, hence a polynomial of degree
<= m in lam.  Its value at lam = 0 follows from K = m + 1 nodes where all M(lam) are invertible
and well conditioned: by default real nodes lam = r (1, -1, 2, -2, ...) with Lagrange weights at 0
(real arithmetic), or the mean over K points on the circle |lam| = r
(wick_pair.interpolation_nodes).  Only the bra determinant is perturbed;
the operator slots keep their orbitals.  All transposes are plain transposes
(bilinear, no complex conjugation), so the formulas
are analytic in lam.
"""

from functools import lru_cache
from itertools import product
from typing import NamedTuple

import numpy as np


class Slot(NamedTuple):
    kind: str  # 'c' creator, 'a' annihilator
    spin: int
    space: str  # 'Io' 'Iv' 'Jo' 'Jv' 'ao'
    letter: str


class Term(NamedTuple):
    coef: float
    tensors: tuple  # ((name, letters), ...)  name: ('tI', x, y) | ('tJ', x, y) | 'op1' | 'op2'
    contr: tuple  # ((('G1'|'G2', spin, space_left, space_right), letters), ...)
    expr: str


# pyCMF amplitude blocks: (x, y) = (0, 0), (1, 1) same spin with tbar and factor 1/4; (0, 1) opposite
# spin with factor 1.   T = sum coef * t[i,a,j,b] a+_a(x) a+_b(y) a_j(y) a_i(x)
T_BLOCKS = (((0, 0), 0.25), ((1, 1), 0.25), ((0, 1), 1.0))


def _t_ket(x, y, L):
    """T_J block: a+_a a+_b a_j a_i ; tensor letters (i, a, j, b)."""
    slots = [
        Slot('c', x, 'Jv', L[0]),
        Slot('c', y, 'Jv', L[1]),
        Slot('a', y, 'Jo', L[2]),
        Slot('a', x, 'Jo', L[3]),
    ]
    return slots, L[3] + L[0] + L[2] + L[1]


def _t_bra(x, y, L):
    """T_I^+ block: a+_i a+_j a_b a_a ; tensor letters (i, a, j, b)."""
    slots = [
        Slot('c', x, 'Io', L[0]),
        Slot('c', y, 'Io', L[1]),
        Slot('a', y, 'Iv', L[2]),
        Slot('a', x, 'Iv', L[3]),
    ]
    return slots, L[0] + L[3] + L[1] + L[2]


def _variants(bra_t, op, ket_t):
    """All spin variants of the product [T_I^+] O [T_J] as (coef, tensors, slots)."""
    letters = iter('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ')
    take = lambda n: ''.join(next(letters) for _ in range(n))
    Lb, Lo, Lk = take(4), take(4), take(4)
    bra = [(1.0, (), [])]
    if bra_t:
        bra = []
        for (x, y), c in T_BLOCKS:
            s, l = _t_bra(x, y, Lb)
            bra.append((c, ((('tI', x, y), l),), s))
    mid = [(1.0, (), [])]
    if op == 'op1':
        mid = [
            (1.0, (('op1', Lo[0] + Lo[1]),), [Slot('c', s, 'ao', Lo[0]), Slot('a', s, 'ao', Lo[1])])
            for s in (0, 1)
        ]
    elif op == 'op2':
        mid = []
        for s, t in product((0, 1), repeat=2):  # 1/2 (pq|rs) a+_p(s) a+_r(t) a_s(t) a_q(s)
            sl = [
                Slot('c', s, 'ao', Lo[0]),
                Slot('c', t, 'ao', Lo[1]),
                Slot('a', t, 'ao', Lo[2]),
                Slot('a', s, 'ao', Lo[3]),
            ]
            mid.append((0.5, (('op2', Lo[0] + Lo[3] + Lo[1] + Lo[2]),), sl))
    ket = [(1.0, (), [])]
    if ket_t:
        ket = []
        for (x, y), c in T_BLOCKS:
            s, l = _t_ket(x, y, Lk)
            ket.append((c, ((('tJ', x, y), l),), s))
    for (cb, tb, sb), (co, to, so), (ck, tk, sk) in product(bra, mid, ket):
        yield cb * co * ck, tb + to + tk, sb + so + sk


def _matchings(slots, rem):
    """Pfaffian expansion: perfect matchings creator<->annihilator of equal spin, with signs."""
    if not rem:
        yield 1, ()
        return
    k = rem[0]
    for idx in range(1, len(rem)):
        l = rem[idx]
        if slots[k].spin != slots[l].spin or slots[k].kind == slots[l].kind:
            continue
        rest = rem[1:idx] + rem[idx + 1 :]
        for sign, m in _matchings(slots, rest):
            yield (-1) ** (idx - 1) * sign, ((k, l),) + m


# index permutations (with sign) under which a tensor is invariant
_SAME_SPIN_T = (((0, 1, 2, 3), 1), ((2, 1, 0, 3), -1), ((0, 3, 2, 1), -1), ((2, 3, 0, 1), 1))
_ERI = tuple(
    (p, 1)
    for p in (
        (0, 1, 2, 3),
        (1, 0, 2, 3),
        (0, 1, 3, 2),
        (1, 0, 3, 2),
        (2, 3, 0, 1),
        (3, 2, 0, 1),
        (2, 3, 1, 0),
        (3, 2, 1, 0),
    )
)


def _symmetries(name):
    if name == 'op1':
        return (((0, 1), 1), ((1, 0), 1))  # h and the dipole are real symmetric
    if name == 'op2':
        return _ERI  # real (pq|rs), 8-fold
    if name[1] == name[2]:
        return _SAME_SPIN_T  # tbar antisymmetric in i<->j and a<->b
    return (((0, 1, 2, 3), 1),)


def _canonical(tensors, contr):
    """Canonical key of a term up to letter renaming and tensor index symmetries, and the sign."""
    best = None
    for combo in product(*[_symmetries(n) for n, _ in tensors]):
        sign = 1
        new_t = []
        for (name, letters), (perm, sg) in zip(tensors, combo):
            new_t.append(''.join(letters[k] for k in perm))
            sign *= sg
        ren = {}
        for l in ''.join(new_t):
            ren.setdefault(l, 'abcdefghijklmnopqrstuvwxyz'[len(ren)])
        key = tuple(sorted((k, ''.join(ren[x] for x in ls)) for k, ls in contr))
        if best is None or key < best[0]:
            best = (key, sign, tuple(''.join(ren[x] for x in t) for t in new_t))
    return best


def _merge(raw):
    """Sum the coefficients of equivalent terms (same canonical key)."""
    acc = {}
    for coef, tensors, contr in raw:
        key, sign, tl = _canonical(tensors, contr)
        names = tuple(n for n, _ in tensors)
        k = (names, key)
        if k in acc:
            acc[k][0] += sign * coef
        else:
            acc[k] = [sign * coef, tuple(zip(names, tl)), key]
    out = []
    for coef, tensors, contr in acc.values():
        if abs(coef) < 1e-12:
            continue
        ins = [l for _, l in tensors] + [l for _, l in contr]
        out.append(Term(coef, tensors, contr, ','.join(ins) + '->'))
    return tuple(out)


@lru_cache(maxsize=None)
def compile_terms(bra_t, op, ket_t):
    """Symbolic terms of <Phi_I| [T_I^+] O [T_J] |Phi_J> / (det M_a det M_b).

    bra_t, ket_t: bool; op: None (overlap), 'op1' (one-body, AO), 'op2' (two-body, AO).
    Equivalent terms (index symmetries of tbar and of the integrals) are merged.
    """
    raw = []
    for coef, tensors, slots in _variants(bra_t, op, ket_t):
        for sign, m in _matchings(slots, tuple(range(len(slots)))):
            contr = []
            for k, l in m:
                sk, sl = slots[k], slots[l]
                g = 'G1' if sk.kind == 'c' else 'G2'
                contr.append(((g, sk.spin, sk.space, sl.space), sk.letter + sl.letter))
            raw.append((sign * coef, tensors, tuple(contr)))
    return _merge(raw)


class PairFrame:
    """Contraction matrices of one (bra, ket) pair, for one value of the perturbation lam."""

    def __init__(self, sys, bra, ket, lam=0.0, pert=None):
        self.sys, self.bra, self.ket = sys, bra, ket
        self.C, self.SC = {}, {}
        self.P, self.det = [], 1.0
        S = sys.S
        for s in (0, 1):
            nb, nk = bra.nocc[s], ket.nocc[s]
            A = bra.coeff[s][:, :nb]
            rot_det = 1.0
            if pert is not None and pert[s] is not None:
                R, E = pert[s]  # <Phi_{AR}| = det R <Phi_A|
                A = A @ R + lam * E
                rot_det = np.linalg.det(R)
            B = ket.coeff[s][:, :nk]
            if nb:
                M = A.T @ S @ B
                self.det = self.det * np.linalg.det(M) * rot_det
                self.P.append(B @ np.linalg.solve(M, A.T))
            else:
                self.P.append(np.zeros_like(S))
            self.C[s] = {
                'Io': bra.coeff[s][:, :nb],
                'Iv': bra.coeff[s][:, nb:],
                'Jo': ket.coeff[s][:, :nk],
                'Jv': ket.coeff[s][:, nk:],
                'ao': sys.Sinv,
            }
            self.SC[s] = {
                'Io': bra.sc[s][:, :nb],
                'Iv': bra.sc[s][:, nb:],
                'Jo': ket.sc[s][:, :nk],
                'Jv': ket.sc[s][:, nk:],
                'ao': None,
            }
        self._g = {}

    def _sc(self, s, sp):
        return self.SC[s][sp]

    def g(self, key):
        """G1[p,q] = (SC_X)^T P^T (SC_Y);   G2[q,p] = (SC_Y)^T C_X - (SC_Y)^T P (SC_X)."""
        if key in self._g:
            return self._g[key]
        kind, s, left, right = key
        P = self.P[s]
        sl, sr = self._sc(s, left), self._sc(s, right)
        if kind == 'G1':  # left = creator space X, right = annihilator space Y
            m = P.T if sl is None else sl.T @ P.T
            m = m if sr is None else m @ sr
        else:  # left = annihilator space Y, right = creator space X
            cx = self.C[s][right]
            first = cx if sl is None else sl.T @ cx
            pm = P if sl is None else sl.T @ P
            m = first - (pm if sr is None else pm @ sr)
        self._g[key] = m
        return m


_DRESS_IN = 'abcd'
_DRESS_OUT = 'efgh'


@lru_cache(maxsize=None)
def _split_operator(term):
    """Split an operator term into (signature, dressing expr, remaining tensors, remaining
    contractions, remaining expr); None for terms without an operator.

    Every operator index is contracted with exactly one G matrix: with another operator index
    (internal) or with an amplitude / other slot index (external).  The operator contracted with
    all its G matrices (the "dressed" operator D, one axis per external contraction) depends only
    on the signature (internal, external), and one D is shared by many terms of a pair (H^QQ: 386
    terms, 65 distinct D).  D is built once per pair frame; the term is then the smaller einsum of
    D with the amplitudes and the remaining G matrices.
    """
    opn = [(n, l) for n, l in term.tensors if n in ('op1', 'op2')]
    if not opn:
        return None
    name, L = opn[0]
    internal, external, rest_contr = [], [], []
    for k, ls in term.contr:
        a, b = ls
        if a in L and b in L:
            internal.append((k, L.index(a), L.index(b)))
        elif a in L:
            external.append((k, 0, L.index(a), b))
        elif b in L:
            external.append((k, 1, L.index(b), a))
        else:
            rest_contr.append((k, ls))
    internal.sort()
    external.sort()
    ins = [_DRESS_IN[: len(L)]]
    for _, i, j in internal:
        ins.append(_DRESS_IN[i] + _DRESS_IN[j])
    for n, (_, side, i, _) in enumerate(external):
        ins.append(_DRESS_IN[i] + _DRESS_OUT[n] if side == 0 else _DRESS_OUT[n] + _DRESS_IN[i])
    dress_expr = ','.join(ins) + '->' + _DRESS_OUT[: len(external)]
    sig = (name, tuple(internal), tuple((k, s, i) for k, s, i, _ in external))
    d_letters = ''.join(p for *_, p in external)
    rest_t = tuple((n, l) for n, l in term.tensors if n not in ('op1', 'op2'))
    ins = [l for _, l in rest_t] + [d_letters] + [l for _, l in rest_contr]
    return sig, dress_expr, rest_t, tuple(rest_contr), ','.join(ins) + '->'


class Evaluator:
    """Evaluates compiled terms for a pair with cached einsum contraction paths.

    Given a `tag` that names the operator tensor ('h', 'eri', 'dip0', ...), operator terms go
    through dressed operators cached on the frame (_split_operator).  Without a tag, every term
    is one einsum over all its tensors (the reference route, kept for checking).
    """

    def __init__(self):
        self.paths = {}

    def _einsum(self, expr, ops):
        key = (expr, tuple(o.shape for o in ops))
        path = self.paths.get(key)
        if path is None:
            path = np.einsum_path(expr, *ops, optimize='optimal' if len(ops) <= 6 else 'greedy')[0]
            self.paths[key] = path
        return np.einsum(expr, *ops, optimize=path)

    def _dressed(self, frame, tag, op_tensor, sig, expr):
        cache = frame.__dict__.setdefault('_dress', {})
        d = cache.get((tag, sig))
        if d is None:
            ops = [op_tensor] + [frame.g(k) for k, *_ in sig[1]] + [frame.g(k) for k, *_ in sig[2]]
            d = self._einsum(expr, ops)
            cache[(tag, sig)] = d
        return d

    def value(self, terms, frame, op_tensor=None, tag=None):
        if tag is None:
            return self._value_direct(terms, frame, op_tensor)
        bra, ket = frame.bra, frame.ket
        tot = 0.0
        for t in terms:
            split = _split_operator(t)
            if split is None:
                tot = tot + self._value_direct((t,), frame)
                continue
            sig, dexpr, rest_t, rest_c, rexpr = split
            ops, skip = [], False
            for name, _ in rest_t:
                arr = (bra if name[0] == 'tI' else ket).tensors.get(name[1:])
                if arr is None:
                    skip = True
                    break
                ops.append(arr)
            if skip:
                continue
            ops.append(self._dressed(frame, tag, op_tensor, sig, dexpr))
            ops += [frame.g(k) for k, _ in rest_c]
            tot = tot + t.coef * self._einsum(rexpr, ops)
        return tot

    def _value_direct(self, terms, frame, op_tensor=None):
        bra, ket = frame.bra, frame.ket
        tot = 0.0
        for t in terms:
            ops, skip = [], False
            for name, _ in t.tensors:
                if name == 'op1' or name == 'op2':
                    ops.append(op_tensor)
                else:
                    st = bra if name[0] == 'tI' else ket
                    arr = st.tensors.get(name[1:])
                    if arr is None:
                        skip = True
                        break
                    ops.append(arr)
            if skip:
                continue
            ops += [frame.g(k) for k, _ in t.contr]
            if not ops:
                tot = tot + t.coef
                continue
            key = (t.expr, tuple(o.shape for o in ops))
            path = self.paths.get(key)
            if path is None:
                path = np.einsum_path(t.expr, *ops, optimize='optimal' if len(ops) <= 6 else 'greedy')[0]
                self.paths[key] = path
            tot = tot + t.coef * np.einsum(t.expr, *ops, optimize=path)
        return tot
