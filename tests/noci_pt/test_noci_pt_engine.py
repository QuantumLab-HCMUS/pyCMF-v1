"""Fast, self-contained tests of the Wick engine against exact FCI-space matrices.

Random nonorthogonal UHF-like determinants with random amplitudes, including zero-overlap pairs with
one and two singular directions and singular overlaps in both spins.  No pyCMF convergence involved.
"""

import numpy as np
import pytest
from pyscf import gto, scf
from scipy.linalg import expm

from pycmf.mol.noci_pt import fci_check, wick, wick_pair

SYSTEMS = {
    'LiH/6-31G': dict(atom='Li 0 0 0; H 0 0 1.6', basis='6-31g'),
    'H2O/6-31G': dict(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='6-31g'),
}


def _rotate(c, nocc, rng, amp):
    """Random rotation mixing occupied and virtual orbitals (orthonormality kept)."""
    k = rng.standard_normal((c.shape[1], c.shape[1])) * amp
    return c @ expm(k - k.T)


def _within(c, nocc, rng, amp=0.3):
    """Random rotation inside the occupied and inside the virtual space (same determinant up to a
    factor det = +1, new canonical-like orbitals)."""
    n, m = nocc, c.shape[1]
    k = np.zeros((m, m))
    k[:n, :n] = rng.standard_normal((n, n)) * amp
    k[n:, n:] = rng.standard_normal((m - n, m - n)) * amp
    return c @ expm(k - k.T)


def _swap(c, pairs):
    c = c.copy()
    for i, a in pairs:
        c[:, [i, a]] = c[:, [a, i]]
    return c


def _states(mol, rng, c_os, c_ss):
    mf = scf.RHF(mol).run(conv_tol=1e-10)
    c = mf.mo_coeff
    na, nb = mol.nelec
    base = [_rotate(c, na, rng, 0.05), _rotate(c, nb, rng, 0.05)]
    orbs = [
        base,  # reference-like
        [_rotate(base[0], na, rng, 0.15), _rotate(base[1], nb, rng, 0.1)],  # generic nonorthogonal
        [_within(_swap(base[0], [(na - 1, na)]), na, rng), _within(base[1], nb, rng)],  # m = 1 (alpha)
        [_within(_swap(base[0], [(na - 1, na), (na - 2, na + 1)]), na, rng), base[1]],  # m = 2 (alpha)
        [
            _within(_swap(base[0], [(na - 1, na + 2)]), na, rng),
            _within(_swap(base[1], [(nb - 1, nb + 1)]), nb, rng),
        ],  # alpha and beta
    ]
    return [fci_check.random_state(mol, f's{k}', o, [na, nb], rng, c_os, c_ss) for k, o in enumerate(orbs)]


@pytest.fixture(
    scope='module',
    params=[(name, c) for name in SYSTEMS for c in ((1.0, 1.0), (1.2, 0.0))],
    ids=lambda p: f'{p[0]}-cos{p[1][0]}-css{p[1][1]}',
)
def case(request):
    name, (c_os, c_ss) = request.param
    mol = gto.M(**SYSTEMS[name], verbose=0)
    rng = np.random.default_rng(11)
    st = _states(mol, rng, c_os, c_ss)
    c0 = fci_check.common_basis(mol)
    exact = fci_check.exact_matrices(mol, fci_check.embed(mol, st, c0), c0)
    return mol, st, exact


def test_zero_overlap_pairs_present(case):
    mol, st, (S, H, M) = case
    n = len(st)
    zero = sum(abs(S[i, j]) < 1e-12 for i in range(n) for j in range(n) if i != j)
    assert zero >= 8  # the test set really contains zero-overlap pairs


@pytest.mark.parametrize('block', ['PP', 'PQ', 'QP', 'QQ'])
def test_all_blocks_all_pairs(case, block):
    mol, st, (S, H, M) = case
    sys_ = wick_pair.System(mol)
    n = len(st)
    off = {'P': 0, 'Q': n}
    for i in range(n):
        for j in range(n):
            el = wick_pair.pair_elements(sys_, st[i], st[j], (block,))
            r, c = off[block[0]] + i, off[block[1]] + j
            assert abs(el[('S', block)] - S[r, c]) < 1e-11, (i, j, 'S')
            assert abs(el[('H', block)] - H[r, c]) < 1e-9, (i, j, 'H', el[('H', block)], H[r, c])
            assert np.abs(el[('M', block)] - M[:, r, c]).max() < 1e-10, (i, j, 'M')


def test_build_matrices(case):
    mol, st, (S, H, M) = case
    S2, H2, M2 = wick_pair.build_matrices(wick_pair.System(mol), st)
    assert abs(S2 - S).max() < 1e-11 and abs(H2 - H).max() < 1e-9 and abs(M2 - M).max() < 1e-10


def test_closed_formula_matches_engine(case):
    """Worked example of the report: S^PQ = S_IJ [sum t z z + 1/2 sum tbar z z]."""
    mol, st, (S, H, M) = case
    sys_ = wick_pair.System(mol)
    checked = 0
    for i in range(len(st)):
        for j in range(len(st)):
            try:
                v = wick_pair.overlap_first_order(sys_.S, st[i], st[j])
            except wick_pair.ZeroOverlap:
                continue
            assert abs(v - wick_pair.pair_elements(sys_, st[i], st[j], ('PQ',), ('S',))[('S', 'PQ')]) < 1e-12
            checked += 1
    assert checked >= 5


def test_term_merging_is_exact():
    """Merged term lists give the same numbers as the unmerged Pfaffian expansion."""
    mol = gto.M(**SYSTEMS['LiH/6-31G'], verbose=0)
    rng = np.random.default_rng(3)
    st = _states(mol, rng, 1.0, 1.0)
    sys_ = wick_pair.System(mol)
    fr = wick.PairFrame(sys_, st[0], st[1])
    raw = []
    for coef, tensors, slots in wick._variants(True, 'op2', True):
        for sign, m in wick._matchings(slots, tuple(range(len(slots)))):
            contr = tuple(
                (
                    (('G1' if slots[k].kind == 'c' else 'G2'), slots[k].spin, slots[k].space, slots[l].space),
                    slots[k].letter + slots[l].letter,
                )
                for k, l in m
            )
            ins = [l for _, l in tensors] + [l for _, l in contr]
            raw.append(wick.Term(sign * coef, tensors, contr, ','.join(ins) + '->'))
    merged = wick.compile_terms(True, 'op2', True)
    assert len(merged) < len(raw) / 5
    ev = wick.Evaluator()
    assert abs(ev.value(raw, fr, sys_.eri) - ev.value(merged, fr, sys_.eri)) < 1e-12


def test_real_nodes_and_dressing_match_reference_route():
    """Default route (real interpolation nodes, dressed operators cached per pair) equals the
    reference route (circle nodes, one einsum per term) for nonzero and zero-overlap pairs
    (m = 1, m = 2, and singular in both spins)."""
    rng = np.random.default_rng(7)
    mol = gto.M(**SYSTEMS['LiH/6-31G'], verbose=0)
    st = _states(mol, rng, 1.2, 0.0)
    sys_ = wick_pair.System(mol)

    class Direct(wick.Evaluator):
        def value(self, terms, frame, op_tensor=None, tag=None):
            return super().value(terms, frame, op_tensor, None)

    ref_sys = wick_pair.System(mol)
    ref_sys.ev = Direct()
    for j in range(len(st)):
        new = wick_pair.pair_elements(sys_, st[0], st[j])
        ref = wick_pair.pair_elements(ref_sys, st[0], st[j], nodes='circle')
        for k in ref:
            assert np.allclose(new[k], ref[k], atol=1e-11, rtol=0), (j, k)


@pytest.mark.parametrize('m', [1, 2, 3, 4])
def test_interpolation_nodes_reproduce_polynomials(m):
    lam, w = wick_pair.interpolation_nodes(m)
    assert np.isrealobj(lam) and min(abs(lam)) >= 1.0
    for deg in range(m + 1):
        coef = np.arange(1.0, deg + 2)
        assert abs(sum(wk * np.polyval(coef, x) for x, wk in zip(lam, w)) - coef[-1]) < 1e-12


def test_interpolation_nodes_fall_back_to_circle_for_large_m():
    m = wick_pair.REAL_NODES_MAX_M + 1
    lam, w = wick_pair.interpolation_nodes(m)
    assert np.iscomplexobj(lam) and np.allclose(abs(lam), 1.0) and np.allclose(w, 1.0 / (m + 1))
