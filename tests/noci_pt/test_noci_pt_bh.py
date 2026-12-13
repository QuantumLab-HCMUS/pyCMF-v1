"""Acceptance tests on BH/cc-pVDZ against the exact FCI oracle (data/BH-VDZ), real OBMP2/O2BMP2/HF states.

Run:  PYTHONPATH=<pycmf src>:. python -m pytest -q tests/
By default a sample of pairs is checked (random pairs and at least 8 zero-overlap pairs per orbital
set).  NOCI_PT_FULL=1 checks every ordered pair (about 10-20 min per set).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto

from pycmf.mol.noci_pt import amplitudes, models, wick_pair

DATA = Path(__file__).resolve().parent / 'data' / 'BH-VDZ'
SETS = ('O2B', 'OB', 'HF')
FULL = os.environ.get('NOCI_PT_FULL') == '1'


def _mol():
    cfg = json.loads((DATA / 'input.json').read_text())
    return gto.M(**cfg['molecule'], verbose=0)


def _oracle(tag):
    return np.load(DATA / tag / 'matrices_2N.npz')


_cache = {}


def _states(tag):
    if tag not in _cache:
        mol = _mol()
        sc = json.loads((DATA / 'amplitude_scaling.json').read_text())[tag]
        _cache[tag] = (
            mol,
            amplitudes.load_state_functions(mol, DATA / tag / 'basis_orbitals.npz', sc['c_os'], sc['c_ss']),
        )
    return _cache[tag]


def _is_zero(sys_, a, b):
    return any(x is not None for x in wick_pair._singular_columns(sys_, a, b, 1e-2))


def _sample_pairs(sys_, st, rng):
    n = len(st)
    if FULL:
        return [(i, j) for i in range(n) for j in range(n)]
    pairs = [(0, 0), (1, 1), (0, n - 1)] + [tuple(int(x) for x in rng.integers(0, n, 2)) for _ in range(12)]
    zero = [(i, j) for i in range(n) for j in range(n) if _is_zero(sys_, st[i], st[j])]
    pairs += [zero[k] for k in rng.choice(len(zero), 8, replace=False)]
    return pairs


@pytest.mark.parametrize('tag', SETS)
def test_oracle_validated_against_pycmf(tag):
    """The oracle's <Phi|H|Phi>, <Phi|Phi>, <Phi|mu|Phi> agree with pyCMF (where the check was run)."""
    chk = json.loads((DATA / tag / 'result.json').read_text())['checks']
    for v in chk.values():
        assert v < 1e-10


@pytest.mark.parametrize('tag', SETS)
def test_canonical_orbitals_converged(tag):
    mol, st = _states(tag)
    for sf in st:
        assert sf.max_fock_ov < 1e-4, sf.label  # MOM-UHF converges to ~1e-5


@pytest.mark.parametrize('tag', SETS)
def test_closed_formula_overlap_first_order(tag):
    """Worked example S^PQ = S_IJ [sum t z z + 1/2 sum tbar z z] for every nonzero-overlap pair."""
    mol, st = _states(tag)
    o = _oracle(tag)
    n = len(st)
    s = mol.intor_symmetric('int1e_ovlp')
    done = 0
    for i in range(n):
        for j in range(n):
            try:
                v = wick_pair.overlap_first_order(s, st[i], st[j])
            except wick_pair.ZeroOverlap:
                continue
            assert abs(v - o['S'][i, n + j]) < 1e-10, (st[i].label, st[j].label)
            done += 1
    assert done > 1000


@pytest.mark.slow
@pytest.mark.parametrize('tag', SETS)
def test_all_blocks_vs_oracle(tag):
    """S, H, M in the PP, PQ, QP, QQ blocks from the Wick engine == exact FCI-space values."""
    mol, st = _states(tag)
    o = _oracle(tag)
    n = len(st)
    sys_ = wick_pair.System(mol)
    off = {'P': 0, 'Q': n}
    tol = {'S': 1e-11, 'H': 1e-9, 'M': 1e-10}
    nzero = 0
    for i, j in _sample_pairs(sys_, st, np.random.default_rng(5)):
        nzero += _is_zero(sys_, st[i], st[j])
        el = wick_pair.pair_elements(sys_, st[i], st[j])
        for (x, blk), v in el.items():
            r, c = off[blk[0]] + i, off[blk[1]] + j
            ref = o['M'][:, r, c] if x == 'M' else o[x][r, c]
            assert np.abs(v - ref).max() < tol[x], (tag, st[i].label, st[j].label, x, blk, v, ref)
    assert nzero >= 8


@pytest.mark.parametrize('tag', SETS)
def test_models_reproduce_oracle(tag):
    """models.py with the oracle matrices reproduces the oracle's own bare/ovl_sym/psi/ext results."""
    res = json.loads((DATA / tag / 'result.json').read_text())
    o = _oracle(tag)
    f = np.load(DATA / tag / 'fci_overlaps.npz')
    n = len(o['S']) // 2
    for name in ('bare', 'ovl_sym', 'psi', 'ext'):
        r = models.evaluate(
            name,
            o['S'],
            o['H'],
            o['M'],
            o['energies'][:n],
            f['ov_fci'],
            f['fci_e_eV'],
            f['fci_mu'],
            f['fci_s2'],
            float(f['lindep']),
        )
        ref = {tuple(x['fci_roots']): x for x in res['models'][name]['rows']}
        for row in r['rows']:
            x = ref[tuple(row['fci_roots'])]
            if x['overlap2'] > 0.5:
                assert abs(row['e'] - x['e']) < 1e-6 and abs(row['mu'] - x['mu']) < 1e-6, (name, row, x)


def test_pt2_models_never_read_qq():
    """The truncated models do not use the QQ block (so --no-qq runs are exact for them)."""
    o = _oracle('O2B')
    n = len(o['S']) // 2
    S, H, M = o['S'].copy(), o['H'].copy(), o['M'].copy()
    for X in (S, H):
        X[n:, n:] = np.nan
    M[:, n:, n:] = np.nan
    for name in ('bare', 'ovl_sym', 'pt2_half', 'pt2_ovl'):
        a = models.build(name, S, H, M, o['energies'][:n])
        b = models.build(name, o['S'], o['H'], o['M'], o['energies'][:n])
        for x, y in zip(a, b):
            assert np.allclose(x, y)


@pytest.mark.parametrize('tag,expected', [('O2B', (1.2, 0.0)), ('OB', (1.0, 1.0)), ('HF', (1.0, 1.0))])
def test_driver_picks_amplitude_scaling(tag, expected):
    """The three BH sets share one input.json: the driver must read amplitude_scaling.json."""
    from pycmf.mol.noci_pt import driver

    _, _, _, meta = driver.load(DATA / 'input.json', DATA / tag)
    assert (meta['c_os'], meta['c_ss']) == expected
