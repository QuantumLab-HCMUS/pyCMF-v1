"""H2O/6-31G (5 alpha + 5 beta electrons) with real O2BMP2 / OBMP2 / MOM-HF states: every pair, every
block, against the exact FCI oracle (data/H2O-631G, made with scripts/make_basis.py + oracle_fci.py)."""

import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto

from pycmf.mol.noci_pt import amplitudes, wick_pair

DATA = Path(__file__).resolve().parent / 'data' / 'H2O-631G'
SC = {'O2B': (1.2, 0.0), 'OB': (1.0, 1.0), 'HF': (1.0, 1.0)}


@pytest.mark.slow
@pytest.mark.parametrize('tag', list(SC))
def test_full_matrices_vs_oracle(tag):
    d = DATA / tag
    if not (d / 'matrices_2N.npz').exists():
        pytest.skip('oracle data missing')
    mol = gto.M(**json.loads((d / 'input.json').read_text())['molecule'], verbose=0)
    st = amplitudes.load_state_functions(mol, d / 'basis_orbitals.npz', *SC[tag])
    o = np.load(d / 'matrices_2N.npz')
    S, H, M = wick_pair.build_matrices(wick_pair.System(mol), st)
    assert abs(S - o['S']).max() < 1e-11
    assert abs(H - o['H']).max() < 1e-9
    assert abs(M - o['M']).max() < 1e-10
    sys_ = wick_pair.System(mol)
    zero = sum(
        any(x is not None for x in wick_pair._singular_columns(sys_, a, b, 1e-2)) for a in st for b in st
    )
    assert zero > 0
