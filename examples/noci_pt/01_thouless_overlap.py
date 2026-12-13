"""Example 1: the first-order overlap S^PQ_IJ = <Phi_I|T_J Phi_J> by hand (report Sec. 4.2).

Steps for one pair of BH/cc-pVDZ O2BMP2 determinants:
  1. X = B^T S A, Y = V^T S A, z = Y X^-1 per spin (Thouless frame of the bra in the ket basis)
  2. S^PQ = det X_a det X_b [ sum t^ab z^a z^b + 1/2 sum_s tbar^ss z^s z^s ]
  3. compare with the general Wick engine and with the exact FCI oracle.

run:  python 01_thouless_overlap.py
"""

import json
from pathlib import Path

import numpy as np
from pyscf import gto

from pycmf.mol.noci_pt import amplitudes, wick_pair

DATA = Path(__file__).resolve().parents[2] / 'tests' / 'noci_pt' / 'data' / 'BH-VDZ'
cfg = json.loads((DATA / 'input.json').read_text())
mol = gto.M(**cfg['molecule'], verbose=0)
st = amplitudes.load_state_functions(mol, DATA / 'O2B' / 'basis_orbitals.npz', c_os=1.2, c_ss=0.0)
S = mol.intor_symmetric('int1e_ovlp')
I, J = 0, 5  # ground state and one excited determinant
bra, ket = st[I], st[J]
print(f'pair {bra.label} | {ket.label}')

tot, dets, z = 0.0, [], []
for s in (0, 1):
    n = ket.nocc[s]
    A = bra.coeff[s][:, : bra.nocc[s]]  # bra occupied
    B, V = ket.coeff[s][:, :n], ket.coeff[s][:, n:]
    X, Y = B.T @ S @ A, V.T @ S @ A
    print(f'spin {s}: singular values of X = {np.linalg.svd(X, compute_uv=False).round(4)}')
    dets.append(np.linalg.det(X))
    z.append(Y @ np.linalg.inv(X))
for (x, y), t in ket.tensors.items():  # O2B: only the opposite-spin block (0, 1)
    tot += (0.5 if x == y else 1.0) * np.einsum('iajb,ai,bj->', t, z[x], z[y])
by_hand = dets[0] * dets[1] * tot

engine = wick_pair.pair_elements(wick_pair.System(mol), bra, ket, ('PQ',), ('S',))[('S', 'PQ')]
o = np.load(DATA / 'O2B' / 'matrices_2N.npz')
n = len(st)
print(f'S_IJ = {dets[0] * dets[1]:.6f}')
print(f'S^PQ by hand   {by_hand:+.12e}')
print(f'S^PQ engine    {engine:+.12e}')
print(f'S^PQ FCI       {o["S"][I, n + J]:+.12e}')
