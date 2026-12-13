"""Exercise: a fast closed formula for H^PQ_IJ = <Phi_I| H T_J |Phi_J> (nonzero-overlap pairs).

The general engine evaluates 30 two-body einsum terms per pair in the AO basis.  Derive and implement
the specialised formula in the Thouless frame of the ket (report Sec. 4.3):

    H^PQ_IJ = S_IJ <Phi_J| e^{Z+} H T_J |Phi_J>,   z = Y X^-1 per spin

Suggested route: transform the AO integrals once per pair to the (non-unitary) "dressed" orbitals
    creators   a+_a -> a+_a + sum_i z_ai a+_i        annihilators a_i -> a_i - sum_a z_ai a_a
so that the expression becomes a single-reference CC-energy-like contraction <0| H~ T_J |0>:
  terms with the dressed Fock matrix f~_ia and the dressed two-electron integrals <ij||ab>~.
Check the diagonal I = J (z = 0) first: H^PQ_II = sum t (ia|jb)-type MP2-like energy.

Acceptance: max |fast - engine| < 1e-10 over all nonzero-overlap BH pairs, and faster than the engine.
run:  python 05_exercise_fast_hpq.py
"""

import json
import time
from pathlib import Path

from pyscf import gto

from pycmf.mol.noci_pt import amplitudes, wick_pair


def h_pq_fast(sys, bra, ket):
    """YOUR IMPLEMENTATION.  sys: wick_pair.System (S, h, eri in AO, enuc); bra, ket: StateFunction.
    Raise wick_pair.ZeroOverlap for singular X (use wick_pair.thouless_frame)."""
    raise NotImplementedError


if __name__ == '__main__':
    DATA = Path(__file__).resolve().parents[2] / 'tests' / 'noci_pt' / 'data' / 'BH-VDZ'
    mol = gto.M(**json.loads((DATA / 'input.json').read_text())['molecule'], verbose=0)
    st = amplitudes.load_state_functions(mol, DATA / 'OB' / 'basis_orbitals.npz', 1.0, 1.0)
    sys_ = wick_pair.System(mol)
    worst, t_fast, t_eng, n = 0.0, 0.0, 0.0, 0
    for i in range(0, len(st), 3):
        for j in range(0, len(st), 3):
            t0 = time.time()
            try:
                v = h_pq_fast(sys_, st[i], st[j])
            except wick_pair.ZeroOverlap:
                continue
            except NotImplementedError:
                raise SystemExit('h_pq_fast is not implemented yet: that is the exercise.')
            t1 = time.time()
            ref = wick_pair.hamiltonian_first_order(sys_, st[i], st[j])
            t2 = time.time()
            worst = max(worst, abs(v - ref))
            t_fast += t1 - t0
            t_eng += t2 - t1
            n += 1
    print(f'{n} pairs: max |fast - engine| = {worst:.1e}   time fast {t_fast:.2f} s, engine {t_eng:.2f} s')
    print('PASS' if worst < 1e-10 else 'FAIL')
