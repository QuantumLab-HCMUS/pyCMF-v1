"""Example 2: what the Wick engine does symbolically.

Prints the contraction terms of <Phi_I| T_J |Phi_J> and <Phi_I| h T_J |Phi_J> (h one-body), and
the number of terms of every block before and after merging equivalent terms.

Notation of a term:  coef * einsum(expr, tensors..., contractions...)
  tensor ('tJ', x, y)       amplitude block of the ket (x, y spins); 'op1' one-body integrals (AO)
  (G1, s, X, Y)             <a+(X) a(Y)>  creator to the left   = (S C_X)^T P^T (S C_Y)
  (G2, s, Y, X)             <a(Y) a+(X)>  annihilator to the left
  spaces Io/Iv bra occupied/virtual, Jo/Jv ket occupied/virtual, ao dual AO functions.
For a nonzero-overlap pair G1(Jv, Jo) is exactly the Thouless z of example 1.

run:  python 02_wick_terms.py
"""

from pycmf.mol.noci_pt import wick

for op in (None, 'op1'):
    print(f'\n<Phi_I| {op or "1"} T_J |Phi_J> / S_IJ :')
    for t in wick.compile_terms(False, op, True):
        print(f'  {t.coef:+.3f}  {t.expr:28s} ' + '  '.join(f'{k}' for k, _ in t.contr))

print('\nterms per block (merged by tensor symmetries):')
for bt, kt, name in ((False, False, 'PP'), (False, True, 'PQ'), (True, True, 'QQ')):
    print(
        f'  {name}:  S {len(wick.compile_terms(bt, None, kt)):4d}   one-body {len(wick.compile_terms(bt, "op1", kt)):4d}'  # noqa: E501
        f'   two-body {len(wick.compile_terms(bt, "op2", kt)):4d}'
    )
