"""Gate-cost and measurement-cost conventions for comparing state-preparation methods.

CNOT model (Jordan-Wigner, block ordering alpha=0..n-1, beta=n..2n-1), stated explicitly:
  spin-orbital single  a^+_p a_q - h.c. :  c1 = 2*|p-q|           (ladder + 2)
  spin-orbital double  a^+_p a^+_q a_r a_s - h.c.: c2 = 13 + 2*(d1 + d2),
                        d1,d2 = #qubits strictly inside the two index pairs (parity ladders)
  spin-adapted singlet single  E_ai - E_ia   = alpha + beta single           -> 2 singles
  spin-adapted product double  E_ai E_bj - h.c. -> its spin-orbital doubles  (4 if i!=j and a!=b,
                        otherwise 2; the alpha-beta term for (ai)=(bj) counted once)
Measurement cost in energy-evaluation equivalents (EEE):
  one pool-gradient element = 2 EEE (parameter-shift pair, convention);
  one pool screening = 2M EEE;  one energy = 1 EEE;  one metric element = 1 EEE.
"""
import numpy as np

def _inside(p, q):
    return max(abs(p - q) - 1, 0)

def driver_cnots(label, n):
    if label[0] == "S":
        _, a, i = label
        return 2 * (2 * abs(a - i))
    if label[0] == "D":
        _, a, i, b, j = label
        tot = 0
        combos = [(0, 0), (1, 1), (0, 1), (1, 0)]
        if (a, i) == (b, j):
            combos = [(0, 1)]
        for s, t in combos:
            if s == t and (a == b or i == j):
                continue
            pa, pi, pb, pj = a + s * n, i + s * n, b + t * n, j + t * n
            tot += 13 + 2 * (_inside(pa, pi) + _inside(pb, pj))
        return tot
    raise ValueError(label)
