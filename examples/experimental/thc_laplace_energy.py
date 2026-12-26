'''
Prototype: opposite-spin energy with THC-Laplace against DF-Laplace (not
part of the package).

With the least-squares ISDF factors of pycmf.mol.thc, B^Q_ia ~ sum_P X_iP X_aP
d_PQ, the Laplace matrices of pycmf.mol.laplace become

    P_QQ'(t) = sum_ia B_Q,ia B_Q',ia exp(e_ia t) = (d^T G(t) d)_QQ',
    G_PP'(t) = [sum_i X_iP X_iP' e^{e_i t}] [sum_a X_aP X_aP' e^{-e_a t}],

which costs N_P^2 (o + v + N_aux) per point instead of N_aux^2 o v.  This is
the product that dominates the Laplace correlation potential (by a factor of
about n_q N_aux / N over the other terms).

Measured on p500 (2 threads, water clusters, HF/cc-pVDZ, cc-pvdz-ri, 8 points,
c_thc = 8, 24/12/2026):

    waters  o   naux  npt   THC error      DF-Lap  THC-Lap  THC build
    2       10  168   384   0.043 mEh/H2O  0.33 s  0.32 s   1.8 s
    4       20  336   768   0.022          0.65    0.70     14.8
    8       40  672   1536  0.015          1.76    1.63     102.6 (1.6 GB)

The two routes break even near o = 40; THC is cubic, DF-Laplace quartic, so
THC wins beyond that, but the ISDF build of pycmf.mol.thc (pivoted Cholesky
on the full grid, a Python loop over the auxiliary index) dominates and its
memory is N_P x N_grid.

Usage: python thc_laplace_energy.py <number of waters> [c_thc]
'''

import sys
import time

import numpy as np
from pyscf import gto, scf

from pycmf.mol import laplace
from pycmf.mol import thc as thcmod

nw = int(sys.argv[1]) if len(sys.argv) > 1 else 2
cthc = float(sys.argv[2]) if len(sys.argv) > 2 else 8.
w = [('O', (0, 0, 0)), ('H', (0.7572, 0.5865, 0)), ('H', (-0.7572, 0.5865, 0))]
atoms = []
for k in range(nw):
    dx, dy = 3.0 * (k % 4), 3.0 * (k // 4)
    atoms += [(s, (x + dx, y + dy, (k % 2) * 0.3)) for s, (x, y, z) in w]
mol = gto.M(atom=atoms, basis='cc-pvdz', verbose=0, max_memory=1500)
mf = scf.RHF(mol).density_fit('cc-pvdz-ri').run()
n = mol.nelectron // 2
e, c = mf.mo_energy, mf.mo_coeff
nq = 8

t0 = time.time()
e_df = laplace.os_energy(mf.with_df, [e], [c], [n], nq)
t_df = time.time() - t0
t0 = time.time()
th = thcmod.THC(mol, mf.with_df, c_thc=cthc)
t_build = time.time() - t0

t0 = time.time()
x = c.T.dot(th.x)
eo, ev = e[:n], e[n:]
tq, wq, err = laplace.laplace_quadrature(2 * (ev.min() - eo.max()), 2 * (ev.max() - eo.min()), nq)
e_thc = 0.
for t, wt in zip(tq, wq):
    a = x[:n] * np.exp(eo * .5 * t)[:, None]
    b = x[n:] * np.exp(-ev * .5 * t)[:, None]
    p = th.d.T.dot(a.T.dot(a) * b.T.dot(b)).dot(th.d)
    e_thc -= wt * np.dot(p.ravel(), p.ravel())
t_thc = time.time() - t0
print('waters %d  o %d  naux %d  npt %d  E_os DF %.8f  THC %.8f  (%.3f mEh/water)  '
      'DF-Laplace %.2f s  THC-Laplace %.2f s  THC build %.1f s'
      % (nw, n, mf.with_df.get_naoaux(), th.npt, e_df, e_thc, (e_thc - e_df) * 1e3 / nw,
         t_df, t_thc, t_build))
