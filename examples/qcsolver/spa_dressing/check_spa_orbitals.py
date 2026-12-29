"""Orbital rotation of SPA-OO relative to the reference orbitals of H_OBDF, N2/cc-pVDZ (6e,8o).

    python check_spa_orbitals.py R

Prints |U| (rows: reference orbitals, occupied 0-2, virtual 3-7; columns: SPA-OO orbitals) and the largest
element of the occupied-virtual block.  For N2 that block is < 0.003: SPA-OO only rotates within the
degenerate pi and pi* pairs and mixes sigma* with one extra virtual.
"""

import sys

import numpy as np
import pycmf
from pyscf import gto, scf
from pycmf.qcsolver import spa

R = float(sys.argv[1])
mol = gto.M(atom=[('N', (0, 0, 0)), ('N', (0, 0, R))], basis='cc-pvdz', verbose=0)
mp = pycmf.OBMP2(scf.RHF(mol).run(conv_tol=1e-11), verbose=0)
mp.max_cycle = 300
mp.kernel()
m = spa.SPAOO.from_obdf(spa.obdf_active_space(mp, ncas=8, nelecas=6))
m.verbose = 0
m.kernel()
U = np.asarray(m.u)
np.set_printoptions(precision=2, suppress=True, linewidth=150)
print('pairs', m.pairs)
print(np.abs(U))
print('occupied-virtual block, largest element', np.abs(U[:3, 3:]).max(), np.abs(U[3:, :3]).max())
