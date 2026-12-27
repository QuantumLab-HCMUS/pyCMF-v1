"""Size of the exact ground state of H_OBDF in the HF (OBMP2 natural) and in the SPA-OO orbital basis.

    python check_fci_support.py SYSTEM R NCAS          (SYSTEM: H4, H6, N2; as run_spa_sparse_adapt.py)

Prints, for each basis, the number of determinants with |c| above 1e-8, 1e-4 and 1e-3 and the number of
determinants that carry 1 - 1e-3 and 1 - 1e-5 of the weight. It explains the `ndet` column of
run_spa_sparse_adapt.py: the determinant count of the converged ADAPT state is that of the exact state in
the orbital basis used.
"""

import sys

import numpy as np
from pyscf import fci, gto, scf

import pycmf
from pycmf.qcsolver import spa
from pycmf.qcsolver.mapping import obdf_integrals

name, R, ncas = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
if name in ('H4', 'H6'):
    nat = int(name[1:])
    atoms, nelecas = [('H', (0, 0, R * i)) for i in range(nat)], nat
elif name == 'N2':
    atoms, nelecas = [('N', (0, 0, 0)), ('N', (0, 0, R))], 6
else:
    raise SystemExit('SYSTEM must be H4, H6 or N2')

mol = gto.M(atom=atoms, basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-11)
mp = pycmf.OBMP2(mf, verbose=0)
mp.max_cycle = 300
mp.kernel()
obdf = spa.obdf_active_space(mp, ncas=ncas, nelecas=nelecas)
h1, h2, ec, nelec = obdf_integrals(obdf)
m = spa.SPAOO.from_obdf(obdf)
m.verbose = 0
m.kernel()

print('%s R=%.2f OBDF(%de,%do)' % (name, R, nelecas, ncas))
print('  basis      E_FCI            |c|>1e-8  >1e-4  >1e-3 | dets for weight 1-1e-3, 1-1e-5')
for label, (g1, g2, gc) in {'HF': (h1, h2, ec), 'SPA-OO': (m.h1, m.h2, m.e_core)}.items():
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-12
    e, c = solver.kernel(g1, g2, ncas, nelec)
    a = abs(c.ravel())
    cum = np.cumsum(np.sort(a**2)[::-1])
    n3, n5 = np.searchsorted(cum, 1 - 1e-3) + 1, np.searchsorted(cum, 1 - 1e-5) + 1
    print(
        '  %-8s %14.8f   %8d %6d %6d | %6d %6d'
        % (label, e + gc, (a > 1e-8).sum(), (a > 1e-4).sum(), (a > 1e-3).sum(), n3, n5)
    )
