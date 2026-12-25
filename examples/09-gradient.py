#!/usr/bin/env python
'''
Analytic nuclear gradient and geometry optimisation (OBMP2, O2BMP2, OBDH, O2BDH).

OBMP2 is not variational, so its gradient is that of a Lagrangian: the multipliers of the
conditions that fbar is diagonal and that its diagonal equals the orbital energies of the
amplitudes are solved from one linear (Z-vector) equation.  The correlation part needs
density fitting (``density_fit()``); the mean field uses exact integrals.  The double
hybrids have no grid response, as PySCF's default DFT gradient.

``nuc_grad_method().as_scanner()`` works with the geometry optimisers of PySCF
(geomeTRIC or PyBerny).
'''

import logging
from pyscf import gto, scf
from pyscf.geomopt.geometric_solver import optimize
import pycmf

logging.getLogger('geometric').setLevel(logging.ERROR)

mol = gto.M(atom='O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47', basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).run()

# gradient of O2BMP2, checked against a finite difference
mp = pycmf.O2BMP2(mf, c_os=1.2).density_fit()
mp.conv_tol_grad = 1e-8
mp.kernel()
de = mp.nuc_grad_method().kernel()
print('O2BMP2 gradient (Eh/Bohr)')
for a in range(mol.natm):
    print('  %-2s %12.7f %12.7f %12.7f' % (mol.atom_symbol(a), *de[a]))

h = 1e-4
e = []
for s in (1, -1):
    c = mol.atom_coords().copy()
    c[0, 2] += s * h
    m = mol.set_geom_(c, unit='Bohr', inplace=False)
    p = pycmf.O2BMP2(scf.RHF(m).run(), c_os=1.2).density_fit()
    p.conv_tol_grad = 1e-8
    e.append(p.kernel())
print('dE/dz(O): analytic %.8f, finite difference %.8f' % (de[0, 2], (e[0] - e[1]) / (2 * h)))

# geometry optimisation with OBMP2 and OBDH (B2PLYP)
for name, method in (('OBMP2', pycmf.OBMP2(mf)), ('OBDH', pycmf.OBDH(mf))):
    method = method.density_fit()
    method.verbose = 0
    method.kernel()
    eq = optimize(method)
    xyz = eq.atom_coords(unit='Angstrom')
    r = ((xyz[1] - xyz[0])**2).sum()**.5
    print('%-6s r(OH) = %.4f A' % (name, r))
