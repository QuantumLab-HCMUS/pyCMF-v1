'''All-trans n-alkanes CnH2n+2: idealised start (C-C 1.53, C-H 1.09 A, tetrahedral
angles, planar zigzag), re-optimised at RHF/6-31G* (density fitting) with geomeTRIC.
Output geom/CnH(2n+2).xyz.

Usage: python make_alkanes.py N
'''
import os
import sys

import numpy
from pyscf import gto, scf
from pyscf.geomopt.geometric_solver import optimize

n = int(sys.argv[1])
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, 'geom', 'C%dH%d.xyz' % (n, 2 * n + 2))
if os.path.exists(out):
    sys.exit()
cc, ch = 1.53, 1.09
half = numpy.radians(109.4712 / 2)
if n == 1:
    t = numpy.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / numpy.sqrt(3)
    atoms = [('C', numpy.zeros(3))] + [('H', ch * v) for v in t]
else:
    # zigzag in the xy plane; sites -1 and n continue the chain (terminal in-plane H)
    def site(i):
        return numpy.array([i * cc * numpy.sin(half), (i % 2) * cc * numpy.cos(half), 0.])
    atoms = [('C', site(i)) for i in range(n)]
    for i in range(n):
        c = site(i)
        nb = [site(i - 1) - c, site(i + 1) - c]
        a, b = (v / numpy.linalg.norm(v) for v in nb)
        m = -(a + b) / numpy.linalg.norm(a + b)
        z = numpy.cross(a, b)
        z /= numpy.linalg.norm(z)
        for s in (1., -1.):
            atoms.append(('H', c + ch * (m * numpy.cos(half) + s * z * numpy.sin(half))))
        if i == 0:
            atoms.append(('H', c + ch * a))
        if i == n - 1:
            atoms.append(('H', c + ch * b))
mol = gto.M(atom=[(s, x.tolist()) for s, x in atoms], basis='6-31g*', verbose=0, max_memory=700)
assert mol.natm == 3 * n + 2
mf = scf.RHF(mol).density_fit()
mol_eq = optimize(mf, maxsteps=100)
mf = scf.RHF(mol_eq).density_fit().run()
assert mf.converged
mol_eq.tofile(out, format='xyz')
print(n, mol_eq.natm, mf.e_tot)
