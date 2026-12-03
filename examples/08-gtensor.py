#!/usr/bin/env python
'''
Electronic g-tensor of the H2O+ radical cation from OBMP2.

The g-tensor describes the Zeeman interaction H = μ_B B·g·S in
electron paramagnetic resonance (EPR).  Δg = g - g_e collects the
relativistic mass correction (RMC), the diamagnetic spin-orbit gauge
term (DSO) and the paramagnetic spin-orbit/orbital-Zeeman response (PSO),
the last one evaluated with OBMP2 orbitals and orbital energies.

H2O+ (2B1) is used because its ground state is orbitally non-degenerate.
Radicals with an (almost) degenerate ground state, such as OH (2Pi), have
a first-order orbital angular momentum and are outside the reach of the
second-order (perturbative) g-tensor.

Demonstrates both 1-electron Breit-Pauli SOC and the spin-orbit
mean-field (SOMF) approximation for the 2-electron SOC.
'''

import numpy
from pyscf import gto, scf
import pycmf

# Molecule in the yz plane; the singly occupied orbital is O 2p_x
mol = gto.M(
    atom='O 0 0 0; H 0 0.7880 -0.5463; H 0 -0.7880 -0.5463',
    basis='cc-pvdz',
    charge=1,
    spin=1,
    verbose=4,
)
mf = scf.UHF(mol).run()
mp = pycmf.OBMP2(mf).run()

for label, kw in (('1e SOC, uncoupled', {'cphf': False}),
                  ('1e SOC, coupled-perturbed', {}),
                  ('SOMF (1e + 2e SOC), coupled-perturbed', {'somf': True})):
    r = mp.g_tensor(verbose=0, **kw)
    print(f'{label:40s} Δg (ppt) x,y,z = {numpy.diag(r.dg) * 1e3}')
