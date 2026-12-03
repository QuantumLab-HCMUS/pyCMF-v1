#!/usr/bin/env python
'''
Electronic g-tensor of the OH radical from OBMP2.

The g-tensor describes the Zeeman interaction H = β_e B·g·S in
electron paramagnetic resonance (EPR).  OBMP2 improves the excitation
denominators in the sum-over-states expression through orbital
optimization, giving correlation-corrected g-values.

Demonstrates both 1-electron Breit-Pauli SOC and the spin-orbit
mean-field (SOMF) approximation for the 2-electron SOC.
'''

from pyscf import gto, scf
import pycmf
from pycmf.properties.gtensor import g_tensor, GE

# OH radical (²Π ground state)
mol = gto.M(
    atom='O 0 0 0; H 0 0 0.97',
    basis='cc-pvdz',
    spin=1,
    verbose=4,
)
mf = scf.UHF(mol).run()
mp = pycmf.OBMP2(mf).run()

# --- 1e SOC only ---
print('\n' + '='*50)
print('  g-tensor with 1-electron SOC only')
print('='*50)
result_1e = g_tensor(mp, somf=False)

print(f'\ng_iso       = {result_1e.g_iso:.6f}')
print(f'g_principal = {result_1e.g_principal}')
dg = (result_1e.g_principal - GE) * 1e6
print(f'Δg (ppm)    = [{dg[0]:.0f}, {dg[1]:.0f}, {dg[2]:.0f}]')

# --- With SOMF ---
print('\n' + '='*50)
print('  g-tensor with SOMF (1e + 2e SOC)')
print('='*50)
result_somf = g_tensor(mp, somf=True)

print(f'\ng_iso       = {result_somf.g_iso:.6f}')
print(f'g_principal = {result_somf.g_principal}')
dg = (result_somf.g_principal - GE) * 1e6
print(f'Δg (ppm)    = [{dg[0]:.0f}, {dg[1]:.0f}, {dg[2]:.0f}]')

# --- Compare ---
print('\n' + '='*50)
print('  Comparison')
print('='*50)
r = abs(result_somf.g_principal[2] - GE) / abs(result_1e.g_principal[2] - GE)
print(f'SOMF/1e ratio (Δg_⊥) = {r:.3f}')
print(f'2e SOC screens the 1e by {(1-r)*100:.0f}%')
print(f'\nExperimental: g_⊥ ≈ 2.0084, g_∥ ≈ 2.0023')
