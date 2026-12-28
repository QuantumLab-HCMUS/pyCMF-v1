'''DF error of the SSPCM n->pi* shift: formaldehyde (QUEST CC3/aug-cc-pVTZ structure,
quest/xyz), aug-cc-pVDZ, ROSS-OBMP2, gas and water (IEF-PCM, non-equilibrium), exact
integrals against DF (aug-cc-pvdz-ri) in the correlation part.

Usage: python df_check.py -> acetone/df_check.json
'''
import json
import os
import warnings

from pyscf import gto, scf

import pycmf
from pycmf.mol import solvation
from pycmf.mol.roexcited import ROSSOBMP2

warnings.simplefilter('ignore')
EV = 27.211386
here = os.path.dirname(os.path.abspath(__file__))
xyz = os.path.join(here, 'formaldehyde_1.xyz')   # QUEST geometry (Loos et al.)
atom = '\n'.join(ln for ln in open(xyz).read().split('\n')[2:] if ln.strip())
mol = gto.M(atom=atom, basis='aug-cc-pvdz', verbose=0, max_memory=2000)
mf = scf.RHF(mol).run(conv_tol=1e-11)
nocc = mol.nelectron // 2
h = nocc - 1                          # n_O; particle: pi*, by overlap with the cc-pVDZ LUMO
mol_s = gto.M(atom=atom, basis='cc-pvdz', verbose=0)
rs = scf.RHF(mol_s).run(conv_tol=1e-10)
ov = abs(mf.mo_coeff[:, nocc:].T.dot(gto.intor_cross('int1e_ovlp', mol, mol_s)).dot(rs.mo_coeff[:, nocc]))
p = nocc + int(ov.argmax())
sol = solvation.SSPCM(mol, method='IEF-PCM', solvent='water')
res = {'nao': mol.nao, 'hole_particle': [h, p], 'pistar_overlap': float(ov.max())}
for tag, df in (('exact', False), ('df', True)):
    d = {}
    for env in ('gas', 'water'):
        gs = pycmf.OBMP2(mf)
        if df:
            gs.density_fit('aug-cc-pvdz-ri')
        gs.verbose, gs.conv_tol = 0, 1e-10
        if env == 'water':
            gs.with_solvent = sol
        gs.kernel()
        ex = ROSSOBMP2(mf, h, p, max_cycle=600)
        if df:
            ex.mp.density_fit('aug-cc-pvdz-ri')
        ex.verbose, ex.conv_tol = 0, 1e-10
        if env == 'water':
            ex.with_solvent = sol.nonequilibrium(gs.make_rdm1())
        ex.kernel()
        d[env] = {'e_gs': gs.e_tot, 'omega_eV': (ex.e_tot - gs.e_tot) * EV,
                  'converged': [bool(gs.converged), bool(ex.converged)]}
        print(tag, env, d[env], flush=True)
    d['shift_eV'] = d['water']['omega_eV'] - d['gas']['omega_eV']
    res[tag] = d
    print(tag, d, flush=True)
res['d_e_gs_gas_uEh_per_atom'] = 1e6 * (res['df']['gas']['e_gs'] - res['exact']['gas']['e_gs']) / mol.natm
res['d_omega_gas_eV'] = res['df']['gas']['omega_eV'] - res['exact']['gas']['omega_eV']
res['d_shift_eV'] = res['df']['shift_eV'] - res['exact']['shift_eV']
json.dump(res, open(os.path.join(here, 'df_check.json'), 'w'), indent=1)
print(res)
