'''n->pi* (HOMO n_O -> pi*_CO) vertical excitation of acetone in the gas phase and
in water (SSPCM, IEF-PCM, PySCF water: eps 78.36, eps_inf 1.776; ground state
equilibrium, excited state non-equilibrium referred to the ground-state density).
ROSS open-shell singlet with HF (c_os = c_ss = 0), OBMP2 and O2BMP2 (c_os 1.2).
Correlation part with density fitting (aug-cc-pvdz-ri).
Structure: O2BMP2 (c_os 1.2)/cc-pVDZ optimisation (DF in the correlation part) with the analytic gradient,
from an idealised C2v start.  Excitations: aug-cc-pVDZ.
Experiment (gas -> water, band centres, 293 K): +1785 cm-1 = +0.221 eV,
I. Renge, J. Phys. Chem. A 113, 10678 (2009).

Usage: python run_acetone.py -> acetone/acetone.json
'''
import json
import os
import warnings

from pyscf import gto, scf, symm
from pyscf.geomopt.geometric_solver import optimize

import pycmf
from pycmf.mol import solvation
from pycmf.mol.roexcited import ROSSOBMP2

warnings.simplefilter('ignore')
EV = 27.211386
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, 'acetone.json')
res = json.load(open(out)) if os.path.exists(out) else {}

if 'coords_ang' not in res:
    start = '''C 0 0 0; O 0 0 1.21; C 0 1.29 -0.76; C 0 -1.29 -0.76
               H 0 2.15 -0.09; H 0.88 1.33 -1.41; H -0.88 1.33 -1.41
               H 0 -2.15 -0.09; H 0.88 -1.33 -1.41; H -0.88 -1.33 -1.41'''
    mol = gto.M(atom=start, basis='cc-pvdz', verbose=0, max_memory=1500)
    mp = pycmf.O2BMP2(scf.RHF(mol).run(conv_tol=1e-11), c_os=1.2).density_fit()
    mp.conv_tol, mp.conv_tol_grad, mp.verbose = 1e-10, 1e-6, 0
    mol_eq = optimize(mp, maxsteps=100, convergence_set='GAU_TIGHT')
    mp = pycmf.O2BMP2(scf.RHF(mol_eq).run(conv_tol=1e-11), c_os=1.2).density_fit()
    mp.conv_tol, mp.conv_tol_grad, mp.verbose = 1e-10, 1e-6, 0
    mp.kernel()
    res.update(geometry='O2BMP2(c_os=1.2)/cc-pVDZ, DF in the correlation part',
               symbols=[mol_eq.atom_symbol(i) for i in range(mol_eq.natm)],
               coords_ang=mol_eq.atom_coords(unit='Ang').tolist(),
               max_grad=float(abs(mp.nuc_grad_method().kernel()).max()))
    json.dump(res, open(out, 'w'), indent=1)

mol = gto.M(atom=list(zip(res['symbols'], res['coords_ang'])), basis='aug-cc-pvdz',
            verbose=0, max_memory=1800)
mf = scf.RHF(mol).run(conv_tol=1e-11)
# hole: HOMO (n_O); particle: the pi* orbital, i.e. the aug-cc-pVDZ virtual with the largest
# overlap with the cc-pVDZ RHF LUMO (the lowest aug virtuals are diffuse, the LUMO is 3s-like)
nocc = mol.nelectron // 2
h = nocc - 1
mol_s = gto.M(atom=list(zip(res['symbols'], res['coords_ang'])), basis='cc-pvdz', verbose=0)
rs = scf.RHF(mol_s).run(conv_tol=1e-10)
ov = abs(mf.mo_coeff[:, nocc:].T.dot(gto.intor_cross('int1e_ovlp', mol, mol_s)).dot(rs.mo_coeff[:, nocc]))
p = nocc + int(ov.argmax())
res['pistar_overlap'] = float(ov.max())
molsym = mol.copy()
molsym.symmetry = True
molsym.build()
lab = symm.label_orb_symm(molsym, molsym.irrep_name, molsym.symm_orb, mf.mo_coeff,
                           check=False)   # optimised C2v structure, symmetric to ~1e-5
res['hole_particle'] = [h, p, str(lab[h]), str(lab[p]), str(lab[nocc])]
sol = solvation.SSPCM(mol, method='IEF-PCM', solvent='water')
res['eps'] = [sol.eps, sol.eps_optical]
for name, kw in (('HF', {'c_os': 0., 'c_ss': 0.}), ('OBMP2', {}),
                 ('O2BMP2', {'c_os': 1.2, 'c_ss': 0.})):
    if name in res:
        continue
    d = {}
    for env in ('gas', 'water'):
        gs = pycmf.OBMP2(mf, **kw).density_fit('aug-cc-pvdz-ri')
        gs.verbose, gs.conv_tol = 0, 1e-10
        if env == 'water':
            gs.with_solvent = sol
        gs.kernel()
        ex = ROSSOBMP2(mf, h, p, **kw)
        ex.mp.density_fit('aug-cc-pvdz-ri')
        ex.verbose, ex.conv_tol = 0, 1e-10
        if env == 'water':
            ex.with_solvent = sol.nonequilibrium(gs.make_rdm1())
        ex.kernel()
        assert gs.converged and ex.converged, (name, env)
        d[env] = {'e_gs': gs.e_tot, 'e_ex': ex.e_tot, 'omega_eV': (ex.e_tot - gs.e_tot) * EV}
    d['shift_eV'] = d['water']['omega_eV'] - d['gas']['omega_eV']
    res[name] = d
    print(name, d, flush=True)
    json.dump(res, open(out, 'w'), indent=1)
