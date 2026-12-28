"""Geometry optimisation benchmark: HF, MP2, OBMP2, OO-MP2 vs CCSD(T), cc-pVDZ, all electrons.

Gradients: HF, MP2, CCSD(T) analytic (PySCF); OBMP2 analytic (obmp2_grad, Lagrangian/Z-vector);
OO-MP2 = derivative at fixed connected orbitals (exact for a variational energy, see
oomp2_check.py), central differences 1e-4 bohr.  Orbitals of OBMP2/OO-MP2 are followed from
one geometry to the next.  Optimiser: BFGS (scipy) on Cartesian coordinates, max |g| < 1e-5.

Usage: python bench_geom.py METHOD MOLECULE    -> results/METHOD_MOLECULE.json (skipped if done)
"""
import json
import os
import sys
import time

import numpy as np
import scipy.optimize
from pyscf import cc, gto, mp, scf

import pycmf
from obmp2_grad import OBMP2Gradient

BASIS = 'cc-pvdz'
GTOL = 1e-5
MOLS = {
    'H2O': 'O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
    'NH3': 'N 0 0 0.11; H 0 0.94 -0.26; H 0.814 -0.47 -0.26; H -0.814 -0.47 -0.26',
    'CH4': 'C 0 0 0; H 0.63 0.63 0.63; H -0.63 -0.63 0.63; H -0.63 0.63 -0.63; H 0.63 -0.63 -0.63',
    'HF': 'H 0 0 0; F 0 0 0.92',
    'N2': 'N 0 0 0; N 0 0 1.10',
    'CO': 'C 0 0 0; O 0 0 1.13',
    'HCN': 'H 0 0 -1.07; C 0 0 0; N 0 0 1.16',
    'C2H2': 'H 0 0 -1.66; C 0 0 -0.60; C 0 0 0.60; H 0 0 1.66',
    'H2CO': 'C 0 0 0; O 0 0 1.21; H 0 0.94 -0.59; H 0 -0.94 -0.59',
    'F2': 'F 0 0 0; F 0 0 1.41',
    'C2H4': 'C 0 0 0.67; C 0 0 -0.67; H 0 0.92 1.24; H 0 -0.92 1.24; H 0 0.92 -1.24; H 0 -0.92 -1.24',
    'CO2': 'O 0 0 -1.16; C 0 0 0; O 0 0 1.16',
}


def connect(c0, mol):
    s = mol.intor('int1e_ovlp')
    w, u = np.linalg.eigh(c0.T @ s @ c0)
    return c0 @ (u * w**-0.5) @ u.T


class Method:
    def __init__(self, name):
        self.name = name
        self.prev = None          # orbitals to follow (OBMP2 / OO-MP2)
        self.timing = []

    def __call__(self, mol):
        t0 = time.time()
        e, g = getattr(self, self.name.replace('-', '').replace('(', '').replace(')', ''))(mol)
        self.timing.append(time.time() - t0)
        return e, g

    def HF(self, mol):
        mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
        return mf.e_tot, mf.nuc_grad_method().kernel()

    def MP2(self, mol):
        mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
        m = mp.MP2(mf).run()
        return m.e_tot, m.nuc_grad_method().kernel()

    def CCSDT(self, mol):
        from pyscf.grad import ccsd_t as ccsd_t_grad
        mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
        mcc = cc.CCSD(mf)
        mcc.conv_tol, mcc.conv_tol_normt = 1e-10, 1e-8
        mcc.kernel()
        e_t = mcc.ccsd_t()
        g = ccsd_t_grad.Gradients(mcc).kernel()
        return mcc.e_tot + e_t, g

    def OBMP2(self, mol):
        mf = scf.RHF(mol)
        if self.prev is None:
            mf.run(conv_tol=1e-12)
            c, e, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
        else:
            c, e, occ = connect(self.prev[0], mol), self.prev[1], self.prev[2]
        m = pycmf.OBMP2(mf, mo_coeff=c, mo_occ=occ)
        m.mo_energy = np.array(e)
        m.conv_tol, m.conv_tol_grad, m.max_cycle, m.verbose = 1e-12, 1e-8, 300, 0
        m.kernel()
        if not m.converged:
            raise RuntimeError('OBMP2 not converged')
        self.prev = (m.mo_coeff, m.mo_energy, m.mo_occ)
        gobj = OBMP2Gradient(m)
        g = gobj.kernel()
        self.zinfo = gobj.info
        return m.e_tot, g

    def OOMP2(self, mol):
        mf = scf.UHF(mol)
        if self.prev is None:
            mf.run(conv_tol=1e-12)
            c, e, occ = mf.mo_coeff, None, mf.mo_occ
        else:
            c = np.array([connect(x, mol) for x in self.prev[0]])
            e, occ = self.prev[1], self.prev[2]
        m = pycmf.OODH(mf, xc='HF', ac=1., mo_coeff=c, mo_occ=occ, conv_tol=1e-12,
                       conv_tol_grad=1e-8, max_cycle=300, verbose=0)
        if e is not None:
            m.mo_energy = e
        m.kernel()
        if not m.converged:
            raise RuntimeError('OO-MP2 not converged')
        self.prev = (m.mo_coeff, m.mo_energy, m.mo_occ)
        nocc = [int(np.count_nonzero(o > 0)) for o in m.mo_occ]
        x0 = mol.atom_coords()
        g = np.zeros_like(x0)
        h = 1e-4
        for a in range(mol.natm):
            for k in range(3):
                es = []
                for sgn in (1, -1):
                    x = x0.copy()
                    x[a, k] += sgn * h
                    m1 = mol.set_geom_(x, unit='Bohr', inplace=False)
                    cc_ = [connect(ci, m1) for ci in m.mo_coeff]
                    mm = pycmf.OODH(scf.UHF(m1), xc='HF', ac=1., mo_coeff=np.array(cc_),
                                    mo_occ=m.mo_occ, verbose=0)
                    es.append(mm.build(list(m.mo_energy), cc_, nocc).e_tot)
                g[a, k] = (es[0] - es[1]) / (2 * h)
        return m.e_tot, g


def internal(mol):
    '''Bond lengths (A) and angles (deg) from covalent radii.'''
    x = mol.atom_coords(unit='Angstrom')
    sym = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    rcov = {'H': .31, 'C': .76, 'N': .71, 'O': .66, 'F': .57}       # A (Cordero et al. 2008)
    r = [rcov[s] for s in sym]
    bonds, angles = {}, {}
    nb = {i: [] for i in range(mol.natm)}
    for i in range(mol.natm):
        for j in range(i + 1, mol.natm):
            d = np.linalg.norm(x[i] - x[j])
            if d < 1.3 * (r[i] + r[j]):
                bonds[f'{sym[i]}{i}-{sym[j]}{j}'] = d
                nb[i].append(j)
                nb[j].append(i)
    for j in range(mol.natm):
        for a in range(len(nb[j])):
            for b in range(a + 1, len(nb[j])):
                i, k = nb[j][a], nb[j][b]
                u, v = x[i] - x[j], x[k] - x[j]
                ang = np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v),
                                                   -1, 1)))
                angles[f'{sym[i]}{i}-{sym[j]}{j}-{sym[k]}{k}'] = ang
    return bonds, angles


def optimize(method_name, mol_name):
    os.makedirs('results', exist_ok=True)
    out = f'results/{method_name}_{mol_name}.json'
    if os.path.exists(out):
        print('done already', out)
        return
    mol0 = gto.M(atom=MOLS[mol_name], basis=BASIS, verbose=0)
    meth = Method(method_name)
    alpha = 1.4                                   # u = x / alpha: Hessian ~ 1 in u
    hist = []

    def fg(u):
        mol = mol0.set_geom_(u.reshape(-1, 3) * alpha, unit='Bohr', inplace=False)
        e, g = meth(mol)
        hist.append((float(e), float(abs(g).max())))
        print(f'  {method_name} {mol_name} step {len(hist):3d} E={e:.10f} max|g|={abs(g).max():.2e}',
              flush=True)
        return e, g.ravel() * alpha

    t0 = time.time()
    res = scipy.optimize.minimize(fg, mol0.atom_coords().ravel() / alpha, jac=True,
                                  method='BFGS',
                                  options=dict(gtol=GTOL * alpha, norm=np.inf, maxiter=300))
    mol = mol0.set_geom_(res.x.reshape(-1, 3) * alpha, unit='Bohr', inplace=False)
    e, g = meth(mol)
    bonds, angles = internal(mol)
    data = dict(method=method_name, molecule=mol_name, basis=BASIS, energy=e,
                max_grad=float(abs(g).max()), converged=bool(abs(g).max() < 2 * GTOL),
                n_eval=len(hist), time=time.time() - t0,
                time_per_eval=float(np.mean(meth.timing)),
                coords_bohr=mol.atom_coords().tolist(), symbols=[mol.atom_symbol(i)
                                                                for i in range(mol.natm)],
                bonds=bonds, angles=angles, history=hist,
                zinfo=getattr(meth, 'zinfo', None))
    json.dump(data, open(out, 'w'), indent=1, default=float)
    print(f'{method_name} {mol_name}: E={e:.10f} max|g|={abs(g).max():.1e} '
          f'{len(hist)} evaluations, {data["time"]:.0f}s; bonds ' +
          ', '.join(f'{k}={v:.4f}' for k, v in bonds.items()))


if __name__ == '__main__':
    optimize(sys.argv[1], sys.argv[2])
