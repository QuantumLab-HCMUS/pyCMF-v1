'''Exact three-body vs truncated ensemble downfolding.
    python run3.py SYSTEM variants R1,R2,... out.json
variant = <rhf|cas>:<exact3|drop3>[:s][:ns]
SYSTEM: HF (6-31G, FCI) or N2 (cc-pVDZ, DMRG reference from dmrg_n2_ccpvdz.json)
'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import fci, gto, lib, mcscf, scf

from obdf2 import Downfold
from obdf3 import ActiveSpace, build_exact, build_order3, sym_eigh
from pyscf import symm

warnings.simplefilter('ignore')
lib.num_threads(2)
SYS = {'HF': dict(geom='F 0 0 0; H 0 0 %.4f', basis='6-31g', ncore=1, ncas=5, nel=8, symm='C2v',
                  irrep_nelec={'A1': 6, 'B1': 2, 'B2': 2},
                  cas_irrep={'A1': 3, 'B1': 1, 'B2': 1}, core_irrep={'A1': 1}),
       'N2': dict(geom='N 0 0 0; N 0 0 %.4f', basis='cc-pvdz', ncore=4, ncas=6, nel=6, symm='D2h',
                  cas_irrep={'Ag': 1, 'B1u': 1, 'B2u': 1, 'B3u': 1, 'B2g': 1, 'B3g': 1},
                  core_irrep={'Ag': 2, 'B1u': 2},
                  irrep_nelec={'Ag': 6, 'B1u': 4, 'B2u': 2, 'B3u': 2}),
       'N2s': dict(geom='N 0 0 0; N 0 0 %.4f', basis='6-31g', ncore=4, ncas=6, nel=6)}
SYS['N2fc'] = dict(SYS['N2'], nfrozen=2)
SYS['HFdz'] = dict(SYS['HF'], basis='cc-pvdz', nfrozen=1)
SYS['F2fc'] = dict(geom='F 0 0 0; F 0 0 %.4f', basis='cc-pvdz', ncore=8, ncas=2, nel=2, symm='D2h',
                   cas_irrep={'Ag': 1, 'B1u': 1},
                   core_irrep={'Ag': 2, 'B1u': 2, 'B2u': 1, 'B3u': 1, 'B2g': 1, 'B3g': 1},
                   irrep_nelec={'Ag': 6, 'B1u': 4, 'B2u': 2, 'B3u': 2, 'B2g': 2, 'B3g': 2}, nfrozen=2)
HERE = os.path.dirname(os.path.abspath(__file__))
DMRG_F2 = os.path.join(HERE, 'dmrg_f2_ccpvdz.json')
DMRG_N2FC = os.path.join(HERE, 'dmrg_n2fc_ccpvdz.json')
DMRG = os.path.join(HERE, 'dmrg_n2_ccpvdz.json')
# frozen-core FCI, N2/cc-pVDZ (Larsen et al. 2000, as tabulated in Li & Evangelista,
# JCP 144, 164114 (2016), Table III)
FCI_N2FC = {0.9525: -109.167573, 1.0679: -109.270384, 1.1208: -109.278339,
            1.1737: -109.271915, 1.2700: -109.238397, 1.4288: -109.160305,
            1.5875: -109.086211, 1.7463: -109.03031, 1.9050: -108.99481}


def setup(name, r, cache):
    sd = SYS[name]
    mol = gto.M(atom=sd['geom'] % r, basis=sd['basis'], verbose=0, symmetry=sd.get('symm', True))
    hf = scf.RHF(mol)
    hf.irrep_nelec = sd.get('irrep_nelec', {})
    hf.run(conv_tol=1e-11)
    mc = mcscf.CASSCF(hf, sd['ncas'], sd['nel'])
    # singlet: near dissociation an M_S = 0 high-spin state can be found (N2 5Sigma_g+ at 3.2 A)
    mc.fcisolver = fci.addons.fix_spin_(mc.fcisolver, ss=0)
    mc.fcisolver.wfnsym = 0
    mc.conv_tol = 1e-9
    mc.max_cycle_macro = 200
    mo0 = None
    if 'cas_irrep' in sd:
        mo0 = mcscf.sort_mo_by_irrep(mc, hf.mo_coeff, sd['cas_irrep'], sd['core_irrep'])
        cache['sorted'] = mo0
    mc.kernel(mo0)
    cache['mo'] = mc.mo_coeff
    res = {'R': r, 'RHF': hf.e_tot, 'CASSCF': mc.e_tot}
    if os.environ.get('NO_NEVPT2'):
        res['NEVPT2'] = float('nan')
    else:
        from st_gap import nevpt2_fc      # frozen core (pyscf NEVPT ignores nv.frozen)
        res['NEVPT2'] = mc.e_tot + nevpt2_fc(mc, sd.get('nfrozen', 0))
    if name == 'HFdz':
        # frozen-core (F 1s) FCI = CASCI over all other orbitals
        fc = mcscf.CASCI(hf, mol.nao - 1, mol.nelectron - 2)
        fc.fcisolver.wfnsym = 0
        fc.fcisolver.conv_tol = 1e-10
        res['ref'] = fc.kernel()[0]
    if name == 'HF':
        cis = fci.FCI(hf)
        cis.wfnsym = 0
        cis.conv_tol = 1e-11
        res['ref'] = cis.kernel()[0]
    elif name == 'N2s':
        old = {x['R']: x for x in json.load(open(os.path.join(HERE, 'pes_N2_6-31g.json')))}
        res['ref'] = old[r]['FCI_fc'] + (old[r].get('core_corr_CCSD(T)') or -1.85e-3)
    elif name == 'N2fc':
        res['ref'] = FCI_N2FC.get(r)
        if res['ref'] is None and os.path.exists(DMRG_N2FC):
            res['ref'] = {x['R']: x['DMRG_fc'] for x in json.load(open(DMRG_N2FC))}.get(r)
    elif name == 'F2fc':
        res['ref'] = {x['R']: x['DMRG_fc'] for x in json.load(open(DMRG_F2))}.get(r)
    elif name == 'N2' and os.path.exists(DMRG):
        d = {x['R']: x['DMRG'] for x in json.load(open(DMRG))}
        res['ref'] = d.get(r)
    return mol, hf, mc, res


def orbitals(hf, mc, kind, sd):
    '''Orbitals [core | active NOs (within irreps) | virtual], active orbsym.'''
    nc, na, ne = sd['ncore'], sd['ncas'], sd['nel']
    mol = hf.mol
    if kind == 'rhf':
        cas = mcscf.CASCI(hf, na, ne)
        cas.fcisolver = fci.addons.fix_spin_(cas.fcisolver, ss=0)      # singlet gamma (see setup)
        cas.fcisolver.wfnsym = 0
        C = hf.mo_coeff.copy()
        if 'cas_irrep' in sd:
            C = mcscf.sort_mo_by_irrep(cas, C, sd['cas_irrep'], sd['core_irrep'])
        cas.kernel(C)
        dm = cas.fcisolver.make_rdm1(cas.ci, na, ne)
    else:
        C, dm = mc.mo_coeff.copy(), mc.fcisolver.make_rdm1(mc.ci, na, ne)
    orbsym = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C)
    osa = numpy.asarray(orbsym[nc:nc + na])
    occ, U = sym_eigh(dm, osa)
    C[:, nc:nc + na] = C[:, nc:nc + na].dot(U)
    return C, occ, osa


def selfconsistent(df, asp, nact, keep3, s, semi, osa, maxiter=60, tol=1e-7, beta=.5, ipea=0., wfac=0.,
                   wsemi=True, cos=1., css=1.):
    '''Self-consistency in the active 1-RDM (damped); symmetry-adapted NOs.'''
    e_old = None
    for it in range(maxiter):
        if keep3 == 'o3':
            c, h, v, w3 = build_order3(df, nact, s=s)
        else:
            c, h, v, w3 = build_exact(df, nact, s=s, keep3=keep3, semi=semi, ipea=ipea,
                                      wfac=wfac, wsemi=wsemi, cos=cos, css=css)
        e, vec, dm1 = asp.solve(c, h, v, w3 if 3 in asp.a else None)   # pure 3-body vanishes for < 3 e
        g = (1 - beta) * numpy.diag(nact) + beta * dm1 if it else dm1
        occ, U = sym_eigh(g, osa)
        df._rotate_active(U)
        conv = e_old is not None and abs(e - e_old) < tol and abs(occ - nact).max() < 1e-5
        nact = occ
        if conv:
            break
        e_old = e
    return e, nact, it


def run(name, r, variants, cache):
    sd = SYS[name]
    mol, hf, mc, res = setup(name, r, cache)
    ref = res.get('ref')
    nel = (sd['nel'] // 2, sd['nel'] // 2)
    for var in variants:
        p = var.split(':')
        kind, how = p[0], p[1]
        s = float(p[2]) if len(p) > 2 and p[2] else .5
        semi = 'ns' not in p[3:]
        ipea = 0.
        for fl in p[3:]:
            if fl.startswith('ipea'):
                ipea = 'U' if fl[4:] == 'U' else float(fl[4:])
        wfac = 0.
        for fl in p[3:]:
            if fl.startswith('w') and fl != 'wns':
                wfac = float(fl[1:])
        wsemi = 'wns' not in p[3:]
        maxiter = 1 if 'it1' in p[3:] else 60
        cos, css = 1., 1.
        for fl in p[3:]:
            if fl.startswith('os'):
                cos, css = float(fl[2:]), 0.
        for fl in p[3:]:
            if fl.startswith('ss'):
                css = float(fl[2:])
        t0 = time.time()
        C, n0, osa = orbitals(hf, mc, kind, sd)
        key = ('asp',) + tuple(osa.tolist())
        if key not in cache:
            cache[key] = ActiveSpace(sd['ncas'], nel, osa, 0)
        asp = cache[key]
        df = Downfold(mol, C, sd['ncore'], sd['ncas'], sd['nel'])
        if sd.get('nfrozen'):
            core_e = [numpy.dot(C[:, k], hf.get_fock().dot(C[:, k])) for k in range(sd['ncore'])]
            df.frozen_idx = numpy.argsort(core_e)[:sd['nfrozen']]
        keep3 = 'o3' if how == 'o3' else how == 'exact3'
        e, nact, it = selfconsistent(df, asp, n0, keep3, s, semi, osa, ipea=ipea, wfac=wfac, wsemi=wsemi,
                                     maxiter=maxiter, cos=cos, css=css)
        res[var] = dict(e=e, nact=nact.tolist(), iters=it)
        err = (e - ref) * 1e3 if ref else float('nan')
        nerr = (res['NEVPT2'] - ref) * 1e3 if ref else float('nan')
        print('R=%.4f %-18s E=%.8f err %8.2f mEh (NEVPT2 %6.2f) n=%s it=%d %.0fs' % (
            r, var, e, err, nerr, numpy.round(nact, 3), it, time.time() - t0), flush=True)
    return res


if __name__ == '__main__':
    name, variants = sys.argv[1], sys.argv[2].split(',')
    rs = [float(x) for x in sys.argv[3].split(',')]
    cache, out = {}, []
    for r in rs:
        out.append(run(name, r, variants, cache))
        json.dump(out, open(sys.argv[4], 'w'), indent=1)
