'''Singlet-triplet gaps of small diradicals (cc-pVDZ, frozen core): eOBDF2/eOBDF3 (one-shot gamma
from CASCI on RHF/ROHF orbitals, s=1) and SC-NEVPT2 vs frozen-core FCI (or DMRG).
    python st_gap.py NAME out.json [ref=fci|dmrg|shci|none] [geom=opt|-] [M=1500 (DMRG bond dimension)]
ref=shci: the extrapolated frozen-core SHCI energy of st_shci/NAME.json (st_shci_fc.py; O2 and NF, where FCI
is impossible in cc-pVDZ, Lan 20/12), checked to be the same state, geometry, frozen core and SCF.
Triplets: ROHF orbitals, high-spin.  Closed-shell singlets: RHF.  Open-shell singlets (1Delta):
ROHF orbitals of the triplet of the same configuration (same geometry).'''
import copy
import json
import sys
import time
import warnings

import numpy
from pyscf import ao2mo, gto, lib, mcscf, mrpt, scf, symm

from obdf2 import Downfold
from obdf3 import ActiveSpace, bare3, build_exact, sym_eigh
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)


def ah2(X):
    def geom(r, th):
        t = numpy.radians(th / 2)
        return '%s 0 0 0; H 0 %.6f %.6f; H 0 %.6f %.6f' % (
            X, r * numpy.sin(t), r * numpy.cos(t), -r * numpy.sin(t), r * numpy.cos(t))
    return geom


def diat(A, B):
    return lambda r: '%s 0 0 0; %s 0 0 %.6f' % (A, B, r)


C2V_AH2 = dict(group='C2v', cas_irrep={'A1': 3, 'B1': 1, 'B2': 2})
C2V_AH = dict(group='C2v', cas_irrep={'A1': 3, 'B1': 1, 'B2': 1}, core_irrep={'A1': 1}, nfz=1, nact=(6, 5))
D2H = {'Ag': 2, 'B1u': 2, 'B2u': 1, 'B3u': 1, 'B2g': 1, 'B3g': 1}
# states: label -> (spin, geometry args, SCF occupation (irrep_nelec), target irrep)
# Geometries (Lan 20/12, one protocol): every state optimized at the frozen-core FCI/cc-pVDZ level
# (opt_geoms.py / st_gap.optimise); O2 and NF (paper 1, Lan 20/12) at the frozen-core SHCI/cc-pVDZ level
# (st_shci_fc.py --geom opt, quartic fit of E_tot(eps1 5e-5)).  C2 (paper 2) keeps the experimental r_e.
MOL = {
    'CH2': dict(C2V_AH2, geom=ah2('C'), charge=0, nfz=1, core_irrep={'A1': 1}, nact=(6, 6),
                states={'3B1': (2, (1.0960161870, 132.2048122), None, None),
                        '1A1': (0, (1.1291677797, 100.6867435), None, 'A1')}),
    'NH2+': dict(C2V_AH2, geom=ah2('N'), charge=1, nfz=1, core_irrep={'A1': 1}, nact=(6, 6),
                 states={'3B1': (2, (1.0456033056, 151.1559492), None, None),
                         '1A1': (0, (1.0608104662, 106.6431317), None, 'A1')}),
    'SiH2': dict(C2V_AH2, geom=ah2('Si'), charge=0, nfz=5, core_irrep={'A1': 3, 'B1': 1, 'B2': 1},
                 nact=(6, 6), states={'3B1': (2, (1.4942054054, 118.5899380), None, None),
                                      '1A1': (0, (1.5337468778, 92.3119774), None, 'A1')}),
    'PH2+': dict(C2V_AH2, geom=ah2('P'), charge=1, nfz=5, core_irrep={'A1': 3, 'B1': 1, 'B2': 1},
                 nact=(6, 6), states={'3B1': (2, (1.4230508769, 122.5178683), None, None),
                                      '1A1': (0, (1.4367722878, 92.8181988), None, 'A1')}),
    'NH': dict(C2V_AH, geom=diat('N', 'H'), charge=0,
               states={'3Sigma-': (2, (1.0564676939,), {'A1': (3, 3), 'B1': (1, 0), 'B2': (1, 0)}, None),
                       '1Delta': (0, (1.0518530211,), {'A1': (3, 3), 'B1': (1, 0), 'B2': (1, 0)}, 'A1')}),
    'OH+': dict(C2V_AH, geom=diat('O', 'H'), charge=1,
                states={'3Sigma-': (2, (1.0383287720,), {'A1': (3, 3), 'B1': (1, 0), 'B2': (1, 0)}, None),
                        '1Delta': (0, (1.0351877147,), {'A1': (3, 3), 'B1': (1, 0), 'B2': (1, 0)}, 'A1')}),
    'NF': dict(group='C2v', geom=diat('N', 'F'), charge=0, nfz=2, nact=(12, 8),
               cas_irrep={'A1': 4, 'B1': 2, 'B2': 2}, core_irrep={'A1': 2},
               states={'3Sigma-': (2, (1.3170,), {'A1': (5, 5), 'B1': (2, 1), 'B2': (2, 1)}, None),
                       '1Delta': (0, (1.3170,), {'A1': (5, 5), 'B1': (2, 1), 'B2': (2, 1)}, 'A1')}),
    'O2': dict(group='D2h', geom=diat('O', 'O'), charge=0, nfz=2, nact=(12, 8), cas_irrep=D2H,
               core_irrep={'Ag': 1, 'B1u': 1},
               states={'3Sigmag-': (2, (1.2191242075271929,), {'Ag': (3, 3), 'B1u': (2, 2), 'B2u': (1, 1),
                                                         'B3u': (1, 1), 'B2g': (1, 0), 'B3g': (1, 0)}, None),
                       '1Deltag': (0, (1.2312747945177038,), {'Ag': (3, 3), 'B1u': (2, 2), 'B2u': (1, 1),
                                                        'B3u': (1, 1), 'B2g': (1, 0), 'B3g': (1, 0)}, 'Ag')}),
    'C2': dict(group='D2h', geom=diat('C', 'C'), charge=0, nfz=2, nact=(8, 8), cas_irrep=D2H,
               core_irrep={'Ag': 1, 'B1u': 1},
               states={'3Piu': (2, (1.3119,), {'Ag': (3, 2), 'B1u': (2, 2), 'B2u': (1, 1), 'B3u': (1, 0)},
                                None),
                       '1Sigmag+': (0, (1.2425,), {'Ag': 4, 'B1u': 4, 'B2u': 2, 'B3u': 2}, 'Ag')}),
}


def scf_state(name, label, geo=None):
    m = MOL[name]
    spin, g, occ, _ = m['states'][label]
    g = geo if geo is not None else g
    open_shell = spin > 0 or (occ is not None and any(isinstance(x, tuple) and x[0] != x[1]
                                                        for x in occ.values()))
    mol = gto.M(atom=m['geom'](*g), basis='cc-pvdz', symmetry=m['group'], charge=m['charge'],
                spin=2 if open_shell else 0, verbose=0)
    mf = (scf.ROHF if open_shell else scf.RHF)(mol)
    if occ is not None:
        mf.irrep_nelec = occ
    mf.max_cycle = 200
    mf.run(conv_tol=1e-11)
    if not mf.converged:
        mf = mf.newton().run(conv_tol=1e-11)
    orbsym = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff)
    return mol, mf, numpy.asarray(orbsym)


def target(name, label, mol, mf, orbsym):
    spin, _, _, irrep = MOL[name]['states'][label]
    if irrep is not None:
        wfnsym = symm.irrep_name2id(mol.groupname, irrep)
    else:
        wfnsym = 0
        for k in numpy.where(mf.mo_occ == 1)[0]:
            wfnsym ^= orbsym[k]
    return spin, int(wfnsym)


def nelec(n, spin):
    return ((n + spin) // 2, (n - spin) // 2)


def fci_ref(name, label, geo=None):
    m = MOL[name]
    mol, mf, orbsym = scf_state(name, label, geo)
    spin, wfnsym = target(name, label, mol, mf, orbsym)
    ne = mol.nelectron - 2 * m['nfz']
    fc = mcscf.CASCI(mf, mol.nao - m['nfz'], nelec(ne, spin))
    fc.fcisolver.wfnsym = wfnsym
    fc.fcisolver.conv_tol = 1e-10
    fc.fcisolver.spin = spin
    fc.fcisolver.max_cycle = 200
    e = fc.kernel()[0]
    ss = fc.fcisolver.spin_square(fc.ci, mol.nao - m['nfz'], nelec(ne, spin))[1]
    return e, ss


def active_orbitals(m, mc, mf):
    '''[frozen core | active | virtual]: lowest orbitals per irrep, or a molecule-specific selector'''
    if 'select' in m:
        return m['select'](mc, mf)
    return mcscf.sort_mo_by_irrep(mc, mf.mo_coeff, m['cas_irrep'], m['core_irrep'])


def nevpt2_fc(mc, nfz):
    '''SC-NEVPT2 correlation energy of a converged CASCI/CASSCF with the nfz lowest canonical core
    orbitals frozen.  pyscf's NEVPT has no frozen core (an attribute nv.frozen is silently ignored):
    the frozen orbitals are folded into the one-body Hamiltonian and the constant, and plain NEVPT2
    runs on the remaining orbitals.  Orbitals and CI are first brought to the form NEVPT itself uses
    (tight CI, symmetry-adapted canonical core/virtual and natural active orbitals): SC-NEVPT2 is not
    invariant to mixing degenerate virtuals (one contracted perturber per pair r,s), so a
    canonicalisation without symmetry would change S_rs at the 1e-6 Eh level.'''
    from pyscf import fci
    mol, ncore = mc.mol, mc.ncore
    s = copy.copy(mc.fcisolver)
    s.conv_tol = 1e-12
    h1c, e0 = mc.get_h1eff()
    ci = s.kernel(h1c, mc.get_h2eff(), mc.ncas, mc.nelecas, ci0=mc.ci, ecore=e0)[1]
    C, ci, eps = mc.canonicalize(mc.mo_coeff, ci=ci, cas_natorb=True, verbose=0)[:3]
    fz = numpy.argsort(eps[:ncore])[:nfz]                   # frozen: lowest core orbital energies
    keep = numpy.setdiff1d(numpy.arange(C.shape[1]), fz)    # [other core | active | virtual]
    Cc, Cn = C[:, fz], C[:, keep]
    n = Cn.shape[1]
    hao = mc.get_hcore()                                    # includes an external field, if any
    dmc = 2 * Cc.dot(Cc.T)
    veff = scf.hf.get_veff(mol, dmc)
    h1 = Cn.T.dot(hao + veff).dot(Cn)
    ecore = mol.energy_nuc() + numpy.einsum('ij,ji->', dmc, hao + .5 * veff)
    fm = gto.M(verbose=0)
    fm.nelectron = mol.nelectron - 2 * nfz
    fm.incore_anyway = True
    ff = scf.RHF(fm)
    ff.get_hcore = lambda *a: h1
    ff.get_ovlp = lambda *a: numpy.eye(n)
    ff.energy_nuc = lambda *a: ecore
    ff._eri = ao2mo.restore(8, ao2mo.full(mol, Cn), n)
    fc = mcscf.CASCI(ff, mc.ncas, mc.nelecas)
    assert fc.ncore == ncore - nfz
    fc.mo_coeff, fc.ci = numpy.eye(n), ci
    fc.fcisolver = fci.direct_spin1.FCI()
    fc.fcisolver.spin = mc.nelecas[0] - mc.nelecas[1]
    nv = mrpt.NEVPT(fc)
    nv.canonicalized = True             # the Fock of the folded system equals that of the full one
    nv.mo_coeff, nv.ci, nv.mo_energy = numpy.eye(n), ci, eps[keep]
    return nv.kernel()


def run(name, label, ref=None, geo=None, M=1500):
    m = MOL[name]
    nfz, (ncas_el, ncas) = m['nfz'], m['nact']
    mol, mf, orbsym = scf_state(name, label, geo)
    spin, wfnsym = target(name, label, mol, mf, orbsym)
    nel = nelec(ncas_el, spin)
    res = {'mol': name, 'state': label, 'wfnsym': wfnsym, 'spin': spin,
           'geom': list(geo if geo is not None else m['states'][label][1]), 'E_scf': mf.e_tot}
    t0 = time.time()
    if ref == 'fci':
        res['ref'], res['ref_s2'] = fci_ref(name, label, geo)
    elif ref == 'dmrg':
        from dmrg_eff import solve
        cas = mcscf.CASCI(mf, mol.nao - nfz, mol.nelectron - 2 * nfz)
        C = mf.mo_coeff
        h1, ecore = cas.get_h1eff(C)
        n = mol.nao - nfz
        g2 = ao2mo.restore(1, ao2mo.full(mol, C[:, nfz:]), n)
        # converged at M, then a zero-noise reverse schedule: E extrapolated linearly in the discarded weight
        e, _, info = solve(h1, g2, ecore, n, mol.nelectron - 2 * nfz, orbsym[nfz:], M=M,
                           tag='%s_%s' % (name, label), spin=spin, wfnsym=wfnsym,
                           reverse=[int(M * f) for f in (.9, .8, .7, .6)], lowmem=True)
        res['ref'], res['ref_M'], res['dmrg'] = info['E_extrap'], e, info
    elif ref == 'shci':
        import os
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'st_shci', '%s.json' % name)
        x = {y['state']: y for y in json.load(open(f))}[label]
        assert x['nfz'] == nfz and x['basis'] == 'cc-pvdz' and x['spin'] == spin, (f, label)
        assert numpy.allclose(x['geom'], res['geom'], atol=1e-9, rtol=0), (x['geom'], res['geom'])
        assert abs(x['E_scf'] - mf.e_tot) < 1e-7, (x['E_scf'], mf.e_tot)
        res['ref'], res['ref_unc'], res['ref_eps1'] = (x['shci'][k] for k in ('E_extrap', 'unc', 'eps1'))
    res['t_ref'] = time.time() - t0
    # CASCI on SCF orbitals -> gamma -> active natural orbitals
    cas = mcscf.CASCI(mf, ncas, nel)
    C = active_orbitals(m, cas, mf)
    cas.fcisolver.wfnsym = wfnsym
    cas.fcisolver.spin = spin
    cas.fcisolver.conv_tol = 1e-12
    cas.kernel(C)
    res['CASCI'] = cas.e_tot
    dm = cas.fcisolver.make_rdm1(cas.ci, ncas, nel)
    osym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    osa = osym[nfz:nfz + ncas]
    occ, U = sym_eigh(dm, osa)
    C = C.copy()
    C[:, nfz:nfz + ncas] = C[:, nfz:nfz + ncas].dot(U)
    asp = ActiveSpace(ncas, nel, osa, wfnsym)
    df = Downfold(mol, C, nfz, ncas, ncas_el)
    df.frozen = nfz
    ts = spin / 2.
    res['eOBDF2'] = asp.solve(*build_exact(df, occ, s=1., keep3=False)[:3], None, target_s=ts)[0]
    c, h, v, w3 = build3(df, occ, 1., singles1=True, singles2=True, keep3=True)
    dc, dh, dv = bare3(w3, df.occupations(occ)[df.act])
    e3, vec, _ = asp.solve(c - dc, h - dh, v - dv, None, target_s=ts)
    res['eOBDF3'] = e3
    w = w3 if 3 in asp.a else None
    res['eOBDF3+<W3>'] = e3 + vec.dot(asp.operator(dc, dh, dv, w)).dot(vec)
    res['n'] = occ.tolist()
    # CASSCF + SC-NEVPT2 (frozen core), started from the same orbitals
    mc = mcscf.CASSCF(mf, ncas, nel)
    mc.fcisolver.wfnsym = wfnsym
    mc.fcisolver.spin = spin
    mc.conv_tol = 1e-9
    mc.max_cycle_macro = 100
    mc.kernel(active_orbitals(m, mc, mf))
    res['CASSCF'] = mc.e_tot
    res['CASSCF_conv'] = bool(mc.converged)
    res['NEVPT2'] = mc.e_tot + nevpt2_fc(mc, nfz)
    res['t'] = time.time() - t0
    return res


def optimise(name, label, tol=1e-4):
    '''frozen-core FCI geometry (r, theta) of an AH2 state'''
    from scipy.optimize import minimize
    x0 = numpy.array(MOL[name]['states'][label][1])
    f = lambda x: fci_ref(name, label, tuple(x))[0]
    r = minimize(f, x0, method='Nelder-Mead',
                 options=dict(xatol=tol, fatol=1e-9, initial_simplex=[x0, x0 + [.02, 0], x0 + [0, 2.]]))
    return tuple(float(x) for x in r.x), float(r.fun)


if __name__ == '__main__':
    name, out = sys.argv[1], sys.argv[2]
    ref = sys.argv[3] if len(sys.argv) > 3 else 'fci'
    opt = len(sys.argv) > 4 and sys.argv[4] == 'opt'
    M = int(sys.argv[5]) if len(sys.argv) > 5 else 1500      # DMRG bond dimension
    res = []
    for label in MOL[name]['states']:
        geo = None
        if opt:
            geo, efci = optimise(name, label)
            print('%s %s FCI geometry r=%.4f theta=%.2f E=%.10f' % (name, label, geo[0], geo[1], efci),
                  flush=True)
        r = run(name, label, ref=None if ref == 'none' else ref, geo=geo, M=M)
        res.append(r)
        print(json.dumps(r), flush=True)
        json.dump(res, open(out, 'w'), indent=1)
    t, s = (res[0], res[1]) if res[0]['spin'] == 2 else (res[1], res[0])
    print('%s gap E(S)-E(T) kcal/mol' % name)
    for k in ('ref', 'CASCI', 'CASSCF', 'NEVPT2', 'eOBDF2', 'eOBDF3', 'eOBDF3+<W3>'):
        if k in t and k in s:
            g = (s[k] - t[k]) * 627.5095
            err = '' if 'ref' not in t else '  errT %7.2f errS %7.2f mEh  gap err %6.2f' % (
                (t[k] - t['ref']) * 1e3, (s[k] - s['ref']) * 1e3, g - (s['ref'] - t['ref']) * 627.5095)
            print('%-12s %8.3f%s' % (k, g, err), flush=True)
