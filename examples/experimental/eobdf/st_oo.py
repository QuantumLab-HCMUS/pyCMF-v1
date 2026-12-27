'''Orbital-optimised eOBDF on the singlet-triplet set (cc-pVDZ, frozen core, s = 1).
    python st_oo.py NAME [NAME ...]          -> st_oo_<NAME>.json (reference energies from st_<NAME>.json)
Each state starts from the orbitals and CASCI gamma of st_gap.run (same geometries); variants:
  sc     gamma iterated at the eOBDF2 level (damped), SCF orbitals (control: no rotation)
  qf     OB orbitals, quasi-free condition Fbar_av = 0 (as oodf.optimise)
  full   OB orbitals, full orbital gradient (lambda2 term, oo_full)
  cas    CASSCF orbitals and gamma, otherwise the published one-shot protocol
eOBDF2 of sc/qf/full: doubles only (the OB energy); eOBDF3, eOBDF3+<W3> with the final gamma.  First-order
singles: kept for sc and cas (as st_gap), dropped for qf/full (replaced by the rotation); second-order
singles kept ('+s2') and dropped ('-s2').'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import lib, mcscf, symm

import oo_full
import st_gap
import st_tm
from obdf2 import Downfold
from obdf3 import ActiveSpace, bare3, build_exact, sym_eigh
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)
D = os.path.dirname(os.path.abspath(__file__)) + '/'


def tag(name):
    return name.replace('+', 'p')


def edf3(df, asp, nact, ts, singles1, singles2):
    c, h, v, w3 = build3(df, nact, 1., singles1=singles1, singles2=singles2, keep3=True)
    dc, dh, dv = bare3(w3, df.occupations(nact)[df.act])
    e3, vec, _ = asp.solve(c - dc, h - dh, v - dv, None, target_s=ts)
    w = w3 if 3 in asp.a else None
    return e3, e3 + vec.dot(asp.operator(dc, dh, dv, w)).dot(vec)


def start(name, label, geo, mc=None):
    '''df on [frozen | active NOs | virtual] from CASCI on the SCF orbitals (mc=None) or a CASSCF.'''
    m = st_gap.MOL[name]
    nfz, (ncas_el, ncas) = m['nfz'], m['nact']
    mol, mf, scf_sym = st_gap.scf_state(name, label, geo)
    spin, wfnsym = st_gap.target(name, label, mol, mf, scf_sym)
    nel = st_gap.nelec(ncas_el, spin)
    if mc is None:
        cas = mcscf.CASCI(mf, ncas, nel)
        C = st_gap.active_orbitals(m, cas, mf)
        cas.fcisolver.wfnsym, cas.fcisolver.spin, cas.fcisolver.conv_tol = wfnsym, spin, 1e-12
        cas.kernel(C)
    else:
        cas = mcscf.CASSCF(mf, ncas, nel)
        cas.fcisolver.wfnsym, cas.fcisolver.spin = wfnsym, spin
        cas.conv_tol, cas.max_cycle_macro = 1e-9, 100
        cas.kernel(st_gap.active_orbitals(m, cas, mf))
        C = cas.mo_coeff
    dm = cas.fcisolver.make_rdm1(cas.ci, ncas, nel)
    osym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    osa = osym[nfz:nfz + ncas]
    occ, U = sym_eigh(dm, osa)
    C = C.copy()
    C[:, nfz:nfz + ncas] = C[:, nfz:nfz + ncas].dot(U)
    asp = ActiveSpace(ncas, nel, osa, wfnsym)
    fc = name == 'ScH'
    df = (st_tm.FCDownfold if fc else Downfold)(mol, C, nfz, ncas, ncas_el)
    df.frozen = nfz
    return df, asp, occ, (osym[nfz:] if fc else osym), spin / 2., cas.e_tot


def run(name, label, geo):
    res = {'mol': name, 'state': label, 'geom': list(geo)}
    log = lambda x: print(x, flush=True)          # noqa: E731
    # sc / qf / full
    for mode, key in (('none', 'sc'), ('qf', 'qf'), ('full', 'full')):
        t0 = time.time()
        df, asp, occ, osym, ts, ecasci = start(name, label, geo)
        res['spin'], res['CASCI'] = int(2 * ts), ecasci
        e2, nact, it, grad, conv = oo_full.optimise(df, asp, occ, osym, s=1., mode=mode, target_s=ts,
                                                    log=log if mode != 'none' else None)
        r = {'eOBDF2': e2, 'n': nact.tolist(), 'iters': it, 'grad': grad, 'conv': bool(conv)}
        if mode == 'none':
            r['eOBDF2+s'] = asp.solve(*build_exact(df, nact, s=1., keep3=False)[:3], None, target_s=ts)[0]
            r['eOBDF3'], r['eOBDF3+<W3>'] = edf3(df, asp, nact, ts, True, True)
        else:
            r['eOBDF3+s2'], r['eOBDF3+<W3>+s2'] = edf3(df, asp, nact, ts, False, True)
            r['eOBDF3-s2'], r['eOBDF3+<W3>-s2'] = edf3(df, asp, nact, ts, False, False)
        r['t'] = time.time() - t0
        res[key] = r
        es = ' '.join('%s %.8f' % (k, v) for k, v in r.items() if k.startswith('eOBDF'))
        print('%s %s %-4s conv %s it %d |g| %.1e %s %.0fs' % (name, label, key, conv, it, grad, es, r['t']),
              flush=True)
    # CASSCF orbitals, published protocol
    t0 = time.time()
    df, asp, occ, osym, ts, ecas = start(name, label, geo, mc=True)
    r = {'CASSCF': ecas, 'n': occ.tolist()}
    r['eOBDF2'] = asp.solve(*build_exact(df, occ, s=1., keep3=False)[:3], None, target_s=ts)[0]
    r['eOBDF3'], r['eOBDF3+<W3>'] = edf3(df, asp, occ, ts, True, True)
    r['t'] = time.time() - t0
    res['cas'] = r
    print('%s %s cas  %s %.0fs' % (name, label, ' '.join('%s %.8f' % (k, v) for k, v in r.items()
                                                          if k.startswith('eOBDF')), r['t']), flush=True)
    return res


def report(name, res, pub):
    '''gap errors (kcal/mol, E_S - E_T) and state errors (mEh) for every variant'''
    K = 627.5095
    t = [x for x in res if x['spin'] == 2][0]
    s = [x for x in res if x['spin'] == 0][0]
    pt = [x for x in pub if x['spin'] == 2][0]
    ps = [x for x in pub if x['spin'] == 0][0]
    rows = [('published', 'eOBDF2', pt['eOBDF2'], ps['eOBDF2']),
            ('published', 'eOBDF3', pt['eOBDF3'], ps['eOBDF3']),
            ('published', 'eOBDF3+<W3>', pt['eOBDF3+<W3>'], ps['eOBDF3+<W3>'])]
    for v in ('sc', 'qf', 'full', 'cas'):
        for k in t[v]:
            if k.startswith('eOBDF'):
                rows.append((v, k, t[v][k], s[v][k]))
    print('%s  (ref gap %.3f kcal/mol)' % (name, (ps['ref'] - pt['ref']) * K))
    print('  CASCI vs published: %.1e %.1e Eh' % (t['CASCI'] - pt['CASCI'], s['CASCI'] - ps['CASCI']))
    for v, k, et, es in rows:
        print('  %-9s %-16s errT %7.2f errS %7.2f mEh   gap err %6.2f' % (
            v, k, (et - pt['ref']) * 1e3, (es - ps['ref']) * 1e3, ((es - et) - (ps['ref'] - pt['ref'])) * K),
            flush=True)


if __name__ == '__main__':
    for name in sys.argv[1:]:
        pub = json.load(open(D + 'st_%s.json' % tag(name)))
        res = []
        for x in pub:
            res.append(run(name, x['state'], tuple(x['geom'])))
            json.dump(res, open(D + 'st_oo_%s.json' % tag(name), 'w'), indent=1)
        report(name, res, pub)
