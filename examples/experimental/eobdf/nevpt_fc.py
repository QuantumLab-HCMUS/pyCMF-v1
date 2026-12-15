'''Frozen-core SC-NEVPT2 for results computed before the fix of 2026-12-12: pyscf's NEVPT ignores an
attribute nv.frozen, so NEVPT2 had correlated the frozen core while FCI/DMRG kept it frozen.
CASSCF is redone exactly as in the producing script (same guesses, same continuation along a curve);
the old all-electron value is kept as NEVPT2_ae (and checked to be reproduced), NEVPT2 is replaced by
st_gap.nevpt2_fc, and the JSON file is updated in place (first conversion: original kept as *.ae).
    python nevpt_fc.py st  st_CH2.json [...]                     (st_gap.run / st_tm)
    python nevpt_fc.py dip dip_HF.json [...]                     (dipole.dipole)
    python nevpt_fc.py pes HFdz hfdz_s1.0.json [...]             (run3.setup: HFdz, N2fc, F2fc)'''
import json
import os
import shutil
import sys

import numpy
from pyscf import mcscf, mrpt

os.environ['NO_NEVPT2'] = '1'          # run3.setup: CASSCF only
import dipole  # noqa: E402
import run3  # noqa: E402
import st_gap  # noqa: E402
import st_tm  # noqa: E402,F401  (registers ScH)


def casscf(mf, ncas, nel, spin, wfnsym, guess, tol, tol_grad=None, macro=100):
    mc = mcscf.CASSCF(mf, ncas, nel)
    mc.fcisolver.wfnsym = wfnsym
    mc.fcisolver.spin = spin
    mc.conv_tol = tol
    if tol_grad is not None:
        mc.conv_tol_grad = tol_grad
    mc.max_cycle_macro = macro
    mc.kernel(guess)
    return mc


def both(mc, nfz):
    '''(frozen-core, all-electron as before the fix) SC-NEVPT2 total energies'''
    return mc.e_tot + st_gap.nevpt2_fc(mc, nfz), mc.e_tot + mrpt.NEVPT(mc).kernel()


def update(r, fc, ae):
    '''store fc; return |ae - old all-electron value|'''
    r.setdefault('NEVPT2_ae', r['NEVPT2'])
    r['NEVPT2'] = fc
    return abs(ae - r['NEVPT2_ae'])


def mc_st(r):
    '''CASSCF of an st_gap.run result r, redone as there; returns (mc, nfz)'''
    name, label, geo = r['mol'], r['state'], tuple(r['geom'])
    m = st_gap.MOL[name]
    nfz, (ncas_el, ncas) = m['nfz'], m['nact']
    mol, mf, orbsym = st_gap.scf_state(name, label, geo)
    spin, wfnsym = st_gap.target(name, label, mol, mf, orbsym)
    nel = st_gap.nelec(ncas_el, spin)
    guess = st_gap.active_orbitals(m, mcscf.CASSCF(mf, ncas, nel), mf)
    return casscf(mf, ncas, nel, spin, wfnsym, guess, 1e-9), nfz


def st(r):
    name, label = r['mol'], r['state']
    mc, nfz = mc_st(r)
    fc, ae = both(mc, nfz)
    dc, da = abs(mc.e_tot - r['CASSCF']), update(r, fc, ae)
    print('%-5s %-9s dCASSCF %8.1e  dNEVPT2(ae) %8.1e  core corr %7.2f mEh' % (
        name, label, dc, da, (ae - fc) * 1e3), flush=True)
    return max(dc, da)


def dip(res):
    guess, worst = None, 0.
    for r in res:
        name, label, geo, F = r['mol'], r['state'], tuple(r['geom']), r['F']
        m = st_gap.MOL[name]
        nfz, (ncas_el, ncas) = m['nfz'], m['nact']
        e = {}
        for key, f in (('E0', 0.), ('Ep', F), ('Em', -F)):
            mol, mf, orbsym, z = dipole.scf_field(name, label, geo, f)
            spin, wfnsym = st_gap.target(name, label, mol, mf, orbsym)
            nel = st_gap.nelec(ncas_el, spin)
            mc0 = guess
            if mc0 is not None:      # as in dipole.energies
                S = mol.intor('int1e_ovlp')
                w, V = numpy.linalg.eigh(mc0.T.dot(S).dot(mc0))
                mc0 = mc0.dot(V / numpy.sqrt(w)).dot(V.T)
            else:
                mc0 = mcscf.sort_mo_by_irrep(mcscf.CASSCF(mf, ncas, nel), mf.mo_coeff, m['cas_irrep'],
                                             m['core_irrep'])
            mc = casscf(mf, ncas, nel, spin, wfnsym, mc0, 1e-11, 1e-6, 200)
            if key == 'E0':
                guess = mc.mo_coeff
                nuc, sg = numpy.dot(mol.atom_charges(), mol.atom_coords()[:, 2]), dipole.axis_sign(mol)
            fc, ae = both(mc, nfz)
            worst = max(worst, abs(mc.e_tot - r[key]['CASSCF']), update(r[key], fc, ae))
            e[key] = fc
        r.setdefault('NEVPT2_ae', r['NEVPT2'])
        r['NEVPT2'] = sg * (-(e['Ep'] - e['Em']) / (2 * F) + nuc)
        print('%-4s %-8s %-18s NEVPT2 dipole ae %.4f  fc %.4f  (FCI %.4f)  max dE %.1e' % (
            name, label, geo, r['NEVPT2_ae'], r['NEVPT2'], r.get('FCI', numpy.nan), worst), flush=True)
    return worst


def pes(name, res):
    worst = 0.
    for r in res:
        mol, hf, mc, _ = run3.setup(name, r['R'], {})
        fc, ae = both(mc, run3.SYS[name].get('nfrozen', 0))
        d = max(abs(mc.e_tot - r['CASSCF']), update(r, fc, ae))
        worst = max(worst, d)
        ref = r.get('ref')
        print('%-5s R=%.4f  NEVPT2-ref (mEh) ae %8.3f  fc %8.3f   max dE %.1e' % (
            name, r['R'], (r['NEVPT2_ae'] - ref) * 1e3 if ref else numpy.nan,
            (fc - ref) * 1e3 if ref else numpy.nan, d), flush=True)
    return worst


if __name__ == '__main__':
    kind, files = sys.argv[1], sys.argv[2:]
    if kind == 'pes':
        name, files = files[0], files[1:]
    for f in files:
        data = json.load(open(f))
        if not os.path.exists(f + '.ae'):
            shutil.copy(f, f + '.ae')
        worst = (max(st(r) for r in data) if kind == 'st' else dip(data) if kind == 'dip'
                 else pes(name, data))
        json.dump(data, open(f, 'w'), indent=1)
        print('%s updated (original: %s.ae); max |dE| of the reproduced CASSCF / all-electron NEVPT2 %.1e Eh'
              % (f, f, worst), flush=True)
