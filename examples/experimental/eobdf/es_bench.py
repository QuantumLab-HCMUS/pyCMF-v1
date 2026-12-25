'''Excited-state benchmark of eOBDF (protocol frozen in prereg_es.md, 15/12/2026).
    python es_bench.py SYSTEM[:GEOM] STAGES out.json
SYSTEM: CH2 (GEOM r,theta), O2 (GEOM r), C2 (GEOM r): GEOM for tests only (benchmark: the prereg geometries),
        H4 (GEOM: side a in A; the other side is 1.20 A), LiF (GEOM: R in A).
STAGES (comma list); results are merged into out.json:
  cas     SCF orbitals, CASCI per irrep and spin, target components, a priori selection criterion
  fci     frozen-core FCI in the same irreps, assigned to the targets by overlap of its CAS projection
          (skipped when out.json already holds it for every target)
  eobdf   eOBDF2, eOBDF3, eOBDF3+<W3>_0 in the SS, SA and GS variants
  dense   check of the eobdf machinery against the dense ActiveSpace solver (small CAS only)
  nevpt2  state-specific CASSCF (root following by overlap) + SC-NEVPT2 with frozen core
  eom     EOM-EE-CCSD (closed-shell RHF ground states only): a reference point outside the MR pairs
  nevpt2sa  (with @sa only) SC-NEVPT2 on the SA-CASSCF orbitals: CASCI roots on those orbitals assigned to
          the targets by overlap with the SCF-orbital CASCI states, then SC-NEVPT2 per root (row (b))
SYSTEM[:GEOM]@sa uses the SA-CASSCF orbitals of es_dsrg.py (es_dsrg/<tag>/C.npy) instead of the SCF
orbitals: the eOBDF-SA orbital control of prereg_es.md (LiF).
Protocol (prereg_es.md):
- One set of SCF orbitals for all states: RHF, or ROHF of the ground state for O2.
- gamma = spin-summed 1-RDM of the CASCI state. It is averaged over the components of a degenerate
  term (SS), over the terms of the SA set with equal weights (SA), or taken from the ground state (GS).
- H_eff is built in the active natural orbitals of gamma, with s = 1 Eh^-2.
- H_eff is made spin free and solved with es_tools.solve_heff in each irrep and spin.
- Root selection:
  - the root taken has maximum overlap with the CASCI state written in the same natural orbitals
    (pyscf transform_ci);
  - several targets in one irrep and spin are assigned by the Hungarian algorithm;
  - FCI is never used;
  - on the curves (H4, LiF; SYSTEMS 'adiabatic'), the states are adiabatic: the k-th root of its irrep
    and spin, in every method, and the overlaps are diagnostics only (prereg_es.md, 16/12).
- <W3>_0 is the expectation of the normal-ordered active three-body part in that CASCI state.
- Option O1 (prereg_es.md, adopted by Lan 18/12; reported next to SS, not instead of it): for a Pi term
  whose components are related by the axial rotation (SYSTEMS 'o1'), each component is also solved with
  its own gamma (variants 'SS1:<term>:<irrep>', summary row 'SS(O1)-...'); the two components must then
  give the same energy, which is printed and stored as a check (eobdf o1_spread).  The check is enforced
  (thermo review 18/12): a spread above O1_TOL, different root indices in the two components, or an overlap
  <= 0.7 flags the term (eobdf o1_flags) and its 'SS(O1)-' rows are renamed '(flagged: ...)', so they never
  enter the statistics.
Concurrent jobs on one out.json (thermo review 18/12):
- every write merges this run's stages into the file as it is at that moment, under an flock on
  out.json.lock, and replaces the file atomically;
- the fci stage holds out.json.fci.lock: a second job that finds it taken skips the stage, and the holder
  re-reads the file before computing;
- a stored FCI result is reused only if its '_meta' (geometry, basis, frozen core, spaces, orbitals, SCF
  energy, targets, tolerance) equals that of the current run.'''
import json
import fcntl
import os
import sys
import time
import warnings

import numpy
from pyscf import fci, gto, lib, mcscf, scf, symm
from pyscf.data.nist import HARTREE2EV
from pyscf.fci import addons as faddons
from pyscf.fci import cistring, direct_nosym, direct_spin1, spin_op

import screen
from dmrg_eff import spinfree
from es_tools import assign, irrep_mask, solve_heff, symmetry_error
from ncomm import bare, normal_order
from obdf2 import Downfold
from obdf3 import ActiveSpace, build_exact, sym_eigh
from st_gap import ah2, nevpt2_fc

warnings.simplefilter('ignore')
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 2)))
EXTRA = 2          # CASCI roots beyond the highest target of each block (degeneracy and root checks)
DEG = 1e-6         # Eh, degeneracy threshold for CASCI components
FCI_TOL = 1e-10    # FCI Davidson tolerance (stored in the FCI metadata)
O1_TOL = 1e-7      # Eh, largest allowed spread between the two components of an O1 term


def h4(a):
    '''rectangle centred at the origin, side a along x and 1.20 A along y (the square at a = 1.20)'''
    return '; '.join('H %.6f %.6f 0' % (sx * a / 2., sy * .6) for sx in (1, -1) for sy in (1, -1))


SYSTEMS = {
    'CH2': dict(atom=lambda g: ah2('C')(*(g or (1.1089, 101.89))), basis='cc-pvdz', group='C2v', spin=0,
                nfz=1, core={'A1': 1}, act={'A1': 3, 'B1': 1, 'B2': 2}, nel=6,
                terms={'1 1A1': (0, [('A1', 0)]), '2 1A1': (0, [('A1', 1)]), '1 1B1': (0, [('B1', 0)]),
                       '1 3B1': (1, [('B1', 0)])}, sa=None),
    'O2': dict(atom=lambda g: 'O 0 0 0; O 0 0 %.6f' % (g or 1.2075), basis='6-31g', group='D2h', spin=2,
               occ={'Ag': (3, 3), 'B1u': (2, 2), 'B2u': (1, 1), 'B3u': (1, 1), 'B2g': (1, 0), 'B3g': (1, 0)},
               nfz=2, core={'Ag': 2, 'B1u': 2},
               act={'Ag': 1, 'B1u': 1, 'B2u': 1, 'B3u': 1, 'B2g': 1, 'B3g': 1}, nel=8,
               terms={'X 3Sg-': (1, [('B1g', 0)]), 'a 1Dg': (0, [('Ag', 0), ('B1g', 0)]),
                      'b 1Sg+': (0, [('Ag', 1)])}, sa=['X 3Sg-', 'a 1Dg', 'b 1Sg+']),
    'C2': dict(atom=lambda g: 'C 0 0 0; C 0 0 %.6f' % (g or 1.2425), basis='cc-pvdz', group='D2h', spin=0,
               occ={'Ag': 4, 'B1u': 4, 'B2u': 2, 'B3u': 2}, nfz=2, core={'Ag': 1, 'B1u': 1},
               act={'Ag': 2, 'B1u': 2, 'B2u': 1, 'B3u': 1, 'B2g': 1, 'B3g': 1}, nel=8,
               terms={'X 1Sg+': (0, [('Ag', 0)]), 'B 1Dg': (0, [('Ag', 1), ('B1g', 0)]),
                      "B' 1Sg+": (0, [('Ag', 2)]), 'A 1Pu': (0, [('B2u', 0), ('B3u', 0)])},
               sa=['X 1Sg+', 'B 1Dg', "B' 1Sg+", 'A 1Pu'], o1=['A 1Pu']),
    'H4': dict(atom=h4, basis='cc-pvdz', group='D2h', spin=0, frame=True, adiabatic=True,
               occ={'Ag': 2, 'B2u': 2}, nfz=0, core={}, act={'Ag': 1, 'B1g': 1, 'B2u': 1, 'B3u': 1}, nel=4,
               terms={'S0 1Ag': (0, [('Ag', 0)]), '1B1g': (0, [('B1g', 0)]), '2 1Ag': (0, [('Ag', 1)]),
                      'T 3B1g': (1, [('B1g', 0)])}, sa=['S0 1Ag', '1B1g', '2 1Ag', 'T 3B1g']),
    'LiF': dict(atom=lambda g: 'Li 0 0 0; F 0 0 %.6f' % g, basis='6-31g', group='C2v', spin=0, adiabatic=True,
                nfz=2, core={'A1': 3, 'B1': 1, 'B2': 1}, act={'A1': 2}, nel=2,
                terms={'X 1S+': (0, [('A1', 0)]), '2 1S+': (0, [('A1', 1)])}, sa=['X 1S+', '2 1S+']),
}


# ------------------------------------------------------------------ setup
def nelec(n, S):
    return (n // 2 + S, n // 2 - S)


def make_mol(m, g):
    mol = gto.M(atom=m['atom'](g), basis=m['basis'], spin=m['spin'], symmetry=m['group'], verbose=0)
    if m.get('frame'):
        # keep the input axes at every geometry (H4: sides along x and y; pyscf would take the
        # diagonals of the square as the D2h axes, which relabels orbitals and states at that point)
        assert symm.check_symm(m['group'], mol._atom, mol._basis)
        if abs(mol._symm_axes - numpy.eye(3)).max() > 1e-10 or abs(mol._symm_orig).max() > 1e-10:
            mol._symm_orig, mol._symm_axes = numpy.zeros(3), numpy.eye(3)
            mol.groupname = m['group']
            mol.symm_orb, mol.irrep_id = symm.symm_adapted_basis(mol, m['group'], numpy.zeros(3),
                                                                 numpy.eye(3))
            mol.irrep_name = [symm.irrep_id2name(m['group'], i) for i in mol.irrep_id]
    return mol


def solver(mol, irid, S, nroots, tol=1e-12):
    '''S = 0: direct_spin0_symm (even S only); S > 0: direct_spin1_symm in the M_S = S sector.  No spin
    penalty: with fix_spin_ the Davidson of a large FCI space stalls (LiF/6-31G, 3.5 A: not converged
    after 300 iterations, root 0 2 mEh too high, <S^2> 2e-4; es_test/dbg_lif_fci.log).  Spin-pure
    roots are selected by <S^2> afterwards and convergence is checked by the caller.'''
    s = (fci.direct_spin0_symm if S == 0 else fci.direct_spin1_symm).FCI(mol)
    s.wfnsym, s.nroots, s.conv_tol, s.spin, s.max_cycle = irid, nroots, tol, 2 * S, 300
    return s


def check_converged(s, what, need, nroots):
    '''roots 0..need-1 (up to the highest target) must be converged; the extra roots (degeneracy and
    root checks only) are dropped with a note if not.  Returns the converged mask.'''
    conv = numpy.atleast_1d(getattr(s, 'converged', True))
    conv = numpy.ones(nroots, bool) if conv.size == 1 and nroots > 1 and conv.all() else conv
    assert conv[:need].all(), '%s: CI solver not converged %s' % (what, conv.tolist())
    if not conv.all():
        print('  note: %s: extra roots %s not converged, dropped' % (what, numpy.where(~conv)[0].tolist()),
              flush=True)
    return conv


def setup(name, g, orbfile=None):
    m = SYSTEMS[name]
    mol = make_mol(m, g)
    mf = (scf.ROHF if m['spin'] else scf.RHF)(mol)
    if m.get('occ'):
        mf.irrep_nelec = m['occ']
    mf.max_cycle = 200
    mf.run(conv_tol=1e-11)
    if not mf.converged:
        mf = mf.newton().run(conv_tol=1e-11)
    assert mf.converged, 'SCF not converged'
    ncas, nel, nfz = sum(m['act'].values()), m['nel'], m['nfz']
    ncore = sum(m['core'].values())
    cas = mcscf.CASCI(mf, ncas, nel)
    assert cas.ncore == ncore
    S_ao = mol.intor('int1e_ovlp')
    if orbfile is None:
        C = mcscf.sort_mo_by_irrep(cas, mf.mo_coeff, m['act'], m['core'] or None)
        F = mf.get_fock()
        ec = numpy.einsum('pi,pq,qi->i', C[:, :ncore], F, C[:, :ncore])
        fz = list(numpy.argsort(ec)[:nfz])
        C = numpy.hstack([C[:, fz], C[:, [i for i in range(ncore) if i not in fz]], C[:, ncore:]])
    else:                                   # [frozen | core | active | virtual] from es_dsrg.py
        C = numpy.load(orbfile)
        assert abs(C.T.dot(S_ao).dot(C) - numpy.eye(C.shape[1])).max() < 1e-8, 'orbitals not orthonormal'
    osym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    osa = osym[ncore:ncore + ncas]
    assert sorted(symm.irrep_id2name(mol.groupname, x) for x in osa) == \
        sorted(ir for ir, k in m['act'].items() for _ in range(k)), 'active irreps'
    dm = mf.make_rdm1()
    dm = dm if dm.ndim == 2 else dm[0] + dm[1]
    nref = numpy.rint(numpy.einsum('pi,pq,qr,rs,si->i', C, S_ao, dm, S_ao, C)).astype(int)
    if orbfile is None:
        assert (nref[:ncore] == 2).all() and (nref[ncore + ncas:] == 0).all() and nref.sum() == mol.nelectron
    comps = [(t, ir, S, k) for t, (S, cl) in m['terms'].items() for ir, k in cl]
    return dict(name=name, g=g, m=m, mol=mol, mf=mf, C=C, ncore=ncore, ncas=ncas, nel=nel, nfz=nfz,
                osa=osa, nref=nref[ncore:ncore + ncas], comps=comps, orbfile=orbfile)


def key(c):
    return '%s|%s/%d' % (c[0], c[1], c[3])


def block_list(ctx):
    out = {}
    for t, ir, S, k in ctx['comps']:
        out[(ir, S)] = max(out.get((ir, S), 0), k + 1)
    return out


def irid(ctx, ir):
    return symm.irrep_name2id(ctx['mol'].groupname, ir)


# ------------------------------------------------------------------ CASCI and its character
def casci(ctx):
    '''{(irrep, S): [dict(e, ci, dm)]} on the SCF orbitals (canonical active basis), spin-pure roots only'''
    mol, ncas, nel = ctx['mol'], ctx['ncas'], ctx['nel']
    out = {}
    for (ir, S), k in block_list(ctx).items():
        ne = nelec(nel, S)
        nr = min(k + EXTRA, int(irrep_mask(ncas, ne, ctx['osa'], irid(ctx, ir)).sum()))
        c = mcscf.CASCI(ctx['mf'], ncas, ne)
        c.verbose = 0
        c.fcisolver = solver(mol, irid(ctx, ir), S, nr)
        c.kernel(ctx['C'])
        conv = check_converged(c.fcisolver, 'CASCI %s S=%d' % (ir, S), k, nr)
        es, cis = numpy.atleast_1d(c.e_tot), (list(c.ci) if nr > 1 else [c.ci])
        out[(ir, S)] = [dict(e=float(e), ci=numpy.asarray(ci), dm=direct_spin1.make_rdm1(ci, ncas, ne))
                        for e, ci, cv in zip(es, cis, conv)
                        if cv and abs(spin_op.spin_square0(ci, ncas, ne)[0] - S * (S + 1)) < 1e-4]
        assert len(out[(ir, S)]) >= k, 'CASCI %s S=%d: fewer spin-pure roots than targets' % (ir, S)
    return out


def character(ci, ncas, ne, nref):
    '''leading-determinant weight, whether it is open shell, and the weights by excitation level relative
    to the SCF determinant (spatial occupations; for a closed-shell reference the usual level)'''
    occ = [(cistring.make_strings(range(ncas), x)[:, None] >> numpy.arange(ncas)) & 1 for x in ne]
    w = numpy.asarray(ci) ** 2
    w = w / w.sum()
    i, j = numpy.unravel_index(numpy.argmax(w), w.shape)
    lev = numpy.maximum(occ[0][:, None, :] + occ[1][None, :, :] - nref, 0).sum(-1)
    return dict(lead=float(w[i, j]), lead_open=bool((occ[0][i] != occ[1][j]).any()),
                w0=float(w[lev == 0].sum()), w1=float(w[lev == 1].sum()), w2=float(w[lev == 2].sum()))


def stage_cas(ctx, res):
    cas = casci(ctx)
    m, ncas, nel = ctx['m'], ctx['ncas'], ctx['nel']
    out, ok = {}, False
    for c in ctx['comps']:
        t, ir, S, k = c
        r = cas[(ir, S)][k]
        ch = character(r['ci'], ncas, nelec(nel, S), ctx['nref'])
        ch['criterion'] = bool(ch['lead'] < .9 or ch['w2'] > .5 or (S == 0 and ch['lead_open']))
        ok |= ch['criterion']
        ch['e'] = r['e']
        others = [(b, q, x['e']) for b, rows in cas.items() for q, x in enumerate(rows)
                  if b[1] == S and (b[0], q) not in [(i2, k2) for i2, k2 in m['terms'][t][1]]
                  and abs(x['e'] - r['e']) < DEG]
        ch['undeclared_degenerate'] = ['%s/%d' % (b[0], q) for b, q, _ in others]
        out[key(c)] = ch
    for t, (S, cl) in m['terms'].items():           # declared degenerate components must be degenerate
        es = [cas[(ir, S)][k]['e'] for ir, k in cl]
        assert max(es) - min(es) < DEG, 'term %s: components not degenerate (%s)' % (t, es)
    res['cas'] = dict(comps=out, qualifies=ok, E_scf=float(ctx['mf'].e_tot),
                      roots={'%s/S%d' % b: [x['e'] for x in rows] for b, rows in cas.items()},
                      active=active_composition(ctx))
    print('== %s %s: CASCI (SCF %.8f)' % (ctx['name'], ctx['g'], ctx['mf'].e_tot), flush=True)
    for c in ctx['comps']:
        x = out[key(c)]
        print('  %-18s E %.8f  lead %.3f%s  w(0,1,2) %.3f %.3f %.3f  criterion %s%s'
              % (key(c), x['e'], x['lead'], ' (open)' if x['lead_open'] else '', x['w0'], x['w1'], x['w2'],
                 x['criterion'], '  UNDECLARED DEGENERACY ' + str(x['undeclared_degenerate'])
                 if x['undeclared_degenerate'] else ''), flush=True)
    print('  qualifies (a priori criterion): %s' % ok, flush=True)
    for line in res['cas']['active']:
        print('  ' + line, flush=True)
    return cas


def active_composition(ctx):
    '''active orbitals: irrep, SCF occupation and the largest AO coefficients (orbital check)'''
    mol, C = ctx['mol'], ctx['C']
    labels = mol.ao_labels()
    out = []
    for p in range(ctx['ncas']):
        c = C[:, ctx['ncore'] + p]
        top = numpy.argsort(-abs(c))[:4]
        ir = symm.irrep_id2name(mol.groupname, ctx['osa'][p])
        out.append('act %d %-4s n=%d  %s' % (p, ir, ctx['nref'][p],
                                             '  '.join('%+.3f %s' % (c[i], labels[i].strip()) for i in top)))
    return out


# ------------------------------------------------------------------ FCI
def cas_projection(ci_f, norb_f, ne_f, nc, ncas):
    '''FCI vector (frozen core removed; orbitals [core | active | virtual]) restricted to the determinants
    with the correlated core doubly occupied and the virtuals empty, in the CAS string basis'''
    idx = []
    for x in ne_f:
        s = cistring.make_strings(range(ncas), x - nc)
        idx.append(cistring.strs2addr(norb_f, x, (s << nc) | ((1 << nc) - 1)))
    return ci_f[numpy.ix_(idx[0], idx[1])]


def fci_meta(ctx):
    '''what an FCI result depends on; a stored result is reused only when this matches (JSON-normalised)'''
    mol, m = ctx['mol'], ctx['m']
    g = ctx['g'] if ctx['g'] is None else numpy.atleast_1d(ctx['g']).tolist()
    meta = dict(system=ctx['name'], g=g, basis=m['basis'], group=m['group'], spin=m['spin'],
                atoms=[[a, [round(float(x), 8) for x in c]] for a, c in mol._atom], nfz=ctx['nfz'],
                ncore=ctx['ncore'], ncas=ctx['ncas'], nel=ctx['nel'], orbfile=ctx['orbfile'],
                e_scf='%.8f' % ctx['mf'].e_tot, comps=[key(c) for c in ctx['comps']], tol=FCI_TOL,
                extra=EXTRA)
    return json.loads(json.dumps(meta))


def stage_fci(ctx, res, cas):
    mol, C, nfz, ncore, ncas, nel = ctx['mol'], ctx['C'], ctx['nfz'], ctx['ncore'], ctx['ncas'], ctx['nel']
    norb_f, nc = C.shape[1] - nfz, ncore - nfz
    out = {}
    for (ir, S), k in block_list(ctx).items():
        t0 = time.time()
        ne_f = nelec(mol.nelectron - 2 * nfz, S)
        adiabatic = ctx['m'].get('adiabatic')
        nr = k + EXTRA
        while True:
            f = mcscf.CASCI(ctx['mf'], norb_f, ne_f)
            f.verbose = 0
            f.fcisolver = solver(mol, irid(ctx, ir), S, nr, tol=FCI_TOL)
            f.kernel(C)
            if not numpy.all(numpy.atleast_1d(f.fcisolver.converged)[:k]):
                # near-degenerate roots (LiF near R_c): one retry from those vectors with a larger
                # Davidson space (prereg_es.md, 18/12; reference numerics only, converged points unchanged)
                e0 = numpy.atleast_1d(f.e_tot).copy()
                c0 = numpy.atleast_1d(f.fcisolver.converged).copy()
                print('  note: FCI %s S=%d not converged after %d cycles: retry, max_space 30, '
                      'max_cycle 1000\n        before: E %s conv %s' % (ir, S, f.fcisolver.max_cycle,
                                                       numpy.round(e0, 10).tolist(), c0.tolist()), flush=True)
                f.fcisolver.max_space, f.fcisolver.max_cycle = 30, 1000
                f.kernel(C, ci0=f.ci)
                e1 = numpy.atleast_1d(f.e_tot)
                c1 = numpy.atleast_1d(f.fcisolver.converged)
                dmax = float(abs(e1 - e0)[c0].max()) if c0.any() else 0.
                print('        after:  E %s conv %s; max |dE| over roots converged before %.1e'
                      % (numpy.round(e1, 10).tolist(), c1.tolist(), dmax), flush=True)
                assert dmax < 1e-8, 'FCI %s S=%d: retry moved a converged root by %.1e' % (ir, S, dmax)
            conv = check_converged(f.fcisolver, 'FCI %s S=%d' % (ir, S), k, nr)
            es, cis = numpy.atleast_1d(f.e_tot), (list(f.ci) if nr > 1 else [f.ci])
            rows, s2, orig = [], [], []
            for q, (e, ci, cv) in enumerate(zip(es, cis, conv)):
                ss = spin_op.spin_square0(ci, norb_f, ne_f)[0]
                s2.append(float(ss))
                if cv and abs(ss - S * (S + 1)) < 1e-4:
                    rows.append((float(e), cas_projection(ci, norb_f, ne_f, nc, ncas)))
                    orig.append(q)
            del cis, f
            # curves: the reference for state k is the k-th root whose weight in the whole CAS space of
            # the irrep is >= 0.5 (commit, 16/12); roots outside the model space are skipped and logged
            caslike = [j for j, (e, p) in enumerate(rows) if numpy.linalg.norm(p) ** 2 >= .5]
            if not adiabatic or len(caslike) >= k or nr >= k + 12:
                break
            nr += 3
        targets = [c for c in ctx['comps'] if (c[1], c[2]) == (ir, S)]
        if adiabatic:
            assert len(caslike) >= k, 'FCI %s S=%d: only %d CAS-like roots among %d' % (
                ir, S, len(caslike), nr)
            # every root up to the selected one must be converged (none may be dropped below it)
            assert conv[:orig[caslike[k - 1]] + 1].all(), 'FCI %s S=%d: unconverged root below the ' \
                'selected CAS-like root %s' % (ir, S, conv.tolist())
            skipped = [dict(root=j, e=rows[j][0], p_cas=float(numpy.linalg.norm(rows[j][1]) ** 2))
                       for j in range(caslike[k - 1]) if j not in caslike]
            out.setdefault('_skipped', {})['%s/S%d' % (ir, S)] = skipped
            if skipped:
                print('  FCI %s S=%d: roots outside the CAS model space skipped: %s'
                      % (ir, S, [(x['root'], round(x['e'], 8), round(x['p_cas'], 3)) for x in skipped]),
                      flush=True)
        assert len(rows) >= len(targets), 'FCI %s S=%d: spin-pure roots %d < targets %d; E %s <S^2> %s' % (
            ir, S, len(rows), len(targets), es.tolist(), s2)
        refs = [cas[(ir, S)][c[3]]['ci'] for c in targets]
        # overlap <CASCI|FCI> itself (unnormalised projection): a root with a tiny CAS component must not
        # win on the direction of that component (LiF@sa test, es_test/LiF_3.5_sa.log)
        got = assign(rows, refs)
        if adiabatic:                         # curves: the k-th CAS-like root of the irrep and spin
            got = {i: (caslike[c[3]], abs(numpy.vdot(rows[caslike[c[3]]][1], refs[i])))
                   for i, c in enumerate(targets)}
        pw = [float(numpy.linalg.norm(p) ** 2) for _, p in rows]
        top = max(got[i][0] for i in range(len(targets)))
        # 'mixed' (commit, 16/12): an out-of-space state mixes with the CAS state; reported, never counted
        # as a failure of eOBDF: the selected root has CAS weight < 0.7, or a root with intermediate CAS
        # weight (0.3-0.7) lies at or below the highest selected root of the block
        mid = [j for j in range(top + 1) if .3 <= pw[j] < .7]
        for i, c in enumerate(targets):
            j, ov = got[i]
            e, p = rows[j]
            ch = character(p, ncas, nelec(nel, S), ctx['nref'])
            mixed = pw[j] < .7 or bool([q for q in mid if q != j])
            out[key(c)] = dict(e=e, root=j, ovlp=ov, p_cas=pw[j], w2=ch['w2'], lead=ch['lead'], mixed=mixed,
                               intermediate_roots=[(q, rows[q][0], pw[q]) for q in mid])
        print('  FCI %s S=%d: %d spin-pure roots %s  <S^2> %s  (%.0f s)'
              % (ir, S, len(rows), [round(r[0], 8) for r in rows], [round(x, 6) for x in s2],
                 time.time() - t0), flush=True)
    out['_meta'] = fci_meta(ctx)
    res['fci'] = out
    for c in ctx['comps']:
        x = out[key(c)]
        # failure rule: the CAS part of the FCI state carries the CASCI character (normalised overlap)
        # and is a substantial part of it
        good = x['p_cas'] > .5 and x['ovlp'] / x['p_cas'] ** .5 > .7
        flag = '' if good else '  FLAG: CASCI character not found in FCI (failure rule)'
        if x['mixed']:
            flag += '  MIXED with out-of-space states (reported, not an eOBDF failure)'
        print('  %-18s FCI %.8f root %d  |<CAS|FCI>| %.3f  |P FCI|^2 %.3f  w2 %.3f%s'
              % (key(c), x['e'], x['root'], x['ovlp'], x['p_cas'], x['w2'], flag), flush=True)


# ------------------------------------------------------------------ eOBDF
def so_rdm123(ci, n, ne):
    '''spin-orbital ([alpha | beta]) RDMs: g1[p,q] = <p+ q>, G2[p,q,r,s] = <p+ q+ s r>,
    G3[p,q,r,s,t,u] = <p+ q+ r+ u t s> (None for fewer than three electrons)'''
    N = ne[0] + ne[1]
    cs = numpy.asarray(faddons.civec_spinless_repr([ci], n, [ne])).reshape(cistring.num_strings(2 * n, N), 1)
    if N >= 3:
        d1, d2, d3 = direct_spin1.make_rdm123(cs, 2 * n, (N, 0))
        return d1, d2.transpose(0, 2, 1, 3), d3.transpose(0, 2, 4, 1, 3, 5)
    d1, d2 = direct_spin1.make_rdm12(cs, 2 * n, (N, 0))
    return d1, d2.transpose(0, 2, 1, 3), None


def w3_expect(wt, ci, n, ne):
    '''<W3>_0 = <dc + dh + dv + w3> with the bare pieces of the normal-ordered three-body part'''
    dc, dh, dv, w3 = wt
    g1, G2, G3 = so_rdm123(ci, n, ne)
    e = dc + numpy.einsum('pq,pq', dh, g1) + .25 * numpy.einsum('pqrs,pqrs', dv, G2)
    if G3 is not None:
        e += numpy.einsum('pqrstu,pqrstu', w3, G3) / 36.
    return float(e)


def expect(op, ci, n, ne):
    c0, h1, g2 = op
    h2 = direct_nosym.absorb_h1e(h1, g2, n, ne, .5)
    return float(c0 + numpy.vdot(ci, direct_nosym.contract_2e(h2, ci, n, ne)))


def heff(ctx, gamma):
    '''bare CAS, eOBDF2 and eOBDF3 active Hamiltonians (spin free) in the natural orbitals of gamma'''
    ncore, ncas, osa = ctx['ncore'], ctx['ncas'], ctx['osa']
    occ, U = sym_eigh(gamma, osa)
    C = ctx['C'].copy()
    C[:, ncore:ncore + ncas] = C[:, ncore:ncore + ncas].dot(U)
    df = Downfold(ctx['mol'], C, ncore, ncas, ctx['nel'])
    df.frozen_idx = numpy.arange(ctx['nfz'])
    n, act = df.occupations(occ), df.act
    Hn = normal_order(df.enuc, df.h, df.v, n)
    cb = bare(Hn[0], Hn[1][numpy.ix_(act, act)], Hn[2][numpy.ix_(act, act, act, act)], n[act])
    h3, wt = screen.heff3(df, occ)
    out = dict(U=U, occ=occ, w3=wt, so={'CAS': cb, 'eOBDF2': build_exact(df, occ, s=1., keep3=False)[:3],
                                        'eOBDF3': h3})
    out['err'] = {}
    for lv, op in out['so'].items():
        c0, h1, g2, err = spinfree(*op, ncas)
        out[lv] = (c0, h1, g2)
        out['err'][lv] = (float(err), float(symmetry_error(h1, g2, osa)))
    return out


def variants(ctx, cas):
    '''{variant: (gamma, components solved with it)}; degenerate components share the term average'''
    m = ctx['m']
    gT = {t: numpy.mean([cas[(ir, S)][k]['dm'] for ir, k in cl], axis=0) for t, (S, cl) in m['terms'].items()}
    spread = {t: max(abs(cas[(ir, S)][k]['dm'] - gT[t]).max() for ir, k in cl)
              for t, (S, cl) in m['terms'].items() if len(cl) > 1}
    out = {'SS:' + t: (gT[t], [c for c in ctx['comps'] if c[0] == t]) for t in m['terms']}
    for t in m.get('o1', ()):        # option O1: each component of an axial Pi pair with its own gamma
        S, cl = m['terms'][t]
        for ir, k in cl:
            out['SS1:%s:%s' % (t, ir)] = (cas[(ir, S)][k]['dm'],
                                          [c for c in ctx['comps'] if c[0] == t and c[1] == ir])
    if m['sa']:
        out['SA'] = (numpy.mean([gT[t] for t in m['sa']], axis=0),
                     [c for c in ctx['comps'] if c[0] in m['sa']])
    t0 = next(iter(m['terms']))
    out['GS'] = (gT[t0], list(ctx['comps']))
    return out, spread


def stage_eobdf(ctx, res, cas):
    ncas, nel, osa = ctx['ncas'], ctx['nel'], ctx['osa']
    var, spread = variants(ctx, cas)
    out = {}
    print('  gamma spread within degenerate terms (max |gamma_comp - gamma_avg|): %s'
          % {t: float('%.1e' % x) for t, x in spread.items()}, flush=True)
    for vname, (gamma, comps) in var.items():
        t0 = time.time()
        H = heff(ctx, gamma)
        rows = {}
        byblock = {}
        for c in comps:
            byblock.setdefault((c[1], c[2]), []).append(c)
        for (ir, S), cl in byblock.items():
            ne = nelec(nel, S)
            refs = [faddons.transform_ci(cas[(ir, S)][c[3]]['ci'], ne, H['U']) for c in cl]
            nr = min(max(c[3] for c in cl) + 3, int(irrep_mask(ncas, ne, osa, irid(ctx, ir)).sum()))
            sol = {lv: solve_heff(*H[lv][1:], H[lv][0], ncas, ne, osa, irid(ctx, ir), S, nroots=nr,
                                 strict=True) for lv in ('eOBDF2', 'eOBDF3')}
            got = {lv: assign(sol[lv], refs) for lv in sol}
            if ctx['m'].get('adiabatic'):     # curves: energy order; the overlaps are diagnostics
                got = {lv: {i: (c[3], abs(numpy.vdot(sol[lv][c[3]][1], refs[i]))) for i, c in enumerate(cl)}
                       for lv in sol}
            for i, c in enumerate(cl):
                j2, o2 = got['eOBDF2'][i]
                j3, o3 = got['eOBDF3'][i]
                e3 = sol['eOBDF3'][j3][0]
                rows[key(c)] = dict(eOBDF2=sol['eOBDF2'][j2][0], eOBDF3=e3,
                                    **{'eOBDF3+<W3>0': e3 + w3_expect(H['w3'], refs[i], ncas, ne)},
                                    root2=j2, ovlp2=o2, root3=j3, ovlp3=o3, k_cas=c[3],
                                    e_cas_check=expect(H['CAS'], refs[i], ncas, ne) - cas[(ir, S)][c[3]]['e'])
        out[vname] = dict(states=rows, err=H['err'], occ=H['occ'].tolist(), t=time.time() - t0)
        print('  %-10s n = %s  spinfree/symmetry err %s  (%.0f s)'
              % (vname, numpy.round(H['occ'], 4).tolist(),
                 {lv: '%.0e/%.0e' % e for lv, e in H['err'].items()}, time.time() - t0), flush=True)
        for kk, x in rows.items():
            print('     %-18s eOBDF2 %.8f  eOBDF3 %.8f  +<W3>0 %.8f  root %d/%d (CASCI %d) ovlp %.3f/%.3f'
                  '  CAS check %.0e' % (kk, x['eOBDF2'], x['eOBDF3'], x['eOBDF3+<W3>0'], x['root2'],
                                        x['root3'], x['k_cas'], x['ovlp2'], x['ovlp3'], x['e_cas_check']),
                  flush=True)
    res['eobdf'] = dict(variants=out, gamma_spread=spread)
    o1 = {}
    for t in ctx['m'].get('o1', ()):  # rotation invariance of O1: both components, each with its own gamma
        S, cl = ctx['m']['terms'][t]
        for lv in ('eOBDF2', 'eOBDF3', 'eOBDF3+<W3>0'):
            es = [out['SS1:%s:%s' % (t, ir)]['states'][key((t, ir, S, k))][lv] for ir, k in cl]
            o1['%s %s' % (t, lv)] = float(max(es) - min(es))
    if o1:
        print('  O1 check, max - min over the components (Eh): %s'
              % {x: float('%.1e' % v) for x, v in o1.items()}, flush=True)
        res['eobdf']['o1_spread'] = o1
        res['eobdf']['o1_flags'] = o1_flags(ctx, out, o1)


def o1_flags(ctx, out, spread):
    '''enforced O1 check: the two components are related by the x<->y permutation, so their energies agree
    to solver precision; both must also land on the same root with overlap > 0.7 (the failure rule of the
    FCI assignment), since a common wrong root would not show in the spread'''
    flags = {}
    for t in ctx['m'].get('o1', ()):
        S, cl = ctx['m']['terms'][t]
        st = [out['SS1:%s:%s' % (t, ir)]['states'][key((t, ir, S, k))] for ir, k in cl]
        f = ['%s spread %.1e Eh > %.0e' % (lv, spread['%s %s' % (t, lv)], O1_TOL)
             for lv in ('eOBDF2', 'eOBDF3', 'eOBDF3+<W3>0') if spread['%s %s' % (t, lv)] > O1_TOL]
        f += ['%s differs between the components %s' % (r, [x[r] for x in st])
              for r in ('root2', 'root3') if len({x[r] for x in st}) > 1]
        f += ['%s %.3f <= 0.7' % (o, min(x[o] for x in st))
              for o in ('ovlp2', 'ovlp3') if min(x[o] for x in st) <= .7]
        if f:
            flags[t] = f
            print('  FLAG O1 %s: %s' % (t, '; '.join(f)), flush=True)
    return flags


def stage_dense(ctx, res, cas):
    '''the same quantities with the dense ActiveSpace solver (screen.py path): lowest eOBDF2/eOBDF3 roots
    of every block and <W3>_0 of every nondegenerate component, for the SS variants'''
    ncas, nel, osa = ctx['ncas'], ctx['nel'], ctx['osa']
    assert ncas <= 6, 'dense check is for small active spaces'
    var, _ = variants(ctx, cas)
    worst = 0.
    for vname, (gamma, comps) in var.items():
        if not vname.startswith('SS:'):
            continue
        H = heff(ctx, gamma)
        for c in comps:
            t, ir, S, k = c
            ne = nelec(nel, S)
            asp = ActiveSpace(ncas, ne, osa, irid(ctx, ir))
            w, u = numpy.linalg.eigh(asp.s2())
            P = u[:, abs(w - S * (S + 1)) < 1e-6]
            d = []
            for lv in ('eOBDF2', 'eOBDF3'):
                Hd = asp.operator(*H['so'][lv], None)
                ed = numpy.linalg.eigvalsh(P.T.dot(.5 * (Hd + Hd.T)).dot(P))[:3]
                en = [x[0] for x in solve_heff(*H[lv][1:], H[lv][0], ncas, ne, osa, irid(ctx, ir), S,
                                               nroots=3)]
                d.append(abs(numpy.array(en[:len(ed)]) - ed[:len(en)]).max())
            Hc = asp.operator(*H['so']['CAS'], None)
            ec, vc = numpy.linalg.eigh(P.T.dot(.5 * (Hc + Hc.T)).dot(P))
            e0 = cas[(ir, S)][k]['e']
            near = numpy.where(abs(ec - e0) < DEG)[0]
            if len(near) == 1:
                v = P.dot(vc[:, near[0]])
                ref = faddons.transform_ci(cas[(ir, S)][k]['ci'], ne, H['U'])
                d.append(abs(screen.w3exp(asp, H['w3'], v) - w3_expect(H['w3'], ref, ncas, ne)))
            worst = max(worst, max(d))
            print('  dense check %-18s |dE2| %.1e  |dE3| %.1e  |d<W3>0| %s'
                  % (key(c), d[0], d[1], '%.1e' % d[2] if len(d) > 2 else 'n/a (degenerate)'), flush=True)
    res['dense'] = dict(worst=worst, ok=bool(worst < 1e-8))
    print('  dense check worst %.1e Eh -> %s' % (worst, 'PASS' if worst < 1e-8 else 'FAIL'), flush=True)


# ------------------------------------------------------------------ SC-NEVPT2 on state-specific CASSCF
def follow_solver(mol, irep, S, nroots, ref):
    '''FCI solver returning, at every call, the root with maximum overlap with the previous one'''
    s = solver(mol, irep, S, 1)
    base = s.kernel
    st = dict(ref=ref, ci0=None, ovlp=[], root=[])

    def kernel(h1, h2, norb, ne, ci0=None, **kw):
        kw.pop('nroots', None)
        e, c = base(h1, h2, norb, ne, ci0=st['ci0'], nroots=nroots, **kw)
        e, c = numpy.atleast_1d(e), (list(c) if nroots > 1 else [c])
        ov = [abs(numpy.vdot(x, st['ref'])) for x in c]
        j = int(numpy.argmax(ov))
        st.update(ref=c[j], ci0=c)
        st['ovlp'].append(float(ov[j]))
        st['root'].append(j)
        return e[j], c[j]
    s.kernel = kernel
    s.follow = st
    return s


def stage_nevpt2(ctx, res, cas):
    mol, ncas, nel = ctx['mol'], ctx['ncas'], ctx['nel']
    out = {}
    for c in ctx['comps']:
        t, ir, S, k = c
        t0 = time.time()
        ne = nelec(nel, S)
        nr = min(k + EXTRA, int(irrep_mask(ncas, ne, ctx['osa'], irid(ctx, ir)).sum()))
        mc = mcscf.CASSCF(ctx['mf'], ncas, ne)
        mc.verbose = 0
        mc.fcisolver = follow_solver(mol, irid(ctx, ir), S, nr, cas[(ir, S)][k]['ci'])
        mc.conv_tol, mc.max_cycle_macro = 1e-9, 100
        mc.kernel(ctx['C'])
        st = mc.fcisolver.follow
        e2 = nevpt2_fc(mc, ctx['nfz'])
        out[key(c)] = dict(CASSCF=float(mc.e_tot), conv=bool(mc.converged), NEVPT2=float(mc.e_tot + e2),
                           min_ovlp=min(st['ovlp']), roots=sorted(set(st['root'])), t=time.time() - t0)
        x = out[key(c)]
        print('  %-18s SS-CASSCF %.8f conv %s  SC-NEVPT2 %.8f  following: min ovlp %.3f roots %s (%.0f s)'
              % (key(c), x['CASSCF'], x['conv'], x['NEVPT2'], x['min_ovlp'], x['roots'], x['t']), flush=True)
    # flags: an SS-CASSCF that ends on the energy of another target of the same irrep and spin (not a
    # declared degenerate partner) has collapsed (root flipping); a change of the followed root index
    # is reported as well.  Flagged states are kept in the data and marked in every summary.
    for c in ctx['comps']:
        x, flags = out[key(c)], []
        if x['roots'] != [c[3]]:
            flags.append('root index %s (target %d)' % (x['roots'], c[3]))
        for d in ctx['comps']:
            if d[0] != c[0] and (d[1], d[2]) == (c[1], c[2]) and d[3] < c[3] \
                    and abs(out[key(d)]['CASSCF'] - x['CASSCF']) < 1e-6:
                flags.append('collapsed onto %s' % key(d))
        if not x['conv']:
            flags.append('CASSCF not converged')
        x['flags'] = flags
        if flags:
            print('  FLAG SS-CASSCF %s: %s' % (key(c), '; '.join(flags)), flush=True)
    res['nevpt2'] = out


def stage_nevpt2sa(ctx, res, cas):
    """Row (b) of prereg_es.md (16/12): SC-NEVPT2 on the SA-CASSCF orbitals of es_dsrg.py.  The CASCI roots
    on those orbitals are assigned to the targets (SCF-orbital CASCI states) by the Hungarian algorithm on
    |<Phi_SCF|Phi_SA>|, computed with transform_ci and the active-orbital overlap C_SCF^T S C_SA; a target
    whose normalised overlap is below 0.7 is flagged (the failure rule of the FCI assignment)."""
    assert ctx.get('orbfile'), 'nevpt2sa needs SYSTEM@sa'
    mol, ncas, nel, ncore = ctx['mol'], ctx['ncas'], ctx['nel'], ctx['ncore']
    ctx0 = setup(ctx['name'], ctx['g'])
    cas0 = casci(ctx0)
    S_ao = mol.intor('int1e_ovlp')
    u = ctx0['C'][:, ncore:ncore + ncas].T.dot(S_ao).dot(ctx['C'][:, ncore:ncore + ncas])
    out = {}
    byblock = {}
    for c in ctx['comps']:
        byblock.setdefault((c[1], c[2]), []).append(c)
    for (ir, S), cl in byblock.items():
        ne = nelec(nel, S)
        refs = []
        for c in cl:
            r = faddons.transform_ci(cas0[(ir, S)][c[3]]['ci'], ne, u)
            refs.append(r / numpy.linalg.norm(r))
        got = assign([(x['e'], x['ci']) for x in cas[(ir, S)]], refs)
        if ctx['m'].get('adiabatic'):
            got = {i: (c[3], abs(numpy.vdot(cas[(ir, S)][c[3]]['ci'], refs[i]))) for i, c in enumerate(cl)}
        for i, c in enumerate(cl):
            j, ov = got[i]
            t0 = time.time()
            nr = len(cas[(ir, S)])
            mc = mcscf.CASCI(ctx['mf'], ncas, ne)
            mc.verbose = 0
            mc.fcisolver = follow_solver(mol, irid(ctx, ir), S, nr, cas[(ir, S)][j]['ci'])
            mc.kernel(ctx['C'])
            e2 = nevpt2_fc(mc, ctx['nfz'])
            flags = [] if ov > .7 else ['assignment overlap %.2f < 0.7' % ov]
            out[key(c)] = dict(CASCI=float(mc.e_tot), NEVPT2=float(mc.e_tot + e2), root=j, ovlp=float(ov),
                               flags=flags, t=time.time() - t0)
            print('  %-18s SA-orbital CASCI root %d (overlap %.3f) %.8f  SC-NEVPT2 %.8f%s'
                  % (key(c), j, ov, mc.e_tot, mc.e_tot + e2, '  FLAG ' + '; '.join(flags) if flags else ''),
                  flush=True)
    res['nevpt2sa'] = out


# ------------------------------------------------------------------ EOM-EE-CCSD (reference point)
def eom_roots(eom, nroots, orbsym_o, orbsym_v, ao, av):
    """energies, irreps (from the largest r1 or r2 element), singles fraction and active fraction of the
    EOM roots (ao, av: active occupied and virtual positions in the EOM occupied/virtual lists)"""
    e, v = eom.kernel(nroots=nroots)
    out = []
    for ek, vk in zip(numpy.atleast_1d(e), v if nroots > 1 else [v]):
        r1, r2 = eom.vector_to_amplitudes(vk)
        r2 = r2[1] if isinstance(r2, tuple) else r2          # triplet: (r2aa, r2ab)
        na = (numpy.linalg.norm(r1[numpy.ix_(ao, av)]) ** 2
              + numpy.linalg.norm(r2[numpy.ix_(ao, ao, av, av)]) ** 2)
        i, a = numpy.unravel_index(numpy.argmax(abs(r1)), r1.shape)
        j = numpy.unravel_index(numpy.argmax(abs(r2)), r2.shape)
        if abs(r1[i, a]) >= abs(r2[j]):
            ir = orbsym_o[i] ^ orbsym_v[a]
        else:
            ir = orbsym_o[j[0]] ^ orbsym_o[j[1]] ^ orbsym_v[j[2]] ^ orbsym_v[j[3]]
        n1, n2 = numpy.linalg.norm(r1) ** 2, numpy.linalg.norm(r2) ** 2
        out.append(dict(w=float(ek), irrep=int(ir), f1=float(n1 / (n1 + n2)), f_cas=float(na / (n1 + n2))))
    return out


def stage_eom(ctx, res, nsing=16, ntrip=8):
    """EOM-EE-CCSD on the RHF orbitals, frozen core.  The excited target k of an irrep and spin is the
    k-th EOM root of that irrep and spin in energy order (k counted without the ground state); its
    singles fraction ||r1||^2 / (||r1||^2 + ||r2||^2) is compared with the CASCI character (flag)."""
    from pyscf import cc
    m, mol, mf = ctx['m'], ctx['mol'], ctx['mf']
    if m['spin'] != 0 or not m.get('eom', True) or (ctx['name'] == 'H4' and abs(ctx['g'] - 1.2) < 1e-8):
        res['eom'] = dict(skipped='open-shell or degenerate ground state')
        print('  EOM-CCSD skipped (not a closed-shell ground state)', flush=True)
        return
    t0 = time.time()
    mycc = cc.RCCSD(mf, frozen=ctx['nfz'])
    mycc.verbose, mycc.conv_tol = 0, 1e-10
    mycc.max_cycle = 200
    mycc.kernel()
    if not mycc.converged:                   # e.g. ionic RHF of LiF at large R: reported, not used
        res['eom'] = dict(skipped='CCSD not converged')
        print('  EOM-CCSD skipped: CCSD not converged', flush=True)
        return
    osym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff))
    occ = numpy.where(mf.mo_occ > 0)[0][ctx['nfz']:]
    vir = numpy.where(mf.mo_occ == 0)[0]
    # active orbitals as columns of mf.mo_coeff (es_bench orbitals are the sorted SCF orbitals)
    Ca = ctx['C'][:, ctx['ncore']:ctx['ncore'] + ctx['ncas']]
    ov = abs(mf.mo_coeff.T.dot(mol.intor('int1e_ovlp')).dot(Ca))
    act = set(int(numpy.argmax(ov[:, p])) for p in range(ctx['ncas']))
    assert all(ov[:, p].max() > 1 - 1e-8 for p in range(ctx['ncas'])), 'active orbitals are not SCF orbitals'
    ao = [i for i, x in enumerate(occ) if x in act]
    av = [a for a, x in enumerate(vir) if x in act]
    roots = {0: eom_roots(cc.eom_rccsd.EOMEESinglet(mycc), nsing, osym[occ], osym[vir], ao, av),
             1: eom_roots(cc.eom_rccsd.EOMEETriplet(mycc), ntrip, osym[occ], osym[vir], ao, av)}
    ground = next(iter(m['terms']))
    gblock = {(ir, m['terms'][ground][0]) for ir, _ in m['terms'][ground][1]}
    out = {}
    for c in ctx['comps']:
        t, ir, S, k = c
        if t == ground:
            out[key(c)] = dict(e=float(mycc.e_tot), w=0., f1=None, flag='')
            continue
        idx = k - (1 if (ir, S) in gblock else 0)
        # k-th EOM root of the irrep and spin among those with >= 0.5 of ||r||^2 in the active space (the
        # model-space check of the FCI reference on the curves, applied to EOM everywhere; commit, 16/12)
        allr = [r for r in roots[S] if r['irrep'] == irid(ctx, ir)]
        cand = [r for r in allr if r['f_cas'] >= .5]
        upto = allr.index(cand[idx]) if idx < len(cand) else len(allr)
        skipped = [r for r in allr[:upto] if r['f_cas'] < .5]
        if idx >= len(cand):
            out[key(c)] = dict(e=None, w=None, f1=None, flag='root not found among %d roots' % len(roots[S]))
            continue
        r = cand[idx]
        w2 = res['cas']['comps'][key(c)]['w2']
        flag = 'character: CASCI doubly excited, EOM root single' if (w2 > .5 and r['f1'] > .5) else \
            ('character: CASCI single, EOM root doubles' if (w2 < .5 and r['f1'] < .5) else '')
        out[key(c)] = dict(e=float(mycc.e_tot + r['w']), w=r['w'], f1=r['f1'], f_cas=r['f_cas'], flag=flag,
                           skipped=[(round(x['w'] * HARTREE2EV, 3), round(x['f_cas'], 2)) for x in skipped])
    res['eom'] = dict(E_CCSD=float(mycc.e_tot), states=out, roots={str(s): v for s, v in roots.items()},
                      t=time.time() - t0)
    print('  CCSD %.8f  (%.0f s)' % (mycc.e_tot, time.time() - t0), flush=True)
    for kk, x in out.items():
        print('  %-18s EOM-CCSD %s  w %s eV  singles fraction %s  active fraction %s  %s%s'
              % (kk, '-' if x['e'] is None else '%.8f' % x['e'],
                 '-' if x['w'] is None else '%.3f' % (x['w'] * HARTREE2EV),
                 '-' if x['f1'] is None else '%.2f' % x['f1'],
                 '-' if x.get('f_cas') is None else '%.2f' % x['f_cas'], x['flag'],
                 '  skipped (eV, active fraction): %s' % x['skipped'] if x.get('skipped') else ''),
              flush=True)


# ------------------------------------------------------------------ summary
def term_energies(ctx, res):
    '''component-averaged term energies per method'''
    m = ctx['m']
    out = {}

    def add(meth, get):
        try:
            out[meth] = {t: float(numpy.mean([get(key((t, ir, S, k))) for ir, k in cl]))
                         for t, (S, cl) in m['terms'].items()}
        except (KeyError, TypeError):          # stage missing, or a state without a value
            pass
    add('CASCI', lambda q: res['cas']['comps'][q]['e'])
    # FCI only with the metadata of this run (or a result written before metadata existed, 18/12 16:20);
    # otherwise no FCI row and no errors: a job that skipped a locked fci stage reports FCI as pending
    if 'fci' in res and res['fci'].get('_meta') in (None, fci_meta(ctx)):
        add('FCI', lambda q: res['fci'][q]['e'])
    if 'nevpt2sa' in res:
        add('SC-NEVPT2 (SA orb.)', lambda q: res['nevpt2sa'][q]['NEVPT2'])
    if 'nevpt2' in res:
        add('SC-NEVPT2', lambda q: res['nevpt2'][q]['NEVPT2'])
        bad = [t for t, (S, cl) in m['terms'].items()
               if any(res['nevpt2'][key((t, ir, S, k))].get('flags') for ir, k in cl)]
        if bad and 'SC-NEVPT2' in out:
            out['SC-NEVPT2 (flagged: %s)' % ', '.join(bad)] = out.pop('SC-NEVPT2')
    if 'eom' in res and res['eom'].get('states'):
        add('EOM-CCSD', lambda q: res['eom']['states'][q]['e'])
    if 'eobdf' in res:
        for lv in ('eOBDF2', 'eOBDF3', 'eOBDF3+<W3>0'):
            add('SS-' + lv, lambda q: res['eobdf']['variants']['SS:' + q.split('|')[0]]['states'][q][lv])
            if 'SA' in res['eobdf']['variants']:
                add('SA-' + lv, lambda q: res['eobdf']['variants']['SA']['states'][q][lv])
            add('GS-' + lv, lambda q: res['eobdf']['variants']['GS']['states'][q][lv])
        if m.get('o1'):
            def o1get(q, lv):
                t, ir = q.split('|')[0], q.split('|')[1].split('/')[0]
                v = 'SS1:%s:%s' % (t, ir) if t in m['o1'] else 'SS:' + t
                return res['eobdf']['variants'][v]['states'][q][lv]
            bad = sorted(res['eobdf'].get('o1_flags', {}))
            for lv in ('eOBDF2', 'eOBDF3', 'eOBDF3+<W3>0'):
                add('SS(O1)-' + lv, lambda q: o1get(q, lv))
                if bad and 'SS(O1)-' + lv in out:
                    out['SS(O1)-%s (flagged: %s)' % (lv, ', '.join(bad))] = out.pop('SS(O1)-' + lv)
    return out


def summary(ctx, res):
    E = term_energies(ctx, res)
    terms = list(ctx['m']['terms'])
    t0 = terms[0]
    if 'FCI' not in E:
        print('  FCI pending (absent, incomplete or with other metadata): no errors vs FCI in this summary',
              flush=True)
    print('== %s %s: excitation energies (eV)%s'
          % (ctx['name'], ctx['g'], ', errors vs FCI' if 'FCI' in E else ''))
    for meth, et in E.items():
        line = '  %-20s' % meth
        for t in terms[1:]:
            de = (et[t] - et[t0]) * HARTREE2EV
            if 'FCI' in E and meth != 'FCI':
                de -= (E['FCI'][t] - E['FCI'][t0]) * HARTREE2EV
                line += '  %s %+.3f' % (t, de)
            else:
                line += '  %s %.3f' % (t, de)
        print(line, flush=True)
    res['terms'] = E


def lock(path, suffix, block=True):
    '''exclusive flock on path + suffix (released when the returned file is closed or the process ends);
    None if block=False and another process holds it'''
    f = open(path + suffix, 'a')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
    except BlockingIOError:
        f.close()
        return None
    return f


def save(path, res, mine, ctx=None):
    '''merge the keys computed in this run (mine) into the file as it is now, take the other keys from it,
    and replace it atomically, all under the flock of path.lock; with ctx, the summary is redone on the
    merged data'''
    lk = lock(path, '.lock')
    try:
        cur = json.load(open(path)) if os.path.exists(path) else {}
        for k in mine:
            cur[k] = res[k]
        for k in cur:
            if k not in mine:
                res[k] = cur[k]
        if ctx is not None:
            summary(ctx, res)
            cur['terms'] = res['terms']
        tmp = '%s.tmp%d' % (path, os.getpid())
        with open(tmp, 'w') as f:
            json.dump(cur, f, indent=1)
        os.replace(tmp, path)
    finally:
        lk.close()


STAGES = {'cas': None, 'fci': stage_fci, 'eobdf': stage_eobdf, 'dense': stage_dense, 'nevpt2': stage_nevpt2,
          'eom': lambda ctx, res, cas: stage_eom(ctx, res), 'nevpt2sa': stage_nevpt2sa}

if __name__ == '__main__':
    spec, stages, path = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
    base, _, orb = spec.partition('@')
    name, _, g = base.partition(':')
    g = tuple(float(x) for x in g.split(',')) if ',' in g else (float(g) if g else None)
    orbfile = None
    if orb:
        assert orb == 'sa', orb
        orbfile = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'es_dsrg',
                               base.replace(':', '_').replace(',', '_'), 'C.npy')
    assert all(s in STAGES for s in stages), stages
    res = json.load(open(path)) if os.path.exists(path) else {}
    assert res.get('system', spec) == spec, 'output file belongs to %s' % res.get('system')
    res['system'] = spec
    t0 = time.time()
    ctx = setup(name, g, orbfile)
    cas = stage_cas(ctx, res)          # always: cheap, and every stage follows the CASCI states
    mine = {'system', 'cas'}
    for s in stages:
        if s == 'fci':
            # an FCI result is written only after all its convergence asserts passed; a complete one with
            # the same metadata is not recomputed (18/12: C2 FCI runs as its own priority job, and the
            # later copy in lane_shci skips); a job that finds the stage locked by a live job skips it
            lk = lock(path, '.fci.lock', block=False)
            if lk is None:
                print('fci: another live job holds %s.fci.lock: stage skipped here' % path, flush=True)
                continue
            try:
                cur = json.load(open(path)) if os.path.exists(path) else {}
                old = cur.get('fci', {})
                if all(key(c) in old for c in ctx['comps']):
                    if old.get('_meta') == fci_meta(ctx):
                        print('fci: complete result with the same metadata already in %s, not recomputed'
                              % path, flush=True)
                        res['fci'] = old
                        continue
                    print('fci: stored result has no or different metadata: recomputed', flush=True)
                stage_fci(ctx, res, cas)
                mine.add('fci')
                save(path, res, mine)
            finally:
                lk.close()
            continue
        if STAGES[s] is not None:
            STAGES[s](ctx, res, cas)
            mine.add(s)
        save(path, res, mine)
    mine.add('terms')
    res.setdefault('terms', {})
    save(path, res, mine, ctx)
    print('done %.0f s' % (time.time() - t0), flush=True)
