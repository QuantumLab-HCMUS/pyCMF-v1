'''Development tests of eOBDF excited states on systems OUTSIDE the benchmark (prereg_es.md), with a choice of
the one orbital set used for all states:
  NH2+, SiH2, PH2+  isovalent with CH2 (1 1A1, 2 1A1 doubly excited, 1B1 open-shell singlet, 3B1)
  NH, OH+           pi^2 like O2 (X 3Sigma-, a 1Delta (A1 + A2, averaged), b 1Sigma+), ROHF ground state
  CH+               X 1Sigma+, a 3Pi, A 1Pi (sigma -> pi; Pi components have different gamma, averaged), as a
                    model of the Pi states of the benchmark (C2 A 1Pi_u)
    python es_dev.py SYSTEM[:r,theta]@ORB STAGES out.json        (STAGES as in es_bench.py)
ORB  rhf   SCF of the ground state as es_bench.setup (RHF, or ROHF of the open-shell ground state)
     rohf  ROHF of the lowest triplet (3B1)
     ivo   RHF occupied + improved virtual orbitals, F - J_h + K_h/2 (V^(N-1) field, HOMO h, configuration
           average of the h -> a singlet and triplet)
     sa    SA-CASSCF over the target states (the 'sa' list, else all), equal weight per state, degenerate
           components averaged
     cas-T SS-CASSCF of term T (spaces removed, e.g. cas-11B1; lowest root of its irrep and spin only)
     saob  OB orbitals of the state-averaged gamma (es_ob.py; gamma only, no 2-RDM), same state set as sa
     ob-T  OB orbitals of the gamma of term T (es_ob.py)
     npy=TAG  the orbitals of an earlier run es_dev/TAG.npy
The orbitals are written to es_dev/<tag>.npy in the [frozen | core | active | virtual] order of
es_bench.setup and the es_bench stages are run on them.'''
import json
import os
import sys
import time

import numpy
from pyscf import gto, mcscf, scf

import es_bench as B
from st_gap import ah2, diat

D = os.path.dirname(os.path.abspath(__file__))
CH2_TERMS = {'1 1A1': (0, [('A1', 0)]), '2 1A1': (0, [('A1', 1)]), '1 1B1': (0, [('B1', 0)]),
             '1 3B1': (1, [('B1', 0)])}
B.SYSTEMS['NH2+'] = dict(atom=lambda g: ah2('N')(*(g or (1.03, 150.))), charge=1, basis='cc-pvdz',
                         group='C2v', spin=0, nfz=1, core={'A1': 1}, act={'A1': 3, 'B1': 1, 'B2': 2}, nel=6,
                         terms=CH2_TERMS, sa=None)
B.SYSTEMS['SiH2'] = dict(atom=lambda g: ah2('Si')(*(g or (1.48, 118.))), charge=0, basis='cc-pvdz',
                         group='C2v', spin=0, nfz=5, core={'A1': 3, 'B1': 1, 'B2': 1},
                         act={'A1': 3, 'B1': 1, 'B2': 2}, nel=6, terms=CH2_TERMS, sa=None)
B.SYSTEMS['PH2+'] = dict(B.SYSTEMS['SiH2'], atom=lambda g: ah2('P')(*(g or (1.41, 122.))), charge=1)
PI2_TERMS = {'X 3S-': (1, [('A2', 0)]), 'a 1D': (0, [('A1', 0), ('A2', 0)]), 'b 1S+': (0, [('A1', 1)])}
for _n, _a, _r in (('NH', 'N', 1.0362), ('OH+', 'O', 1.0289)):
    B.SYSTEMS[_n] = dict(atom=lambda g, a=_a, r=_r: diat(a, 'H')(*(g or (r,))), charge=int(_n == 'OH+'),
                         basis='cc-pvdz', group='C2v', spin=2, occ={'A1': (3, 3), 'B1': (1, 0), 'B2': (1, 0)},
                         nfz=1, core={'A1': 1}, act={'A1': 3, 'B1': 1, 'B2': 1}, nel=6, terms=PI2_TERMS,
                         sa=list(PI2_TERMS))
B.SYSTEMS['CH+'] = dict(atom=lambda g: diat('C', 'H')(*(g or (1.1309,))), charge=1, basis='cc-pvdz',
                        group='C2v', spin=0, nfz=1, core={'A1': 1}, act={'A1': 3, 'B1': 1, 'B2': 1}, nel=4,
                        terms={'X 1S+': (0, [('A1', 0)]), 'a 3P': (1, [('B1', 0), ('B2', 0)]),
                               'A 1P': (0, [('B1', 0), ('B2', 0)])}, sa=['X 1S+', 'a 3P', 'A 1P'])
# CH+x: the same states with the gamma of ONE real component (Pi_x) instead of the component average
B.SYSTEMS['CH+x'] = dict(B.SYSTEMS['CH+'], terms={'X 1S+': (0, [('A1', 0)]), 'a 3Px': (1, [('B1', 0)]),
                                                  'A 1Px': (0, [('B1', 0)])}, sa=None)
DEV = ('NH2+', 'SiH2', 'PH2+', 'NH', 'OH+', 'CH+', 'CH+x')
_make_mol = B.make_mol


def make_mol(m, g, spin=None):
    if 'charge' not in m:
        return _make_mol(m, g)
    return gto.M(atom=m['atom'](g), basis=m['basis'], charge=m['charge'],
                 spin=m['spin'] if spin is None else spin, symmetry=m['group'], verbose=0)


B.make_mol = make_mol


def ordered(mf, C, m, ncas, nel):
    '''[core | active | virtual] by irrep counts (all core frozen in these systems)'''
    assert m['nfz'] == sum(m['core'].values())
    return mcscf.sort_mo_by_irrep(mcscf.CASCI(mf, ncas, nel), C, m['act'], m['core'])


def orbitals(name, g, orb):
    m = B.SYSTEMS[name]
    ncas, nel = sum(m['act'].values()), m['nel']
    if orb == 'rhf':
        return B.setup(name, g)['C']
    if orb.startswith('npy='):                  # orbitals of another es_dev run, e.g. npy=CH+_sa
        return numpy.load(os.path.join(D, 'es_dev', orb[4:] + '.npy'))
    if orb == 'saob' or orb.startswith('ob-'):
        import es_ob
        ts = (m['sa'] or list(m['terms'])) if orb == 'saob' else \
            [next(t for t in m['terms'] if t.replace(' ', '') == orb[3:])]
        return es_ob.ob_orbitals(name, g, ts)[0]
    mol = make_mol(m, g)
    if orb in ('rohf', 'ivo'):
        assert m['spin'] == 0, 'rohf/ivo: closed-shell ground state only'
        mf = scf.RHF(mol).run(conv_tol=1e-11)
        assert mf.converged
    if orb == 'rohf':
        mt = scf.ROHF(make_mol(m, g, spin=2)).run(conv_tol=1e-11)
        assert mt.converged
        return ordered(mt, mt.mo_coeff, m, ncas, B.nelec(nel, 1))
    if orb == 'ivo':
        nocc = mol.nelectron // 2
        ch = mf.mo_coeff[:, nocc - 1:nocc]
        vj, vk = mf.get_jk(mol, ch.dot(ch.T))
        Cv = mf.mo_coeff[:, nocc:]
        e, u = numpy.linalg.eigh(Cv.T.dot(mf.get_fock() - vj + .5 * vk).dot(Cv))
        C = numpy.hstack([mf.mo_coeff[:, :nocc], Cv.dot(u)])
        return ordered(mf, C, m, ncas, nel)
    assert orb == 'sa' or orb.startswith('cas-'), orb
    ctx = B.setup(name, g)
    mf = ctx['mf']
    if orb == 'sa':
        sa = m['sa'] or list(m['terms'])
        weight = {(ir, S, k): 1. / len(sa) / len(cl) for S, cl in (m['terms'][t] for t in sa) for ir, k in cl}
    else:                                   # cas-<term without spaces>: SS-CASSCF of that term (lowest root)
        t = next(t for t in m['terms'] if t.replace(' ', '') == orb[4:])
        S, cl = m['terms'][t]
        assert all(k == 0 for _, k in cl), 'cas-: lowest root of its irrep and spin only (no root following)'
        weight = {(ir, S, 0): 1. / len(cl) for ir, _ in cl}
    blocks = sorted({(ir, S) for ir, S, _ in weight})
    solvers, w = [], []
    for ir, S in blocks:
        nr = max(k for i2, s2, k in weight if (i2, s2) == (ir, S)) + 1
        solvers.append(B.solver(mol, B.irid(ctx, ir), S, nr))
        w += [weight.get((ir, S, k), 0.) for k in range(nr)]
    mc = mcscf.CASSCF(mf, ncas, nel)
    mc.verbose = 0
    mcscf.state_average_mix_(mc, solvers, numpy.array(w))
    mc.conv_tol, mc.max_cycle_macro = 1e-10, 200
    mc.kernel(ctx['C'])
    assert mc.converged, 'SA-CASSCF not converged'
    return mc.mo_coeff


if __name__ == '__main__':
    spec, stages, path = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
    base, _, orb = spec.partition('@')
    name, _, g = base.partition(':')
    g = tuple(float(x) for x in g.split(',')) if g else None
    assert name in DEV, 'development systems only'
    os.makedirs(os.path.join(D, 'es_dev'), exist_ok=True)
    orbfile = os.path.join(D, 'es_dev', spec.replace(':', '_').replace(',', '_').replace('@', '_') + '.npy')
    t0 = time.time()
    numpy.save(orbfile, orbitals(name, g, orb or 'rhf'))
    res = json.load(open(path)) if os.path.exists(path) else {}
    res['system'] = spec
    ctx = B.setup(name, g, orbfile)
    cas = B.stage_cas(ctx, res)
    for s in stages:
        if B.STAGES[s] is not None:
            B.STAGES[s](ctx, res, cas)
        json.dump(res, open(path, 'w'), indent=1)
    B.summary(ctx, res)
    json.dump(res, open(path, 'w'), indent=1)
    print('done %.0f s' % (time.time() - t0), flush=True)
