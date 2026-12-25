'''SA-DSRG-MRPT2/3 for the SA sets of es_bench.py (prereg_es.md): Forte, spin-adapted sa-mrdsrg (independent
of M_S, as the state sets mix singlets and triplets), s = 0.5. For calc_type sa, Forte relaxes the reference
once and rediagonalises the dressed Hamiltonian in the full CAS (DSRG_MULTI_STATE SA_FULL), so states mix.
Orbitals: SA-CASSCF with the state set and weights of eOBDF-SA. Components of a degenerate state share its
weight; each state of the set has the same weight.
Two steps in two environments:
    python es_dsrg.py dump SYSTEM[:GEOM]        (pyscf venv) -> es_dsrg/<tag>/{FCIDUMP, meta.json, C.npy}
    python es_dsrg.py run es_dsrg/<tag> [...]   (forte env)  -> es_dsrg/<tag>/res_{cas,pt2,pt3}.json
- dump: the nfz lowest core orbitals (by the SA generalised Fock) are folded into the integrals. The
  orbitals are written in Pitzer order with Molpro labels, as in dsrg_dump.py.
- C.npy: all orbitals in es_bench order [frozen | core | active | virtual]. It serves the eOBDF-SA
  orbital control (es_bench.py SYSTEM[:GEOM]@sa).
- run: three Forte jobs (psi4 executable: $PSI4, default psi4 on PATH). Forte's FCIDUMP route ignores
  AVG_STATE unless patched: a local patch in forte/modules/objects_factory_fcidump.py calls
  make_state_weights_map as the psi4 route does (README). The input therefore sets NEL and MULTIPLICITY 1,
  so every state has the lowest M_S.
  - 'cas' (no correlation) checks Forte's SA-CASCI roots against the pyscf SA-CASSCF roots.
  - 'pt2' and 'pt3' give the SA-DSRG energies of every root of the set.
  - Targets are the k-th roots of their irrep and multiplicity, as in es_bench.
  - Forte keeps the root order through the relaxation by CI overlap (reorder_weights).'''
import json
import os
import subprocess
import sys

D = os.path.dirname(os.path.abspath(__file__))
PSI4 = os.environ.get('PSI4', 'psi4')
OUT = os.path.join(D, 'es_dsrg')
LABELS = {'C2v': ['A1', 'A2', 'B1', 'B2'], 'D2h': ['Ag', 'B1g', 'B2g', 'B3g', 'Au', 'B1u', 'B2u', 'B3u']}


def tagname(spec):
    return spec.replace(':', '_').replace(',', '_')


# ------------------------------------------------------------------ dump (pyscf environment)
def dump(spec):
    import numpy
    from pyscf import ao2mo, mcscf, scf, symm
    from pyscf.tools import fcidump

    import es_bench
    from dsrg_dump import MOLPRO

    name, _, g = spec.partition(':')
    g = tuple(float(x) for x in g.split(',')) if ',' in g else (float(g) if g else None)
    ctx = es_bench.setup(name, g)
    m, mol, mf = ctx['m'], ctx['mol'], ctx['mf']
    ncore, ncas, nel, nfz = ctx['ncore'], ctx['ncas'], ctx['nel'], ctx['nfz']
    # the SA set of eOBDF-SA; a system without one (CH2) averages all its target states (equal weight per
    # state), for the SC-NEVPT2-on-SA-orbitals row only (prereg_es.md, 16/12)
    sa_set = m['sa'] or list(m['terms'])
    weight = {}                                  # (irrep, S, k) -> weight
    for t in sa_set:
        S, cl = m['terms'][t]
        for ir, k in cl:
            weight[(ir, S, k)] = 1. / len(sa_set) / len(cl)
    blocks = sorted({(ir, S) for ir, S, _ in weight}, key=lambda b: (b[1], es_bench.irid(ctx, b[0])))
    solvers, w = [], []
    for ir, S in blocks:
        nr = max(k for i2, s2, k in weight if (i2, s2) == (ir, S)) + 1
        solvers.append(es_bench.solver(mol, es_bench.irid(ctx, ir), S, nr))
        w += [weight.get((ir, S, k), 0.) for k in range(nr)]
    mc = mcscf.CASSCF(mf, ncas, nel)
    mc.verbose = 0
    mcscf.state_average_mix_(mc, solvers, numpy.array(w))
    mc.conv_tol, mc.max_cycle_macro = 1e-10, 200
    mc.kernel(ctx['C'])
    assert mc.converged, 'SA-CASSCF not converged'
    C = mc.mo_coeff
    fock = mc.get_fock()
    eps = numpy.einsum('pi,pq,qi->i', C, fock, C)
    fz = list(numpy.argsort(eps[:ncore])[:nfz])
    order = fz + [i for i in range(ncore) if i not in fz] + list(range(ncore, C.shape[1]))
    C, eps = C[:, order], eps[order]
    osym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    # fold the frozen core
    Cc, Cn = C[:, :nfz], C[:, nfz:]
    hao = mf.get_hcore()
    dmc = 2 * Cc.dot(Cc.T)
    veff = scf.hf.get_veff(mol, dmc)
    h1 = Cn.T.dot(hao + veff).dot(Cn)
    ecore = mol.energy_nuc() + numpy.einsum('ij,ji->', dmc, hao + .5 * veff)
    n = Cn.shape[1]
    eri = ao2mo.restore(1, ao2mo.full(mol, Cn), n)
    os_, ep = osym[nfz:], eps[nfz:]
    nc = ncore - nfz
    space = numpy.array([0] * nc + [1] * ncas + [2] * (n - nc - ncas))
    pz = numpy.argsort(os_, kind='stable')
    os_, space, ep, h1 = os_[pz], space[pz], ep[pz], h1[numpy.ix_(pz, pz)]
    eri = eri[numpy.ix_(pz, pz, pz, pz)]
    grp = mol.groupname
    nirrep = len(MOLPRO[grp])

    def per(k):
        return [int(numpy.count_nonzero((os_ == h) & (space == k))) for h in range(nirrep)]
    so = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff))
    occ = mf.mo_occ
    docc = [int(numpy.count_nonzero((so == h) & (occ == 2))) for h in range(nirrep)]
    socc = [int(numpy.count_nonzero((so == h) & (occ == 1))) for h in range(nirrep)]
    for h in osym[:nfz]:
        docc[h] -= 1
    d = os.path.join(OUT, tagname(spec))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'FCIDUMP'), 'w') as f:
        f.write('&FCI\nNORB=%d,\nNELEC=%d,\nMS2=%d,\nUHF=.FALSE.,\n' % (n, mol.nelectron - 2 * nfz, mol.spin))
        f.write('ORBSYM=%s,\n' % ','.join(str(MOLPRO[grp][h]) for h in os_))
        f.write('ISYM=1,\nPNTGRP=%s,\n&END\n' % grp.upper())
        fcidump.write_eri(f, ao2mo.restore(8, eri, n), n, tol=1e-15)
        fcidump.write_hcore(f, h1, n, tol=1e-15)
        for i, e in enumerate(ep):
            f.write('%.16e %4d %4d %4d %4d\n' % (e, i + 1, 0, 0, 0))
        f.write('%.16e %4d %4d %4d %4d\n' % (ecore, 0, 0, 0, 0))
    numpy.save(os.path.join(d, 'C.npy'), C)
    es = list(numpy.asarray(mc.e_states, float))
    avg_state, avg_weight, roots, pos = [], [], {}, 0
    for (ir, S), s in zip(blocks, solvers):
        nr = s.nroots
        avg_state.append([int(es_bench.irid(ctx, ir)), 2 * S + 1, nr])
        avg_weight.append([float(x) for x in w[pos:pos + nr]])
        roots['%s/S%d' % (ir, S)] = es[pos:pos + nr]
        pos += nr
    targets = {es_bench.key(c): [int(es_bench.irid(ctx, c[1])), 2 * c[2] + 1, c[3]]
               for c in ctx['comps'] if c[0] in sa_set}
    meta = dict(spec=spec, group=grp, sa_set=sa_set, sa_set_is_eobdf_sa=bool(m['sa']),
                norb=n, restricted_docc=per(0), active=per(1), restricted_uocc=per(2),
                fcidump_docc=docc, fcidump_socc=socc, avg_state=avg_state, avg_weight=avg_weight,
                targets=targets, sa_casscf_roots=roots, E_SA_CASSCF=float(mc.e_tot))
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), indent=1)
    print('%s: SA-CASSCF %.10f converged; roots %s -> %s' % (spec, mc.e_tot, roots, d), flush=True)


# ------------------------------------------------------------------ run (forte environment)
INPUT = '''import json
import psi4
import forte
memory 4 gb
molecule {{
H
}}
set forte {{
  int_type             fcidump
  nel                  {nel}
  multiplicity         1
  fcidump_docc         {docc}
  fcidump_socc         {socc}
  active_space_solver  fci
  restricted_docc      {restricted_docc}
  active               {active}
  calc_type            sa
  avg_state            {avg_state}
  avg_weight           {avg_weight}
  e_convergence        12
  r_convergence        8
  mcscf_reference      false
{solver}
}}
energy('forte')
res = {{}}
for k, v in psi4.core.variables().items():
    if 'ENERGY' in k:
        try:
            res[k] = float(v)
        except TypeError:
            pass
json.dump(res, open('{res}', 'w'), indent=1)
'''
SOLVER = {'cas': '',
          'pt2': '  correlation_solver   sa-mrdsrg\n  corr_level           pt2\n  dsrg_s               0.5\n'
                 '  relax_ref            once\n  dsrg_multi_state     sa_full',
          'pt3': '  correlation_solver   sa-mrdsrg\n  corr_level           pt3\n  dsrg_s               0.5\n'
                 '  relax_ref            once\n  dsrg_multi_state     sa_full'}


def run(d):
    meta = json.load(open(os.path.join(d, 'meta.json')))
    lab = LABELS[meta['group']]
    if not os.path.lexists(os.path.join(d, 'INTDUMP')):
        os.symlink('FCIDUMP', os.path.join(d, 'INTDUMP'))
    head = open(os.path.join(d, 'FCIDUMP')).read(400)
    nel = int(head.split('NELEC=')[1].split(',')[0])
    out = {}
    for job in ('cas', 'pt2', 'pt3'):
        inp = INPUT.format(nel=nel, docc=meta['fcidump_docc'], socc=meta['fcidump_socc'],
                           restricted_docc=meta['restricted_docc'], active=meta['active'],
                           avg_state=meta['avg_state'], avg_weight=meta['avg_weight'], solver=SOLVER[job],
                           res='res_%s.json' % job)
        fi, fo = 'input_%s.dat' % job, 'output_%s.dat' % job
        open(os.path.join(d, fi), 'w').write(inp)
        p = subprocess.run([PSI4, '-n', '2', fi, fo], cwd=d, capture_output=True, text=True)
        if p.returncode:
            print('%s %s: psi4 exit %d\n%s' % (meta['spec'], job, p.returncode, p.stderr[-2000:]), flush=True)
            continue
        var = json.load(open(os.path.join(d, 'res_%s.json' % job)))
        out[job] = {}
        for kk, (h, mult, k) in meta['targets'].items():
            name = 'ENERGY ROOT %d %d%s' % (k, mult, lab[h].upper())
            out[job][kk] = var.get(name)
    # Forte's SA-CASCI roots vs the pyscf SA-CASSCF roots
    dev = None
    if 'cas' in out:
        ref = {}
        for blk, es in meta['sa_casscf_roots'].items():
            ir, S = blk.split('/S')
            for k, e in enumerate(es):
                ref['%d%s/%d' % (2 * int(S) + 1, ir, k)] = e
        dev = max(abs(out['cas'][kk] - ref['%d%s/%d' % (mult, lab[h], k)])
                  for kk, (h, mult, k) in meta['targets'].items() if out['cas'][kk] is not None)
    out['dE_cas_check'] = dev
    json.dump(out, open(os.path.join(d, 'res.json'), 'w'), indent=1)
    print('%s: Forte SA-CASCI vs pyscf SA-CASSCF max dev %s' % (meta['spec'], '%.1e' % dev if dev is not None
                                                                else '-'), flush=True)
    for kk in meta['targets']:
        vals = [out.get(j, {}).get(kk) for j in ('cas', 'pt2', 'pt3')]
        print('   %-18s %s' % (kk, '  '.join('%s %s' % (j, '-' if v is None else '%.10f' % v)
                                             for j, v in zip(('cas', 'pt2', 'pt3'), vals))), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'dump':
        for spec in sys.argv[2:]:
            dump(spec)
    elif sys.argv[1] == 'run':
        for d in sys.argv[2:]:
            run(d)
    else:
        sys.exit(__doc__)
