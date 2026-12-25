'''FCIDUMP files of the frozen-core CASSCF Hamiltonians behind the SC-NEVPT2 numbers, for DSRG-MRPT3 in
Forte (Li & Evangelista, JCP 146, 124132 (2017)), run by dsrg_run.py in the Forte environment.
The CASSCF is redone as in the producing script (nevpt_fc.mc_st for st_gap/st_tm results, run3.setup for
the curves) and checked against the stored energy; orbitals are brought to the form used for NEVPT2
(tight CI, symmetry-adapted canonical core/virtual and natural active orbitals); the nfz lowest core
orbitals are folded into h and the constant (as in st_gap.nevpt2_fc).  Orbitals are written in Pitzer
order (blocks by irrep; pyscf irrep ids equal Cotton's order for C2v and D2h) with Molpro ORBSYM labels,
ISYM and PNTGRP, as forte.proc.fcidump_from_file expects; the canonical orbital energies are appended.
    python dsrg_dump.py st  st_CH2.json [...]
    python dsrg_dump.py pes HFdz hfdz_s1.0.json [...]
    python dsrg_dump.py check dsrg/CH2_1A1           (re-read: CASCI on the dumped Hamiltonian)
Output: dsrg/<tag>/FCIDUMP and dsrg/<tag>/meta.json (Forte options, pyscf energies, references).'''
import copy
import json
import os
import sys

import numpy
from pyscf import ao2mo, fci, gto, mcscf, scf, symm
from pyscf.tools import fcidump

import nevpt_fc
import run3

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dsrg')
# Cotton (psi4) index -> Molpro label (forte.proc.fcidump._irrep_map)
MOLPRO = {'C1': [1], 'C2v': [1, 4, 2, 3], 'D2h': [1, 4, 6, 7, 8, 5, 3, 2]}


def fold(mc, nfz):
    '''frozen-core Hamiltonian over [other core | active | virtual] in the NEVPT2 orbitals:
    (h1, eri (4-fold), ecore, orbsym, eps, ncore kept, active natural occupations, frozen irreps)'''
    mol, ncore = mc.mol, mc.ncore
    s = copy.copy(mc.fcisolver)
    s.conv_tol = 1e-12
    h1c, e0 = mc.get_h1eff()
    ci = s.kernel(h1c, mc.get_h2eff(), mc.ncas, mc.nelecas, ci0=mc.ci, ecore=e0)[1]
    C, ci, eps = mc.canonicalize(mc.mo_coeff, ci=ci, cas_natorb=True, verbose=0)[:3]
    osym = getattr(C, 'orbsym', None)
    if osym is None:
        osym = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C) if mol.symmetry else [0] * C.shape[1]
    fz = numpy.argsort(eps[:ncore])[:nfz]
    keep = numpy.setdiff1d(numpy.arange(C.shape[1]), fz)
    Cc, Cn = C[:, fz], C[:, keep]
    hao = mc.get_hcore()
    dmc = 2 * Cc.dot(Cc.T)
    veff = scf.hf.get_veff(mol, dmc)
    h1 = Cn.T.dot(hao + veff).dot(Cn)
    ecore = mol.energy_nuc() + numpy.einsum('ij,ji->', dmc, hao + .5 * veff)
    eri = ao2mo.full(mol, Cn)
    nat = numpy.diag(s.make_rdm1(ci, mc.ncas, mc.nelecas))
    osym = numpy.asarray(osym)
    return h1, eri, ecore, osym[keep], eps[keep], ncore - nfz, nat, osym[fz]


def group(mol):
    g = mol.groupname if mol.symmetry else 'C1'
    g = {'Dooh': 'D2h', 'Coov': 'C2v'}.get(g, g)
    assert g in MOLPRO, g
    return g


def dump(tag, mc, nfz, info):
    '''write dsrg/<tag>/FCIDUMP (Pitzer order) and meta.json'''
    mol = mc.mol
    h1, eri, ecore, osym, eps, nc, nat, ofz = fold(mc, nfz)
    g = group(mol)
    nirrep = len(MOLPRO[g])
    n, ncas = len(osym), mc.ncas
    space = numpy.array([0] * nc + [1] * ncas + [2] * (n - nc - ncas))
    order = numpy.argsort(osym, kind='stable')               # by irrep, [core | active | virtual] in each
    osym, space, eps, h1 = osym[order], space[order], eps[order], h1[numpy.ix_(order, order)]
    eri = ao2mo.restore(1, eri, n)[numpy.ix_(order, order, order, order)]
    per = lambda k: [int(numpy.count_nonzero((osym == h) & (space == k))) for h in range(nirrep)]  # noqa: E731
    nel = mol.nelectron - 2 * nfz
    spin = mc.fcisolver.spin if getattr(mc.fcisolver, 'spin', None) is not None else mol.spin
    wfnsym = mc.fcisolver.wfnsym if mol.symmetry else 0
    wfnsym = symm.irrep_name2id(mol.groupname, wfnsym) if isinstance(wfnsym, str) else int(wfnsym or 0)
    # reference determinant per irrep (SCF occupations, frozen core removed): Forte's SCFInfo only
    mf = mc._scf
    so = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff)) if mol.symmetry \
        else numpy.zeros(mol.nao, int)
    docc = [int(numpy.count_nonzero((so == h) & (mf.mo_occ == 2))) for h in range(nirrep)]
    socc = [int(numpy.count_nonzero((so == h) & (mf.mo_occ == 1))) for h in range(nirrep)]
    for h in ofz:
        docc[h] -= 1
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'FCIDUMP'), 'w') as f:
        f.write('&FCI\nNORB=%d,\nNELEC=%d,\nMS2=%d,\nUHF=.FALSE.,\n' % (n, nel, spin))
        f.write('ORBSYM=%s,\n' % ','.join(str(MOLPRO[g][h]) for h in osym))
        f.write('ISYM=%d,\nPNTGRP=%s,\n&END\n' % (MOLPRO[g][wfnsym], g.upper()))
        fcidump.write_eri(f, ao2mo.restore(8, eri, n), n, tol=1e-15)
        fcidump.write_hcore(f, h1, n, tol=1e-15)
        for i, e in enumerate(eps):
            f.write('%.16e %4d %4d %4d %4d\n' % (e, i + 1, 0, 0, 0))
        f.write('%.16e %4d %4d %4d %4d\n' % (ecore, 0, 0, 0, 0))
    meta = dict(info, tag=tag, group=g, norb=n, nelec=nel, spin=int(spin), root_sym=int(wfnsym),
                multiplicity=int(spin) + 1, restricted_docc=per(0), active=per(1), restricted_uocc=per(2),
                fcidump_docc=docc, fcidump_socc=socc, E_CASSCF_pyscf=float(mc.e_tot), nat_occ=nat.tolist())
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), indent=1)
    return d


def tagname(s):
    return s.replace('+', 'p').replace('-', 'm').replace('<', '').replace('>', '')


def mc_pes(name, r):
    '''CASSCF of run3.setup without the reference computation'''
    sd = run3.SYS[name]
    mol = gto.M(atom=sd['geom'] % r, basis=sd['basis'], verbose=0, symmetry=sd.get('symm', True))
    hf = scf.RHF(mol)
    hf.irrep_nelec = sd.get('irrep_nelec', {})
    hf.run(conv_tol=1e-11)
    mc = mcscf.CASSCF(hf, sd['ncas'], sd['nel'])
    mc.fcisolver = fci.addons.fix_spin_(mc.fcisolver, ss=0)      # singlet, as in run3.setup
    mc.fcisolver.wfnsym = 0
    mc.conv_tol = 1e-9
    mc.max_cycle_macro = 200
    mo0 = None
    if 'cas_irrep' in sd:
        mo0 = mcscf.sort_mo_by_irrep(mc, hf.mo_coeff, sd['cas_irrep'], sd['core_irrep'])
    mc.kernel(mo0)
    return mc, sd.get('nfrozen', 0)


def read(fname):
    '''FCIDUMP as forte.proc.fcidump_from_file(convert_to_psi4=True) reads it: one key per header line,
    Molpro labels mapped back to Cotton's order, [integrals | 2-index | 1-index | constant]'''
    head = {}
    with open(fname) as f:
        assert f.readline().strip() == '&FCI'
        nskip = 1
        for line in f:
            nskip += 1
            if 'END' in line:
                break
            k, v = line.split('=')
            head[k] = v.strip().rstrip(',')
    g = {k.upper(): k for k in MOLPRO}[head.get('PNTGRP', 'C1').upper()]
    inv = {m: c for c, m in enumerate(MOLPRO[g])}
    n = int(head['NORB'])
    raw = numpy.loadtxt(fname, skiprows=nskip)
    x, idx = raw[:, 0], raw[:, 1:].astype(int) - 1
    h1, eri = numpy.zeros((n, n)), numpy.zeros((n, n, n, n))
    ecore = 0.
    for v, (p, q, r, s) in zip(x, idx):
        if p < 0:
            ecore = v
        elif r >= 0:
            for i, j, k, m in ((p, q, r, s), (q, p, r, s), (p, q, s, r), (q, p, s, r)):
                eri[i, j, k, m] = eri[k, m, i, j] = v
        elif q >= 0:
            h1[p, q] = h1[q, p] = v
    return dict(NORB=n, NELEC=int(head['NELEC']), MS2=int(head['MS2']), ECORE=ecore, H1=h1, H2=eri,
                ORBSYM=[inv[int(t)] for t in head['ORBSYM'].split(',')], ISYM=inv[int(head['ISYM'])])


def check(d):
    '''re-read a dump with pyscf: CASCI on the dumped Hamiltonian must give the CASSCF energy'''
    from pyscf import fci
    meta = json.load(open(os.path.join(d, 'meta.json')))
    r = read(os.path.join(d, 'FCIDUMP'))
    n, nc = r['NORB'], sum(meta['restricted_docc'])
    osym = numpy.asarray(r['ORBSYM'])
    assert r['ISYM'] == meta['root_sym']
    space = numpy.zeros(n, int)
    for h in range(len(meta['active'])):
        idx = numpy.where(osym == h)[0]
        space[idx[meta['restricted_docc'][h]:]] = 1
        space[idx[meta['restricted_docc'][h] + meta['active'][h]:]] = 2
    core, act = numpy.where(space == 0)[0], numpy.where(space == 1)[0]
    assert len(core) == nc
    h1, eri = r['H1'], r['H2']
    J = numpy.einsum('pqkk->pq', eri[:, :, core][:, :, :, core])
    K = numpy.einsum('pkkq->pq', eri[:, core][:, :, core])
    e = r['ECORE'] + 2 * h1[core, core].sum() + 2 * J[core, core].sum() - K[core, core].sum()
    ha = (h1 + 2 * J - K)[numpy.ix_(act, act)]
    ga = eri[numpy.ix_(act, act, act, act)]
    s = fci.direct_spin1_symm.FCI()
    s.spin, s.wfnsym, s.conv_tol = meta['spin'], meta['root_sym'], 1e-12
    ncas, ne = len(act), meta['nelec'] - 2 * nc
    s.orbsym = osym[act]
    ea = s.kernel(ha, ga, ncas, ((ne + meta['spin']) // 2, (ne - meta['spin']) // 2), ecore=e)[0]
    print('%-22s CASCI(dump) %.10f  CASSCF %.10f  diff %.1e' % (
        meta['tag'], ea, meta['E_CASSCF_pyscf'], ea - meta['E_CASSCF_pyscf']), flush=True)
    return abs(ea - meta['E_CASSCF_pyscf'])


if __name__ == '__main__':
    kind, files = sys.argv[1], sys.argv[2:]
    if kind == 'check':
        sys.exit(int(max(check(d) for d in files) > 1e-8))
    name = None
    if kind == 'pes':
        name, files = files[0], files[1:]
    for f in files:
        for r in json.load(open(f)):
            if kind == 'st':
                mc, nfz = nevpt_fc.mc_st(r)
                tag = tagname('%s_%s' % (r['mol'], r['state']))
                info = {k: r.get(k) for k in ('mol', 'state', 'geom', 'ref', 'CASSCF', 'NEVPT2', 'eOBDF2',
                                              'eOBDF3', 'eOBDF3+<W3>')}
            else:
                mc, nfz = mc_pes(name, r['R'])
                tag = '%s_R%.4f' % (name, r['R'])
                info = {k: r.get(k) for k in ('R', 'ref', 'CASSCF', 'NEVPT2')}
            info['source'] = os.path.abspath(f)
            dE = abs(mc.e_tot - r['CASSCF'])
            d = dump(tag, mc, nfz, info)
            print('%-22s CASSCF reproduced to %.1e Eh -> %s' % (tag, dE, d), flush=True)
            assert dE < 1e-6, 'CASSCF not reproduced'
