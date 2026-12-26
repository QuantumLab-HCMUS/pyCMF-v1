'''Direction 2: eOBDF3 many-body expansion over correlating orbitals around a common reference space.
N2/cc-pVDZ fc.  The 20 orbitals of the paper's CAS(10,20) (lambda_pairs selection) are split into
R = full-valence CAS(10,8) and 12 correlating orbitals in 8 symmetry-complete groups (pi and delta
pairs together).  Every space R + S is a full eOBDF3 calculation (paper protocol: gamma from the bare
CASCI of that space, NOs within irreps, build3 gamma-only, DMRG on H_eff):
    E_MBE(1) = E(R) + sum_g e_g,   e_g = E(R+g) - E(R)
    E_MBE(2) = E_MBE(1) + sum_{g<h} [E(R+g+h) - E(R) - e_g - e_h]
'full' = all groups = the paper's CAS(10,20).
    python t2_mbe.py out.json rb order [full] [M]'''
import itertools
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import ao2mo, fci, lib, mcscf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cas_select import lambda_pairs  # noqa: E402
from dmrg_eff import solve, spinfree  # noqa: E402
from n2setup import fci_ref, labels, n2  # noqa: E402
from obdf2 import Downfold  # noqa: E402
from obdf3 import sym_eigh  # noqa: E402
from oodf import build3  # noqa: E402

warnings.simplefilter('ignore')
lib.num_threads(2)
CAS_IRREP = {'Ag': 5, 'B1u': 4, 'B2u': 3, 'B3u': 3, 'B2g': 2, 'B3g': 2, 'B1g': 1}
PARTNER = {'B2u': 'B3u', 'B3u': 'B2u', 'B2g': 'B3g', 'B3g': 'B2g', 'Ag': 'B1g', 'B1g': 'Ag'}


def setup(rb):
    mol, hf = n2(rb)
    cas = mcscf.CASCI(hf, 20, 10)
    C, swaps = lambda_pairs(cas, hf.mo_coeff, CAS_IRREP, {'Ag': 1, 'B1u': 1})
    name, ids, e, occ = labels(mol, hf, C)
    act = list(range(2, 22))
    R = [p for p in act if occ[p] > 1.5]
    assert len(R) == 5
    for ir in ('B1u', 'B2g', 'B3g'):
        R.append(min((p for p in act if occ[p] < .5 and name[p] == ir), key=lambda p: e[p]))
    rest = sorted((p for p in act if p not in R), key=lambda p: e[p])
    groups, used = [], set()
    for p in rest:
        if p in used:
            continue
        q = [k for k in rest if k not in used and k != p and name[k] == PARTNER.get(name[p])
             and abs(e[k] - e[p]) < 1e-6]
        g = [p] + q[:1]
        used.update(g)
        groups.append(g)
    return dict(mol=mol, hf=hf, C=C, ids=ids, name=name, e=e, R=sorted(R), groups=groups, swaps=swaps)


def energy(ctx, space, M, tag):
    mol, hf, C, ids = ctx['mol'], ctx['hf'], ctx['C'], ctx['ids']
    space = sorted(space)
    ncas = len(space)
    others = [p for p in range(2, C.shape[1]) if p not in space]
    Cs = C[:, [0, 1] + space + others].copy()
    osa = ids[space]
    cas = mcscf.CASCI(hf, ncas, 10)
    if ncas <= 14:
        cas.fcisolver = fci.direct_spin0_symm.FCI(mol)
        cas.fcisolver.wfnsym, cas.fcisolver.conv_tol, cas.fcisolver.max_cycle = 0, 1e-12, 500
        cas.kernel(Cs)
        assert numpy.all(cas.fcisolver.converged), 'bare CASCI not converged'
        e_bare, dm = cas.e_tot, cas.fcisolver.make_rdm1(cas.ci, ncas, 10)
    else:
        h1, ecore = cas.get_h1eff(Cs)
        g2 = ao2mo.restore(1, ao2mo.full(mol, Cs[:, 2:2 + ncas]), ncas)
        e_bare, dm = solve(h1, g2, ecore, ncas, 10, osa, M=M, tag='b' + tag, lowmem=True)
    occ, U = sym_eigh(dm, osa)
    Cs[:, 2:2 + ncas] = Cs[:, 2:2 + ncas].dot(U)
    df = Downfold(mol, Cs, 2, ncas, 10)
    df.frozen_idx = numpy.array([0, 1])
    c, h, v, _ = build3(df, occ, 1., singles1=True, singles2=True)
    c0, h1e, g2e, err = spinfree(c, h, v, ncas)
    assert err < 1e-8, err
    e_df = solve(h1e, g2e, c0, ncas, 10, osa, M=M, tag='e' + tag, lowmem=True)[0]
    return float(e_bare), float(e_df), occ.tolist()


def mbe(data, ng, order, key):
    E = {}
    eR = data['R'][key]
    inc1 = {g: data['%d' % g][key] - eR for g in range(ng)}
    E[1] = eR + sum(inc1.values())
    if order >= 2:
        E[2] = E[1] + sum(data['%d,%d' % (g, h)][key] - eR - inc1[g] - inc1[h]
                          for g, h in itertools.combinations(range(ng), 2))
    return E


if __name__ == '__main__':
    out, rb, order = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    full = len(sys.argv) > 4 and sys.argv[4] == 'full'
    M = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
    ctx = setup(rb)
    ng = len(ctx['groups'])
    data = json.load(open(out)) if os.path.exists(out) else {}
    data.update({'R_bohr': rb, 'FCI': fci_ref(rb), 'R_orb': [int(p) for p in ctx['R']],
                 'groups': [[int(p) for p in g] for g in ctx['groups']],
                 'group_irreps': [[str(ctx['name'][p]) for p in g] for g in ctx['groups']],
                 'group_e': [[float(ctx['e'][p]) for p in g] for g in ctx['groups']]})
    jobs = [('R', [])] + [('%d' % g, [g]) for g in range(ng)]
    if order >= 2:
        jobs += [('%d,%d' % gh, list(gh)) for gh in itertools.combinations(range(ng), 2)]
    if full:
        jobs.append(('full', list(range(ng))))
    for key, gs in jobs:
        if key in data:
            continue
        t0 = time.time()
        space = ctx['R'] + sum((ctx['groups'][g] for g in gs), [])
        eb, ed, occ = energy(ctx, space, M, '%s_%.3f' % (key.replace(',', '-'), rb))
        data[key] = {'bare': eb, 'eOBDF3': ed, 'ncas': len(space), 'n': occ, 't': time.time() - t0}
        print('%-6s ncas %2d  bare %.8f  eOBDF3 %.8f  (%+.2f mEh vs FCI)  %.0fs'
              % (key, len(space), eb, ed, (ed - data['FCI']) * 1e3, time.time() - t0), flush=True)
        json.dump(data, open(out, 'w'), indent=1)
    for k in ('bare', 'eOBDF3'):
        E = mbe(data, ng, order, k)
        line = ' '.join('MBE(%d) %+.2f' % (o, (E[o] - data['FCI']) * 1e3) for o in sorted(E))
        if 'full' in data:
            line += '  full %+.2f  MBE-full: %s' % (
                (data['full'][k] - data['FCI']) * 1e3,
                ' '.join('%+.3f' % ((E[o] - data['full'][k]) * 1e3) for o in sorted(E)))
        print('%-7s R %+.2f  %s  (mEh vs FCI)' % (k, (data['R'][k] - data['FCI']) * 1e3, line), flush=True)
