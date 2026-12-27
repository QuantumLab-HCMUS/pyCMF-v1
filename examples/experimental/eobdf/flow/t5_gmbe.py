'''MBE with ONE global ensemble (gamma) for every subproblem (mflow.build3_sub).
H chains: units = split-localised H2 (or H4) units; gamma = bare LASCI product (self-consistent),
orbitals = unit NOs; E(T) = lowest root of H_T (units outside T stay fractional in the background).
N2: R = CAS(10,8) gamma from bare CASCI(10,8) (NOs within irreps), correlating orbitals n = 0, fixed;
E(T) = DMRG on H_{R+T}.  The full order is computed with the same gamma (target of the expansion).
    python t5_gmbe.py hchain out.json N basis u R1,R2,... maxorder
    python t5_gmbe.py n2 out.json rb order [full] [M]'''
import itertools
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import fci, lib, mcscf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hchain import chain, spaces, units  # noqa: E402
from mflow import Fragments, build3_lab, build3_sub  # noqa: E402
from obdf2 import Downfold, so_index  # noqa: E402
from obdf3 import ActiveSpace, sym_eigh  # noqa: E402
from t3_hchain import casci, fci_ref, mbe  # noqa: E402

warnings.simplefilter('ignore')
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))


def hchain_run(N, R, basis, u, maxorder, check=False):
    mol, hf = chain(N, R, basis)
    sp = spaces(mol, hf)
    next_ = sp['Cext'].shape[1]
    K = N // u
    C, frags, occ0, kinds = units(sp, u, 'split')
    df = Downfold(mol, C, 0, N, N)
    F = Fragments(df, frags, [u] * K)
    e_las, _ = F.kernel('bare', occ0, maxiter=200, tol=1e-10)
    n = F.nvec(F.occ)
    res = {'N': N, 'R': R, 'basis': basis, 'u': u, 'FCI': fci_ref(N, R, basis), 'LASCI': e_las,
           'n_units': [o.tolist() for o in F.occ]}
    if check:   # T = one unit covering everything vs build3_lab (identical blocks only when K = 1)
        e0a, hT = build3_sub(df, n, [numpy.concatenate(F.so)], numpy.sort(numpy.concatenate(F.so)))
        e0b, (hb,) = build3_lab(df, n, [numpy.sort(numpy.concatenate(F.so))])
        res['check'] = max(abs(e0a - e0b), max(abs(x - y).max() for x, y in zip(hT[1:], hb[1:])))
    E = {}
    for k in range(min(maxorder, K) + 1):
        for T in itertools.combinations(range(K), k):
            if k == K and next_ == 0:
                E[T] = casci(mol, hf, df.C, N, N)[0]          # all orbitals active: = FCI
                continue
            sp_T = numpy.concatenate([frags[j] for j in T]) if T else numpy.zeros(0, int)
            T_so = so_index(sp_T, df.nmo)                     # [alpha | beta] order for the solver
            e0, hT = build3_sub(df, n, F.so, T_so)
            if not T:
                E[T] = e0
            else:
                ne = u * len(T)
                E[T] = ActiveSpace(len(sp_T), (ne // 2, ne // 2)).solve(*hT)[0]
    res['E'] = {','.join(map(str, T)): v for T, v in E.items()}
    res['MBE'] = {str(k): v for k, v in mbe(E, K, min(maxorder, K)).items()}
    return res


def n2_run(out, rb, order, full, M):
    from dmrg_eff import solve, spinfree
    from n2setup import fci_ref as n2_fci
    from t2_mbe import setup
    ctx = setup(rb)
    mol, hf, C, ids = ctx['mol'], ctx['hf'], ctx['C'], ctx['ids']
    R, groups = ctx['R'], ctx['groups']
    flat = R + sum(groups, [])
    others = [p for p in range(2, C.shape[1]) if p not in flat]
    Cs = C[:, [0, 1] + flat + others].copy()
    osym = numpy.asarray(ids[[0, 1] + flat + others])
    cas = mcscf.CASCI(hf, 8, 10)
    cas.fcisolver = fci.direct_spin0_symm.FCI(mol)
    cas.fcisolver.wfnsym, cas.fcisolver.conv_tol, cas.fcisolver.max_cycle = 0, 1e-12, 500
    cas.kernel(Cs)
    assert numpy.all(cas.fcisolver.converged)
    occR, U = sym_eigh(cas.fcisolver.make_rdm1(cas.ci, 8, 10), osym[2:10])
    Cs[:, 2:10] = Cs[:, 2:10].dot(U)
    df = Downfold(mol, Cs, 2, 20, 10)
    df.frozen_idx = numpy.array([0, 1])
    n = df.occupations(numpy.concatenate([occR, numpy.zeros(12)]))
    pos, p = [list(range(2, 10))], 10
    for g in groups:
        pos.append(list(range(p, p + len(g))))
        p += len(g)
    unit_so = [so_index(x, df.nmo) for x in pos]
    data = json.load(open(out)) if os.path.exists(out) else {}
    data.update({'R_bohr': rb, 'FCI': n2_fci(rb), 'gamma': 'CASCI(10,8), S n=0',
                 'n_R': occR.tolist()})
    ng = len(groups)
    jobs = [('R', ())] + [('%d' % g, (g,)) for g in range(ng)]
    if order >= 2:
        jobs += [('%d,%d' % gh, gh) for gh in itertools.combinations(range(ng), 2)]
    if full:
        jobs.append(('full', tuple(range(ng))))
    for key, gs in jobs:
        if key in data:
            continue
        t0 = time.time()
        sp_T = numpy.array(pos[0] + sum((pos[1 + g] for g in gs), []))
        e0, (c, h, v) = build3_sub(df, n, unit_so, so_index(sp_T, df.nmo))
        c0, h1e, g2e, err = spinfree(c, h, v, len(sp_T))
        assert err < 1e-8, err
        e = solve(h1e, g2e, c0, len(sp_T), 10, osym[sp_T], M=M, tag='g%s_%.3f' % (key.replace(',', '-'), rb),
                  lowmem=True)[0]
        data[key] = {'eOBDF3': float(e), 'ncas': int(len(sp_T)), 't': time.time() - t0}
        print('%-6s ncas %2d  eOBDF3(global gamma) %.8f  (%+.2f mEh vs FCI)  %.0fs'
              % (key, len(sp_T), e, (e - data['FCI']) * 1e3, time.time() - t0), flush=True)
        json.dump(data, open(out, 'w'), indent=1)
    eR = data['R']['eOBDF3']
    inc = {g: data['%d' % g]['eOBDF3'] - eR for g in range(ng)}
    E1 = eR + sum(inc.values())
    line = 'gMBE  R %+.2f  MBE(1) %+.2f' % ((eR - data['FCI']) * 1e3, (E1 - data['FCI']) * 1e3)
    if order >= 2:
        E2 = E1 + sum(data['%d,%d' % gh]['eOBDF3'] - eR - inc[gh[0]] - inc[gh[1]]
                      for gh in itertools.combinations(range(ng), 2))
        line += ' MBE(2) %+.2f' % ((E2 - data['FCI']) * 1e3)
    if 'full' in data:
        ef = data['full']['eOBDF3']
        line += '  full %+.2f  MBE-full: %+.3f' % ((ef - data['FCI']) * 1e3, (E1 - ef) * 1e3)
        if order >= 2:
            line += ' %+.3f' % ((E2 - ef) * 1e3)
    print(line + '  (mEh vs FCI)', flush=True)


if __name__ == '__main__':
    mode, out = sys.argv[1], sys.argv[2]
    if mode == 'n2':
        full = len(sys.argv) > 5 and sys.argv[5] == 'full'
        M = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
        n2_run(out, float(sys.argv[3]), int(sys.argv[4]), full, M)
        sys.exit()
    N, basis, u = int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
    Rs = [float(x) for x in sys.argv[6].split(',')]
    maxorder = int(sys.argv[7])
    res_all = json.load(open(out)) if os.path.exists(out) else []
    done = {x['R'] for x in res_all}
    first = not res_all
    for R in Rs:
        if R in done:
            continue
        t0 = time.time()
        res = hchain_run(N, R, basis, u, maxorder, check=first)
        first = False
        f = res['FCI']
        m = res['MBE']
        mstr = '/'.join('%.2f' % ((m[k] - f) * 1e3) for k in sorted(m))
        print('H%d/%s u=%d R=%.2f LASCI %.2f gMBE %s%s  %.0fs' % (
            N, basis, u, R, (res['LASCI'] - f) * 1e3, mstr,
            '  check %.1e' % res['check'] if 'check' in res else '', time.time() - t0), flush=True)
        res_all.append(res)
        json.dump(res_all, open(out, 'w'), indent=1)
