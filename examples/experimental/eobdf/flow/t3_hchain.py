'''H chains: does orbital localisation help multi-active-space eOBDF3?
Direction 1: product of unit fragments (LASCI-type product + eOBDF3 dressing), schemes canon/split/site.
Direction 2: incremental eOBDF3 over units (E(T) = eOBDF3 with the units T active, the other units'
occupied orbitals core and virtual orbitals virtual; MBE by inclusion-exclusion), schemes canon/split.
    python t3_hchain.py out.json N basis u R1,R2,... [maxorder]'''
import itertools
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import ao2mo, fci, lib, mcscf, symm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hchain import chain, spaces, units  # noqa: E402
from mflow import Fragments, build3_lab  # noqa: E402
from obdf2 import Downfold  # noqa: E402

warnings.simplefilter('ignore')
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
S_REG = 1.
SC_MAXITER = int(os.environ.get('SC_MAXITER', 8))


def fci_ref(N, R, basis):
    '''Lowest even-S A1g root (direct_spin0_symm, 2 roots, root 0 converged); degenerate spin states
    may mix at large R
    without changing the energy.'''
    mol, hf = chain(N, R, basis, symmetry=True)
    C = hf.mo_coeff
    orbsym = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C)
    s = fci.direct_spin0_symm.FCI(mol)
    s.nroots, s.conv_tol, s.max_cycle, s.wfnsym = 2, 1e-11, 1000, 0
    h1 = C.T.dot(hf.get_hcore()).dot(C)
    e, c = s.kernel(h1, ao2mo.full(mol, C), mol.nao, mol.nelectron, ecore=mol.energy_nuc(), orbsym=orbsym)
    if numpy.atleast_1d(s.converged)[0]:
        return float(e[0])
    # stretched chains: Davidson stalls among near-degenerate roots -> DMRG (M = 2000)
    from dmrg_eff import solve
    g2 = ao2mo.restore(1, ao2mo.full(mol, C), mol.nao)
    ed = solve(h1, g2, mol.energy_nuc(), mol.nao, mol.nelectron, numpy.zeros(mol.nao, int), M=2000,
               tag='fci%d_%.2f' % (N, R), lowmem=True)[0]
    print('  FCI via DMRG (Davidson unconverged; Davidson %.8f, DMRG %.8f)' % (e[0], ed), flush=True)
    return float(ed)


def casci(mol, hf, C, ncas, nel):
    cas = mcscf.CASCI(hf, ncas, nel)
    cas.fcisolver = fci.direct_spin0.FCISolver(mol)
    cas.fcisolver.conv_tol, cas.fcisolver.nroots, cas.fcisolver.max_cycle = 1e-12, 1, 500
    cas.kernel(C)
    assert numpy.all(cas.fcisolver.converged), 'bare CASCI not converged'
    dm = cas.fcisolver.make_rdm1(cas.ci, ncas, nel)
    w, u = numpy.linalg.eigh(dm)
    return cas.e_tot, w[::-1], u[:, ::-1]


def e_subset(mol, hf, C, frags, kinds, T, next_):
    K = len(frags)
    act = [p for k in T for p in frags[k]]
    core = [p for k in range(K) if k not in T for p, t in zip(frags[k], kinds[k]) if t == 'o']
    vir = [p for k in range(K) if k not in T for p, t in zip(frags[k], kinds[k]) if t == 'v']
    N = sum(len(f) for f in frags)
    Cs = C[:, core + act + vir + list(range(N, N + next_))].copy()
    nc, na = len(core), len(act)
    if na == 0:
        df = Downfold(mol, Cs, nc, 0, 0)
        return build3_lab(df, df.occupations(numpy.zeros(0)), [], s=S_REG)[0]
    e_bare, w, u = casci(mol, hf, Cs, na, na)
    if next_ == 0 and nc == 0 and na == N:
        return e_bare                    # all orbitals active: eOBDF = CASCI = FCI
    Cs[:, nc:nc + na] = Cs[:, nc:nc + na].dot(u)
    df = Downfold(mol, Cs, nc, na, na)
    return Fragments(df, [range(nc, nc + na)], [na]).solve('eobdf', [w], s=S_REG)[0]


def mbe(E, K, kmax):
    eps, out = {}, {}
    for k in range(kmax + 1):
        for T in itertools.combinations(range(K), k):
            eps[T] = E[T] - sum(eps[X] for j in range(k) for X in itertools.combinations(T, j))
        out[k] = sum(eps[X] for X in eps)
    return out


def run(N, R, basis, u, maxorder):
    mol, hf = chain(N, R, basis)
    sp = spaces(mol, hf)
    next_ = sp['Cext'].shape[1]
    K = N // u
    res = {'N': N, 'R': R, 'basis': basis, 'u': u, 'FCI': fci_ref(N, R, basis), 'RHF': hf.e_tot}
    C, frags, occ0, kinds = units(sp, u, 'canon')
    res['CASCI'], w, U = casci(mol, hf, C, N, N)
    if next_ and N <= 6:
        Cu = C.copy()
        Cu[:, :N] = C[:, :N].dot(U)
        res['eOBDF3_union'] = Fragments(Downfold(mol, Cu, 0, N, N), [range(N)], [N]).solve(
            'eobdf', [w], s=S_REG)[0]
    elif not next_:
        res['eOBDF3_union'] = res['CASCI']
    res['n_union'] = w.tolist()
    for scheme in ('canon', 'split', 'site'):
        C, frags, occ0, kinds = units(sp, u, scheme)
        df = Downfold(mol, C, 0, N, N)
        F = Fragments(df, frags, [u] * K)
        d = {}
        d['LASCI'], _ = F.kernel('bare', occ0, maxiter=200, tol=1e-10)
        d['n'] = [o.tolist() for o in F.occ]
        d['frag_1shot'] = F.solve('eobdf', F.occ, s=S_REG)[0]
        d['frag_SC'], h = F.kernel('eobdf', F.occ, s=S_REG, tol=1e-6, maxiter=SC_MAXITER)
        d['sc_iters'] = len(h)
        res['d1_' + scheme] = d
        if scheme == 'site':
            continue
        C, frags, occ0, kinds = units(sp, u, scheme)
        E = {}
        for k in range(min(maxorder, K) + 1):
            for T in itertools.combinations(range(K), k):
                if k == K and 'eOBDF3_union' in res:      # same active span for every scheme
                    E[T] = res['eOBDF3_union']
                else:
                    E[T] = e_subset(mol, hf, C, frags, kinds, T, next_)
        res['d2_' + scheme] = {'E': {','.join(map(str, T)): v for T, v in E.items()},
                               'MBE': {str(k): v for k, v in mbe(E, K, min(maxorder, K)).items()}}
    return res


if __name__ == '__main__':
    out_path, N, basis, u = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    Rs = [float(x) for x in sys.argv[5].split(',')]
    maxorder = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    out = json.load(open(out_path)) if os.path.exists(out_path) else []
    done = {x['R'] for x in out}
    for R in Rs:
        if R in done:
            continue
        t0 = time.time()
        res = run(N, R, basis, u, maxorder)
        f = res['FCI']
        line = 'H%d/%s u=%d R=%.2f CASCI %.2f union %.2f |' % (
            N, basis, u, R, (res['CASCI'] - f) * 1e3, (res.get('eOBDF3_union', numpy.nan) - f) * 1e3)
        for sc in ('canon', 'split', 'site'):
            d = res['d1_' + sc]
            line += ' %s LAS %.2f frag %.2f/%.2f' % (sc, (d['LASCI'] - f) * 1e3, (d['frag_1shot'] - f) * 1e3,
                                                     (d['frag_SC'] - f) * 1e3)
        line += ' |'
        for sc in ('canon', 'split'):
            m = res['d2_' + sc]['MBE']
            line += ' %s MBE %s' % (sc, '/'.join('%.2f' % ((m[k] - f) * 1e3) for k in sorted(m)))
        print(line + '  %.0fs' % (time.time() - t0), flush=True)
        out.append(res)
        json.dump(out, open(out_path, 'w'), indent=1)
