'''Checks and reruns after the reverse-pair fix in mflow.amplitudes_lab (DEDUP).
    python t6_dedup.py check                      exact checks (H6/STO-3G, R = 1.5)
    python t6_dedup.py d1 in.json out.json        fragment product (one shot, SC) on the R of a t3 json
check 1: integer n, units = {occupied split orbitals}, {virtual split orbitals}, T empty: the global
         e0 must equal the per-space MBE(0) (no active space) exactly; the old code (no dedup) not.
check 2: one fragment = whole space: build3_lab vs oodf.build3 (no reverse pairs, unchanged).'''
import json
import os
import sys
import time
import warnings

import numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mflow  # noqa: E402
from hchain import chain, spaces, units  # noqa: E402
from mflow import Fragments, build3_sub  # noqa: E402
from obdf2 import Downfold, so_index  # noqa: E402
from obdf3 import ActiveSpace  # noqa: E402
from oodf import build3  # noqa: E402
from t3_hchain import S_REG, casci, e_subset  # noqa: E402

warnings.simplefilter('ignore')


def check(N=6, R=1.5, basis='sto-3g'):
    mol, hf = chain(N, R, basis)
    sp = spaces(mol, hf)
    next_ = sp['Cext'].shape[1]
    C, frags, occ0, kinds = units(sp, 2, 'split')
    e_ref = e_subset(mol, hf, C, frags, kinds, (), next_)
    occ = [p for f, k in zip(frags, kinds) for p, t in zip(f, k) if t == 'o']
    vir = [p for f, k in zip(frags, kinds) for p, t in zip(f, k) if t == 'v']
    df = Downfold(mol, C, 0, N, N)
    nint = numpy.zeros(N)
    nint[occ] = 2.
    n = df.occupations(nint)
    uso = [so_index(occ, df.nmo), so_index(vir, df.nmo)]
    for dd in (True, False):
        mflow.DEDUP = dd
        e0 = build3_sub(df, n, uso, numpy.zeros(0, int), s=S_REG)[0]
        print('check1 dedup=%-5s  global e0 - per-space MBE(0) = %+.3e Eh' % (dd, e0 - e_ref), flush=True)
    mflow.DEDUP = True
    C, frags, occ0, kinds = units(sp, 2, 'canon')
    ecas, w, Uno = casci(mol, hf, C, N, N)
    Cu = C.copy()
    Cu[:, :N] = C[:, :N].dot(Uno)
    dfu = Downfold(mol, Cu, 0, N, N)
    e1 = Fragments(dfu, [range(N)], [N]).solve('eobdf', [w], s=S_REG)[0]
    c, h, v, _ = build3(dfu, numpy.asarray(w), S_REG, singles1=True, singles2=True)
    e2 = ActiveSpace(N, (N // 2, N // 2)).solve(c, h, v)[0]
    print('check2 one fragment: build3_lab - oodf.build3 = %+.3e Eh' % (e1 - e2), flush=True)


def d1(src, out_path, schemes=('canon', 'split', 'site')):
    old = json.load(open(src))
    out = json.load(open(out_path)) if os.path.exists(out_path) else []
    done = {x['R'] for x in out}
    for x in old:
        if x['R'] in done:
            continue
        t0 = time.time()
        N, R, basis, u = x['N'], x['R'], x['basis'], x['u']
        mol, hf = chain(N, R, basis)
        sp = spaces(mol, hf)
        K = N // u
        res = {'N': N, 'R': R, 'basis': basis, 'u': u, 'FCI': x['FCI'], 'CASCI': x['CASCI']}
        f = x['FCI']
        line = 'H%d/%s R=%.2f |' % (N, basis, R)
        for sc in schemes:
            C, frags, occ0, kinds = units(sp, u, sc)
            F = Fragments(Downfold(mol, C, 0, N, N), frags, [u] * K)
            d = {}
            d['LASCI'], _ = F.kernel('bare', occ0, maxiter=200, tol=1e-10)
            d['frag_1shot'] = F.solve('eobdf', F.occ, s=S_REG)[0]
            d['frag_SC'], h = F.kernel('eobdf', F.occ, s=S_REG, tol=1e-6, maxiter=15)
            d['sc_iters'] = len(h)
            res['d1_' + sc] = d
            o = x['d1_' + sc]
            line += ' %s LAS %.2f 1shot %.2f (old %.2f) SC %.2f (old %.2f) |' % (
                sc, (d['LASCI'] - f) * 1e3, (d['frag_1shot'] - f) * 1e3, (o['frag_1shot'] - f) * 1e3,
                (d['frag_SC'] - f) * 1e3, (o['frag_SC'] - f) * 1e3)
        print(line + ' %.0fs' % (time.time() - t0), flush=True)
        out.append(res)
        json.dump(out, open(out_path, 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
    else:
        d1(sys.argv[2], sys.argv[3])
