'''PES of linear equally spaced H6 (model), STO-3G or cc-pVDZ, for the figure: FCI, RHF, CASCI(6,6),
eOBDF3 CAS(6,6) (union), incremental eOBDF3 over H2 units (MBE orders 0-2; schemes in D2),
fragment product (one shot; schemes in D1).  Uses the t3_hchain machinery.
    python t4_pes.py out.json basis R1,R2,... D2schemes D1schemes      (e.g. split,canon split,site)'''
import itertools
import json
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hchain import chain, spaces, units  # noqa: E402
from mflow import Fragments  # noqa: E402
from obdf2 import Downfold  # noqa: E402
from t3_hchain import S_REG, casci, e_subset, fci_ref, mbe  # noqa: E402

warnings.simplefilter('ignore')
N, U = 6, 2


def run(R, basis, d2, d1):
    mol, hf = chain(N, R, basis)
    sp = spaces(mol, hf)
    next_ = sp['Cext'].shape[1]
    K = N // U
    res = {'R': R, 'basis': basis, 'FCI': fci_ref(N, R, basis), 'RHF': hf.e_tot}
    C, frags, occ0, kinds = units(sp, U, 'canon')
    res['CASCI'], w, Uno = casci(mol, hf, C, N, N)
    if next_:
        Cu = C.copy()
        Cu[:, :N] = C[:, :N].dot(Uno)
        res['eOBDF3_union'] = Fragments(Downfold(mol, Cu, 0, N, N), [range(N)], [N]).solve(
            'eobdf', [w], s=S_REG)[0]
    else:
        res['eOBDF3_union'] = res['CASCI']
    for scheme in d1:
        C, frags, occ0, kinds = units(sp, U, scheme)
        F = Fragments(Downfold(mol, C, 0, N, N), frags, [U] * K)
        d = {}
        d['LASCI'], _ = F.kernel('bare', occ0, maxiter=200, tol=1e-10)
        d['frag_1shot'] = F.solve('eobdf', F.occ, s=S_REG)[0]
        res['d1_' + scheme] = d
    for scheme in d2:
        C, frags, occ0, kinds = units(sp, U, scheme)
        E = {}
        for k in range(K + 1):
            for T in itertools.combinations(range(K), k):
                E[T] = res['eOBDF3_union'] if k == K else e_subset(mol, hf, C, frags, kinds, T, next_)
        res['d2_' + scheme] = {'E': {','.join(map(str, T)): v for T, v in E.items()},
                               'MBE': {str(k): v for k, v in mbe(E, K, K).items()}}
    return res


if __name__ == '__main__':
    out_path, basis = sys.argv[1], sys.argv[2]
    Rs = [float(x) for x in sys.argv[3].split(',')]
    d2 = [x for x in sys.argv[4].split(',') if x]
    d1 = [x for x in sys.argv[5].split(',') if x]
    out = json.load(open(out_path)) if os.path.exists(out_path) else []
    done = {x['R'] for x in out}
    for R in Rs:
        if R in done:
            continue
        t0 = time.time()
        res = run(R, basis, d2, d1)
        f = res['FCI']
        line = 'H6/%s R=%.2f CASCI %.2f union %.2f' % (basis, R, (res['CASCI'] - f) * 1e3,
                                                     (res['eOBDF3_union'] - f) * 1e3)
        for sc in d2:
            m = res['d2_' + sc]['MBE']
            line += ' | %s MBE %s' % (sc, '/'.join('%.2f' % ((m[k] - f) * 1e3) for k in sorted(m)))
        for sc in d1:
            line += ' | %s frag %.2f' % (sc, (res['d1_' + sc]['frag_1shot'] - f) * 1e3)
        print(line + '  %.0fs' % (time.time() - t0), flush=True)
        out.append(res)
        out.sort(key=lambda x: x['R'])
        json.dump(out, open(out_path, 'w'), indent=1)
