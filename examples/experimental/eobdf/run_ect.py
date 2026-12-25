'''Non-perturbative ensemble CT (eCT) on RHF/CASCI natural orbitals.
    python run_ect.py SYSTEM R1,R2,... out.json [s] [nouter]'''
import json
import sys
import time
import warnings

import numpy
from pyscf import lib

import run3
from ect import active, solve_amplitudes
from obdf2 import Downfold
from obdf3 import ActiveSpace, sym_eigh

warnings.simplefilter('ignore')
lib.num_threads(2)


def run(name, r, cache, s, nouter):
    sd = run3.SYS[name]
    mol, hf, mc, res = run3.setup(name, r, cache)
    ref = res['ref']
    C, nact, osa = run3.orbitals(hf, mc, 'rhf', sd)
    asp = ActiveSpace(sd['ncas'], (sd['nel'] // 2,) * 2, osa, 0)
    df = Downfold(mol, C, sd['ncore'], sd['ncas'], sd['nel'])
    if sd.get('nfrozen'):
        core_e = [numpy.dot(C[:, k], hf.get_fock().dot(C[:, k])) for k in range(sd['ncore'])]
        df.frozen_idx = numpy.argsort(core_e)[:sd['nfrozen']]
    t0 = time.time()
    A = None
    for outer in range(nouter):
        Hb, A, U, n = solve_amplitudes(df, nact, s=s, A0=A, log=lambda x: print(x, flush=True))
        e, _, dm1 = asp.solve(*active(Hb, df.act, n))
        res['eCT%d' % outer] = e
        print('R=%.4f s=%.1f outer %d eCT %8.2f  NEVPT2 %6.2f mEh  n %s  %.0fs' % (
            r, s, outer, (e - ref) * 1e3, (res['NEVPT2'] - ref) * 1e3,
            numpy.round(nact, 3), time.time() - t0), flush=True)
        occ, Uno = sym_eigh(dm1, osa)
        df._rotate_active(Uno)
        nso = df.nmo
        R = numpy.eye(2 * nso)
        for b in (0, nso):
            R[b + df.ncore:b + df.ncore + df.ncas, b + df.ncore:b + df.ncore + df.ncas] = Uno
        A = (0., R.T.dot(A[1]).dot(R), numpy.einsum('pqrs,pP,qQ,rR,sS->PQRS', A[2], R, R, R, R,
                                                        optimize=True))
        nact = occ
    res['n'] = nact.tolist()
    return res


if __name__ == '__main__':
    name = sys.argv[1]
    rs = [float(x) for x in sys.argv[2].split(',')]
    s = float(sys.argv[4]) if len(sys.argv) > 4 else .5
    nouter = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    cache, out = {}, []
    for r in rs:
        out.append(run(name, r, cache, s, nouter))
        json.dump(out, open(sys.argv[3], 'w'), indent=1)
