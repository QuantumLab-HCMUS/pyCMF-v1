'''eDF3 with lambda2-recovered (generalised-normal-order) truncation of the
three-body intermediates.  RHF orbitals + CASCI natural orbitals, singles on.
    python run_lam.py SYSTEM R1,R2,... out.json [niter]'''
import json
import sys
import time
import warnings

import numpy
from pyscf import lib

import run3
from lam2 import cumulant2, rdm2_so
from obdf2 import Downfold
from obdf3 import ActiveSpace, bare3
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)


def solve(asp, c, h, v, w3=None):
    e, vec, _ = asp.solve(c, h, v, w3)
    G, g1 = rdm2_so(asp, vec)
    if w3 is None:      # consistency of the 2-RDM with the energy
        e_chk = c + numpy.einsum('pq,pq', h, g1) + .25 * numpy.einsum('pqrs,pqrs', v, G)
        assert abs(e_chk - e) < 1e-8, (e_chk, e)
    return e, cumulant2(G, g1)


def run(name, r, cache, niter, s=.5):
    sd = run3.SYS[name]
    mol, hf, mc, res = run3.setup(name, r, cache)
    ref = res['ref']
    C, n0, osa = run3.orbitals(hf, mc, 'rhf', sd)
    asp = ActiveSpace(sd['ncas'], (sd['nel'] // 2,) * 2, osa, 0)
    df = Downfold(mol, C, sd['ncore'], sd['ncas'], sd['nel'])
    if sd.get('nfrozen'):
        core_e = [numpy.dot(C[:, k], hf.get_fock().dot(C[:, k])) for k in range(sd['ncore'])]
        df.frozen_idx = numpy.argsort(core_e)[:sd['nfrozen']]
    kw = dict(singles1=True, singles2=True)
    t0 = time.time()
    e, lam = solve(asp, *build3(df, n0, s, **kw)[:3])
    res['eDF3'] = e
    for it in range(niter):
        res['L2-int'] = solve(asp, *build3(df, n0, s, lam=lam, **kw)[:3])[0]
        e, lam_new = solve(asp, *build3(df, n0, s, lam=lam, gno_final=True, **kw)[:3])
        res['L2-gno'] = e
        dl = abs(lam_new - lam).max()
        lam = lam_new
        keys = ('eDF3', 'L2-int', 'L2-gno', 'NEVPT2')
        print('R=%.4f it %d ' % (r, it) + ' '.join('%s %7.2f' % (k, (res[k] - ref) * 1e3) for k in keys)
              + ' |dlam| %.1e %.0fs' % (dl, time.time() - t0), flush=True)
    c, h, v, w3 = build3(df, n0, s, lam=lam, keep3=True, **kw)
    dc, dh, dv = bare3(w3, df.occupations(n0)[df.act])
    res['L2-keep3'] = asp.solve(c, h, v, w3)[0]
    e_d, vec, _ = asp.solve(c - dc, h - dh, v - dv, None)
    # first-order (expectation) part of the active three-body term
    e1 = vec.dot(asp.operator(dc, dh, dv, w3)).dot(vec)
    res['L2-drop3'], res['L2-drop3+<W3>'] = e_d, e_d + e1
    print('R=%.4f L2-drop3 %7.2f  +<W3> %7.2f  L2-keep3 %7.2f' % (
        r, (e_d - ref) * 1e3, (e_d + e1 - ref) * 1e3, (res['L2-keep3'] - ref) * 1e3), flush=True)
    return res


if __name__ == '__main__':
    name = sys.argv[1]
    rs = [float(x) for x in sys.argv[2].split(',')]
    niter = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    cache, out = {}, []
    for r in rs:
        out.append(run(name, r, cache, niter))
        json.dump(out, open(sys.argv[3], 'w'), indent=1)
