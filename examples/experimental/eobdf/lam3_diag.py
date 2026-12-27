'''Three-body cumulant diagnostic for eOBDF excited states (development systems of es_dev.py).
For each target state: ||lambda3|| and ||lambda2|| (Frobenius, spin orbitals, active space) of its CASCI
state on the orbitals of an es_dev run, next to the <W3>_0 shift (SS-eOBDF3+<W3>0 - SS-eOBDF3) and the
SS-eOBDF3 error vs FCI from that run's json.  Question: does ||lambda3|| predict where the gamma-only eOBDF3
needs <W3>_0?
    python lam3_diag.py TAG [TAG ...]        (TAG = es_dev/<TAG>.json and .npy, e.g. NH_rhf)'''
import json
import os
import sys

import numpy

import es_bench as B
import es_dev
from w3delta import cumulants

D = os.path.join(es_dev.D, 'es_dev')


def norms(ci, n, ne):
    g1, G2, G3 = B.so_rdm123(ci, n, ne)
    lam2, lam3 = cumulants(g1, G2, G3)
    return float(numpy.linalg.norm(lam2)), (float(numpy.linalg.norm(lam3)) if lam3 is not None else 0.)


for tag in sys.argv[1:]:
    res = json.load(open(os.path.join(D, tag + '.json')))
    spec = res['system']
    name, _, g = spec.partition('@')[0].partition(':')
    g = tuple(float(x) for x in g.split(',')) if g else None
    ctx = B.setup(name, g, os.path.join(D, tag + '.npy'))
    cas = B.casci(ctx)
    T = res['terms']
    print('== %s' % tag)
    print('  %-8s %8s %8s %10s %10s' % ('state', '|lam2|', '|lam3|', 'W3 shift', 'eOBDF3 err'))
    for t, (S, cl) in ctx['m']['terms'].items():
        ne = B.nelec(ctx['nel'], S)
        nn = numpy.mean([norms(cas[(ir, S)][k]['ci'], ctx['ncas'], ne) for ir, k in cl], axis=0)
        sh = (T['SS-eOBDF3+<W3>0'][t] - T['SS-eOBDF3'][t]) * 1e3
        err = (T['SS-eOBDF3'][t] - T['FCI'][t]) * 1e3
        print('  %-8s %8.4f %8.4f %+10.2f %+10.2f' % (t, nn[0], nn[1], sh, err), flush=True)
