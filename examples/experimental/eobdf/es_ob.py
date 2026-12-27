'''OB orbitals for eOBDF excited states (development; the systems of es_dev.py only).
    python es_ob.py SYSTEM[:geom] TERM[,TERM...] [ORB0]      state-specific OB orbitals of each TERM
    (state-averaged: es_dev.py SYSTEM@saob, the average over the 'sa' list, else all terms)
Starting from the ORB0 orbitals of es_dev.py (default rhf), iterate:
  gamma = average over the chosen terms (equal weight per term, degenerate components averaged) of the
  spin-summed CASCI 1-RDMs (k-th spin-pure root of each irrep and spin, es_bench.casci)
  -> active natural orbitals -> second-order Fbar of oodf.build2 (doubles only, s = 1) in the quasi-free
  ensemble of gamma -> inter-space rotation zeroing Fbar (oodf.kappa), until max |Fbar_od| < 1e-5.
This is the OBMP2 condition with the ensemble gamma (oodf.py); it uses gamma only (no 2-RDM), unlike
SA-CASSCF.  Frozen orbitals are not rotated (all core is frozen here), so frozen-core FCI is unchanged.'''
import json
import os
import sys
import time

import numpy
import scipy.linalg
from pyscf import symm

import es_bench as B
import es_dev
from obdf2 import Downfold
from obdf3 import sym_eigh
from oodf import build2, kappa


def ob_orbitals(name, g, terms, orb0='rhf', s=1., maxiter=80, gtol=1e-5):
    m = B.SYSTEMS[name]
    ctx = B.setup(name, g)
    mol, ncore, ncas, nel, nfz = ctx['mol'], ctx['ncore'], ctx['ncas'], ctx['nel'], ctx['nfz']
    assert nfz == ncore, 'all core frozen'
    ctx['comps'] = [(t, ir, S, k) for t in terms for S, cl in [m['terms'][t]] for ir, k in cl]
    C = es_dev.orbitals(name, g, orb0)
    for it in range(maxiter):
        ctx['C'] = C
        cas = B.casci(ctx)
        dm, e = 0., 0.
        for t in terms:
            S, cl = m['terms'][t]
            dm = dm + numpy.mean([cas[(ir, S)][k]['dm'] for ir, k in cl], axis=0) / len(terms)
            e = e + numpy.mean([cas[(ir, S)][k]['e'] for ir, k in cl]) / len(terms)
        osym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
        occ, U = sym_eigh(dm, osym[ncore:ncore + ncas])
        C = C.copy()
        C[:, ncore:ncore + ncas] = C[:, ncore:ncore + ncas].dot(U)
        df = Downfold(mol, C, ncore, ncas, nel)
        df.frozen_idx = numpy.arange(nfz)
        K, grad = kappa(df, build2(df, occ, s)[1], osym)
        print('  OB[%s] it %2d  <E(CASCI)> %.8f  |Fbar_od| %.2e  n %s'
              % (','.join(terms), it, e, grad, numpy.round(occ, 4).tolist()), flush=True)
        if grad < gtol:
            return C, dict(terms=list(terms), iterations=it, grad=float(grad), E_casci_avg=float(e),
                           occ=occ.tolist())
        C = C.dot(scipy.linalg.expm(K))
    raise RuntimeError('OB orbitals not converged for %s (|Fbar_od| %.1e)' % (terms, grad))


if __name__ == '__main__':
    spec, terms = sys.argv[1], sys.argv[2].split(',')
    orb0 = sys.argv[3] if len(sys.argv) > 3 else 'rhf'
    name, _, g = spec.partition(':')
    g = tuple(float(x) for x in g.split(',')) if g else None
    assert name in es_dev.DEV, 'development systems only'
    for term in terms:
        t0 = time.time()
        tag = '%s_ob_%s_%s' % (spec.replace(':', '_').replace(',', '_'), orb0, term.replace(' ', ''))
        C, info = ob_orbitals(name, g, [term], orb0)
        orbfile = os.path.join(es_dev.D, 'es_dev', tag + '.npy')
        numpy.save(orbfile, C)
        res = dict(system=spec, ob=info)
        ctx = B.setup(name, g, orbfile)
        cas = B.stage_cas(ctx, res)
        B.stage_fci(ctx, res, cas)
        B.stage_eobdf(ctx, res, cas)
        B.summary(ctx, res)
        json.dump(res, open(os.path.join(es_dev.D, 'es_dev', tag + '.json'), 'w'), indent=1)
        print('%s done %.0f s' % (tag, time.time() - t0), flush=True)
