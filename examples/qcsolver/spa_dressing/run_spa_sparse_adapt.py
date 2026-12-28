"""SPA-OO as the starting state of the sparse-wavefunction ADAPT-VQE (pycmf.qcsolver.sparse_adapt).

    python run_spa_sparse_adapt.py SYSTEM R NCAS [MAX_OPS]        (needs numba)

SYSTEM  H4, H6 (linear chains, R = H-H distance) or N2 (R = bond length); cc-pVDZ, H_OBDF on the
        OBMP2 natural orbitals, NCAS active orbitals (H4: 4, H6: 6, N2: 6 active electrons).

References (the solver always starts from the closed-shell determinant of the orbital basis it is given):
  HF        H_OBDF in the OBMP2 natural orbitals, no operator pre-loaded (the standard ADAPT start)
  HF/SPAorb H_OBDF rotated to the SPA-OO orbitals, no operator pre-loaded (orbital effect alone)
  SPA-OO    rotated H_OBDF and the K pair generators  P+_a P_i - h.c.  pre-loaded with angles theta_k / 2:
            the state before the first ADAPT step is exactly the SPA-OO state (K CNOT in the pair
            encoding); ADAPT re-optimises these K angles together with its own.

Solvers (pool: singlet GSD of pycmf.qcsolver.adapt, plus the K pair generators for SPA-OO):
  full      SparseADAPT, trunc 1e-8, every pool gradient measured at every step
  screen    the same with the T2 operator screen (top 30 % of the pool by |<t|[H,A]|t>|, t = exp(T2)|HF>)
  space     SpaceADAPT: state confined to a determinant space V grown by the T2 and projection rules
            (eta = 1e-3), with the same operator screen; for SPA-OO the determinants of the SPA state
            are added to V
T2: first-order amplitudes of the active Hamiltonian in the orbital basis of the run (active_mp2_t2), so
that the three references are treated alike.

Output per run: starting error, number of ADAPT operators and of pool-gradient evaluations needed for
1.6 mHa and 0.1 mHa (errors against FCI of H_OBDF), final error, determinants in the state, |V|, time.
Results are written to spa_sparse_adapt_<SYSTEM>_<R>_<NCAS>.json in the current directory.
"""

import json
import sys
import time

import numpy as np
from openfermion import FermionOperator
from pyscf import fci, gto, scf

import pycmf
from pycmf.qcsolver import adapt as sv
from pycmf.qcsolver import spa
from pycmf.qcsolver.mapping import obdf_integrals
from pycmf.qcsolver.sparse_adapt.adapt import SpaceADAPT, SparseADAPT, active_mp2_t2

name, R, ncas = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
max_ops = int(sys.argv[4]) if len(sys.argv) > 4 else 120
GTOL, TRUNC, ETA, FRAC = 1e-4, 1e-8, 1e-3, 0.3

if name in ('H4', 'H6'):
    nat = int(name[1:])
    atoms, nelecas = [('H', (0, 0, R * i)) for i in range(nat)], nat
elif name == 'N2':
    atoms, nelecas = [('N', (0, 0, 0)), ('N', (0, 0, R))], 6
else:
    raise SystemExit('SYSTEM must be H4, H6 or N2')
key = '%s_%.2f_%d' % (name, R, ncas)

t0 = time.time()
mol = gto.M(atom=atoms, basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-11)
mp = pycmf.OBMP2(mf, verbose=0)
mp.max_cycle = 300
mp.kernel()
obdf = spa.obdf_active_space(mp, ncas=ncas, nelecas=nelecas)
h1, h2, ec, nelec = obdf_integrals(obdf)
K = nelec[0]
solver = fci.direct_spin1.FCI()
solver.conv_tol = 1e-11
e_fci, civ = solver.kernel(h1, h2, ncas, nelec)
e_fci += ec
e_hf = SparseADAPT(h1, h2, ec, ncas, nelec, [FermionOperator('0^ 0')]).energy(np.zeros(0))

m = spa.SPAOO.from_obdf(obdf)
m.verbose = 0
e_spa = m.kernel()
assert all(i < K <= a for i, a in m.pairs), 'pairs must be (occupied, virtual) of the rotated basis'
# A pair that sits mostly on |aa> has its two orbital labels the wrong way round: the closed-shell
# determinant of the SPA-OO basis would then be a doubly excited one.  Exchange the labels
# (theta -> pi - theta).
hs1, hs2, theta_spa = np.array(m.h1), np.array(m.h2), np.array(m.theta, float)
perm = np.arange(ncas)
for kk, (i, a) in enumerate(m.pairs):
    if np.sin(theta_spa[kk] / 2) ** 2 > 0.5:
        perm[[i, a]] = perm[[a, i]]
        theta_spa[kk] = np.pi - theta_spa[kk]
        print('  pair (%d, %d): orbital labels exchanged' % (i, a), flush=True)
hs1, hs2 = hs1[np.ix_(perm, perm)], hs2[np.ix_(perm, perm, perm, perm)]
print(
    '%s R=%.2f cc-pVDZ OBDF(%de,%do): dim %d  E_FCI %.8f  HF err %.3f mHa  SPA-OO err %.3f mHa'
    '  pairs %s  [%.0fs]'
    % (
        (name, R, nelecas, ncas, civ.size, e_fci, 1e3 * (e_hf - e_fci), 1e3 * (e_spa - e_fci))
        + (m.pairs, time.time() - t0)
    ),
    flush=True,
)


def pair_generator(i, a):
    """G = P+_a P_i - h.c. with P+_p = a+_{p alpha} a+_{p beta}.

    exp(theta/2 * G)|ii> = cos(theta/2)|ii> + sin(theta/2)|aa>.
    """
    up = FermionOperator(((2 * a, 1), (2 * a + 1, 1), (2 * i + 1, 0), (2 * i, 0)))
    dn = FermionOperator(((2 * i, 1), (2 * i + 1, 1), (2 * a + 1, 0), (2 * a, 0)))
    return up - dn


gsd = sv.singlet_gsd_pool(ncas)
pair_ops = [pair_generator(i, a) for i, a in m.pairs]
REFS = {
    'HF': (h1, h2, ec, gsd, [], np.zeros(0)),
    'HF/SPAorb': (hs1, hs2, m.e_core, gsd, [], np.zeros(0)),
    'SPA-OO': (
        hs1,
        hs2,
        m.e_core,
        gsd + pair_ops,
        list(range(len(gsd), len(gsd) + K)),
        0.5 * theta_spa,
    ),
}


def first_below(trace, thr):
    """(ADAPT operators added, pool gradients evaluated) at the first point with error < thr, else None."""
    for row in trace:
        if row[1] - e_fci < thr:
            return int(row[0]), int(row[4])
    return None


out = []
print(
    '  reference  solver    start/mHa | ops, grads to 1.6 mHa | ops, grads to 0.1 mHa |'
    ' final/mHa  ops   grads  ndet    |V|    t/s'
)
for ref, (g1, g2, gc, pool, ops0, th0) in REFS.items():
    t2 = sv.t2_operator(active_mp2_t2(g1, g2, K), K)
    for mode in ('full', 'screen', 'space'):
        t1 = time.time()
        if mode == 'space':
            a = SpaceADAPT(g1, g2, gc, ncas, nelec, pool)
            a.set_space('t2', ('t2', 'proj'), t2_fop=t2, eta=ETA)
            if ops0:  # the determinants of the SPA state must be allowed
                b = SparseADAPT(g1, g2, gc, ncas, nelec, pool, trunc=0.0)
                a.V = np.unique(np.concatenate([a.V, b.state(th0, ops0)[0]]))
        else:
            a = SparseADAPT(g1, g2, gc, ncas, nelec, pool, trunc=TRUNC)
        if mode != 'full':
            a.set_t2_screen(t2, frac=FRAC)
        a.ops, a.theta = list(ops0), np.array(th0, float)
        e = a.kernel(max_ops=max_ops, gtol=GTOL, verbose=False)
        tr = a.trace
        if ops0:
            assert abs(tr[0][1] - e_spa) < 1e-8, 'pre-loaded state is not the SPA-OO state'
        r = dict(
            ref=ref,
            solver=mode,
            start_mHa=1e3 * (tr[0][1] - e_fci),
            to_1p6=first_below(tr, 1.6e-3),
            to_0p1=first_below(tr, 1e-4),
            final_mHa=1e3 * (e - e_fci),
            n_ops=len(a.ops) - len(ops0),
            n_preloaded=len(ops0),
            n_grad=int(a.stats['n_grad']),
            ndet=int(len(a.k)),
            nV=int(len(a.V)) if mode == 'space' else None,
            time_s=time.time() - t1,
            errs_mHa=[1e3 * (row[1] - e_fci) for row in tr],
            grads=[int(row[4]) for row in tr],
        )
        out.append(r)
        f = lambda x: '%4d, %6d' % x if x else '   -       -'
        print(
            '  %-10s %-8s %9.3f | %s          | %s          | %8.4f %4d %7d %5d %6s %6.0f'
            % (
                (ref, mode, r['start_mHa'], f(r['to_1p6']), f(r['to_0p1']), r['final_mHa'])
                + (r['n_ops'], r['n_grad'], r['ndet'], r['nV'], r['time_s'])
            ),
            flush=True,
        )
json.dump(
    dict(
        key=key,
        dim=int(civ.size),
        e_fci=e_fci,
        hf_mHa=1e3 * (e_hf - e_fci),
        spa_oo_mHa=1e3 * (e_spa - e_fci),
        pairs=[list(map(int, p)) for p in m.pairs],
        pool=len(gsd),
        gtol=GTOL,
        trunc=TRUNC,
        eta=ETA,
        frac=FRAC,
        runs=out,
    ),
    open('spa_sparse_adapt_%s.json' % key, 'w'),
    indent=1,
)
print('done %s in %.0f s' % (key, time.time() - t0))
