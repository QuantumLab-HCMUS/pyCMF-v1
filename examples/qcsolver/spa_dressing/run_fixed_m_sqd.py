"""SQD at fixed subspace size: sampling source x orbital basis, against a classical reference.

    python run_fixed_m_sqd.py SYSTEM R NCAS [adapt] [guide]  (SYSTEM: H4, H6, N2)

Hamiltonian: H_OBDF (cc-pVDZ, OBMP2 natural orbitals), the one used by run_spa_sparse_adapt.py.

Question.  SQD diagonalises H in the product space A x A of M spin strings.  At the same M, which
circuit state gives the best strings, in which orbital basis should they be measured and
diagonalised, and how far is the result from the best product space a classical search finds?

Orbital bases (the state is rotated into the basis before it is measured; H is rotated classically)
  HF    the OBMP2 natural orbitals of H_OBDF
  SPA   the SPA-OO orbitals (pycmf.qcsolver.spa.SPAOO)
Sources
  FCI          exact ground state ('oracle': strings ranked by their exact marginal weight)
  LUCJ(CCSD)   HF -> LUCJ with CCSD amplitudes of the active Hamiltonian (needs ffsim)
  HF+locJ/uCJ  HF reference, variationally optimised one-layer (local / all-pairs) Jastrow circuit
  SPA-OO       the SPA state in its optimised orbitals
  SPA+locJ/uCJ SPA reference, the same dressings, optimised in the SPA-OO basis
  with 'adapt' (needs numba): the ADAPT state after k = 2, 4, 8, 12, 16, 24 operators
  ADAPT/HF k   sparse ADAPT with the T2 operator screen from the HF determinant (HF basis)
  ADAPT/SPA k  the same from the SPA-OO state in the SPA-OO basis (k does not count the K pair operators)
Reference
  best         swap-optimised string set: starting from the oracle set and from the best set of M - 1
               strings plus one, single exchanges of strings are accepted while they lower the energy
               (a small-system stand-in for a product-space selected CI)

For every source and basis:
  fixed M      the M strings of largest marginal weight in the state (the many-shot limit of keeping
               the M most frequent strings), M = 1 .. number of strings with nonzero weight
  shots        standard noiseless SQD with N shots: all distinct strings of the sample (20 repetitions)
  with 'guide' (needs qiskit-addon-sqd): the same samples, measured in the HF basis (the basis of the
               OBMP2 reference), given to the original SQD (sqd_baseline) and to OBDF-guided SQD
               (pycmf.qcsolver.sqd: 'pt1' and 'pt1np', 50 samples per batch, 3 repetitions)
Errors are against FCI of H_OBDF.
"""

import json
import sys
import time
import zlib

import numpy as np
from pyscf import gto, scf
from pyscf.fci import addons

import dressing as dr
import fastsim as fs
import pycmf
from pycmf.qcsolver import lucj, spa
from pycmf.qcsolver.mapping import obdf_integrals
from run_sqd_study import optimise

name, R, ncas = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
SHOTS, NREP, WCUT = (100, 1000, 10000), 20, 1e-12
OPTS = set(sys.argv[4:])
ADAPT_KS = (2, 4, 8, 12, 16, 24) if 'adapt' in OPTS else ()
GUIDE_SPB, GUIDE_REP = 50, 3  # OBDF-guided SQD: samples per batch, repetitions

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
h1, h2 = np.asarray(h1).real, np.asarray(h2).real
n, K = ncas, nelec[0]
sp = fs.FSpace(n, K)

m = spa.SPAOO.from_obdf(obdf)
m.verbose = 0
e_spa = m.kernel() - m.e_core
U = np.asarray(m.u)
if not np.allclose(fs.rotate_integrals(h1, h2, U)[0], m.h1, atol=1e-8):
    U = U.T
assert np.allclose(fs.rotate_integrals(h1, h2, U)[1], m.h2, atol=1e-8), 'rotation convention'
# A pair that sits mostly on |aa> has its two orbital labels the wrong way round (the closed-shell
# determinant of the SPA-OO basis would be a doubly excited one): exchange them, theta -> pi - theta.
theta_spa, perm = np.array(m.theta, float), np.arange(n)
for kk, (i, a_) in enumerate(m.pairs):
    if np.sin(theta_spa[kk] / 2) ** 2 > 0.5:
        perm[[i, a_]] = perm[[a_, i]]
        theta_spa[kk] = np.pi - theta_spa[kk]
        print('  pair (%d, %d): orbital labels exchanged' % (i, a_), flush=True)
ms1, ms2 = np.asarray(m.h1)[np.ix_(perm, perm)], np.asarray(m.h2)[np.ix_(perm, perm, perm, perm)]
if not np.allclose(fs.rotate_integrals(h1, h2, U[:, perm])[0], ms1, atol=1e-8):
    U = U[perm]
else:
    U = U[:, perm]
h1s, h2s = fs.rotate_integrals(h1, h2, U)
assert np.allclose(h1s, ms1, atol=1e-8) and np.allclose(h2s, ms2, atol=1e-8), 'relabelled rotation'

INTS = {'HF': (h1, h2), 'SPA': (h1s, h2s)}
HOP = {b: fs.Hop(g1, g2, n, nelec) for b, (g1, g2) in INTS.items()}
DENSE = {}
if sp.d <= 1500:
    for b in INTS:
        Hd = np.column_stack([HOP[b] @ e for e in np.eye(sp.d)])
        assert np.abs(Hd - Hd.T).max() < 1e-9
        DENSE[b] = Hd


def energy(C, b):
    v = C.reshape(-1)
    return float(np.real(np.vdot(v, HOP[b] @ v)) / np.real(np.vdot(v, v)))


def _tr(C, u):
    C = np.asarray(C)
    if np.iscomplexobj(C):
        return addons.transform_ci(C.real.copy(), nelec, u) + 1j * addons.transform_ci(
            C.imag.copy(), nelec, u
        )
    return addons.transform_ci(C.copy(), nelec, u)


e_fci, c_fci = fs.fci_singlet(h1, h2, n, nelec)
UF = U if abs(energy(_tr(c_fci, U), 'SPA') - e_fci) < 1e-8 else U.T  # HF basis -> SPA basis
assert abs(energy(_tr(c_fci, UF), 'SPA') - e_fci) < 1e-8, 'CI transformation convention'


def to_spa(C):
    return _tr(C, UF)


def to_hf(C):
    return _tr(C, UF.T)


def e_sub(b, idx):
    """Lowest eigenvalue of H in A x A, A = the strings with indices idx (basis b)."""
    idx = np.sort(np.asarray(idx))
    if b in DENSE:
        det = (idx[:, None] * sp.ds + idx[None, :]).ravel()
        return float(np.linalg.eigvalsh(DENSE[b][np.ix_(det, det)])[0])
    return fs.solve_fixed(*INTS[b], n, nelec, sp.strs[idx])


C0 = sp.hf()
e_hf = energy(C0, 'HF')
print(
    '%s R=%.2f cc-pVDZ OBDF(%de,%do): dim %d  strings %d  E_FCI %.8f  HF err %.3f mHa  SPA-OO err %.3f mHa'
    '  pairs %s  [%.0fs]'
    % (
        (
            name,
            R,
            nelecas,
            n,
            sp.d,
            sp.ds,
            e_fci + ec,
            1e3 * (e_hf - e_fci),
            1e3 * (e_spa - e_fci),
        )
        + (m.pairs, time.time() - t0)
    ),
    flush=True,
)

# ---------------------------------------------------------------------------- sources (C in the HF basis)
src = {'FCI': c_fci}
info = {'FCI': dict(nparam=0)}

try:
    import ffsim

    t1, t2, _, conv = lucj.active_ccsd(h1, h2, nelec)
    vec = ffsim.apply_unitary(
        ffsim.hartree_fock_state(n, nelec),
        lucj.lucj_operator(t1, t2, n),
        norb=n,
        nelec=nelec,
    )
    src['LUCJ(CCSD)'] = np.asarray(vec).reshape(sp.ds, sp.ds)
    info['LUCJ(CCSD)'] = dict(nparam=0, ccsd_converged=bool(conv))
except Exception as exc:  # report, do not hide
    print('  LUCJ(CCSD) skipped: %s: %s' % (type(exc).__name__, exc), flush=True)

rot, rotc = fs.block_rot(sp), fs.block_rotc(sp)
JB = {'locJ': fs.block_j_local(sp), 'uCJ': fs.block_j_full(sp)}
px = fs.block_px(sp, [tuple(map(int, p)) for p in m.pairs])

a = dr.Ansatz('SPA', [('px', px)])
e0, x0 = optimise(a, C0, HOP['SPA'], n_starts=8, seed=1)
assert abs(e0 - e_spa) < 1e-7, 'SPA state of the prototype differs from pycmf SPA-OO: %.3e' % (e0 - e_spa)
src['SPA-OO'] = to_hf(dr.prepare(a.gens, x0, C0))
info['SPA-OO'] = dict(nparam=a.nparam)


def embed_local(sol):
    """A locJ solution as a starting point of the all-pairs Jastrow (other Jastrow angles zero)."""
    w = dict(sol)
    labels = [g.label for g in JB['uCJ']]
    jf = np.zeros(len(labels))
    for g, val in zip(JB['locJ'], w.pop('j')):
        jf[labels.index(g.label)] = val
    w['j'] = jf
    return w


REFS = {
    'HF': ([], 'HF', None, lambda C: C),
    'SPA': ([('px', px)], 'SPA', {'px': x0}, to_hf),
}
sols = {}
for jn, jb in JB.items():
    for ref, (head, b, warm, conv_) in REFS.items():
        a = dr.Ansatz(
            ref + jn,
            head + [('rot_in', rot), ('rotc_in', rotc), ('j', jb), ('rot', rot)],
        )
        e, x = optimise(a, C0, HOP[b], warm=warm, n_starts=8, seed=40)
        if jn == 'uCJ':  # the local solution is a point of the all-pairs ansatz
            e2, x2 = optimise(a, C0, HOP[b], warm=embed_local(sols[ref, 'locJ']), n_starts=1, seed=0)
            if e2 < e:
                e, x = e2, x2
        sols[ref, jn] = a.split(x)
        src[ref + '+' + jn] = conv_(dr.prepare(a.gens, x, C0))
        info[ref + '+' + jn] = dict(nparam=a.nparam)
    print('  optimised %s dressings  [%.0fs]' % (jn, time.time() - t0), flush=True)

if ADAPT_KS:  # ADAPT states as sampling sources, from the HF determinant and from the SPA-OO state
    from openfermion import FermionOperator

    from pycmf.qcsolver import adapt as sv
    from pycmf.qcsolver.sparse_adapt import core as sc
    from pycmf.qcsolver.sparse_adapt.adapt import SparseADAPT, active_mp2_t2

    def pair_generator(i, a):
        up = FermionOperator(((2 * a, 1), (2 * a + 1, 1), (2 * i + 1, 0), (2 * i, 0)))
        dn = FermionOperator(((2 * i, 1), (2 * i + 1, 1), (2 * a + 1, 0), (2 * a, 0)))
        return up - dn

    pos = {int(x): j for j, x in enumerate(sp.strs)}

    def ci_matrix(k, c):
        """Sparse determinant vector (key = alpha | beta << SHIFT) as a (strings, strings) matrix."""
        C = np.zeros((sp.ds, sp.ds))
        ia = [pos[int(x)] for x in k & ((1 << sc.SHIFT) - 1)]
        ib = [pos[int(x)] for x in k >> sc.SHIFT]
        C[ia, ib] = c
        return C

    gsd = sv.singlet_gsd_pool(n)
    pair_ops = [pair_generator(int(i), int(a_)) for i, a_ in m.pairs]
    preload = list(range(len(gsd), len(gsd) + len(pair_ops)))
    STARTS = {
        'HF': ('HF', gsd, [], np.zeros(0), lambda C: C),
        'SPA': ('SPA', gsd + pair_ops, preload, 0.5 * theta_spa, to_hf),
    }
    for ref, (b, pool, ops0, th0, conv_) in STARTS.items():
        g1, g2 = INTS[b]
        ad = SparseADAPT(g1, g2, 0.0, n, nelec, pool, trunc=1e-8)
        ad.set_t2_screen(sv.t2_operator(active_mp2_t2(g1, g2, K), K), frac=0.3)
        ad.ops, ad.theta = list(ops0), np.array(th0, float)
        done = 0
        for kk in ADAPT_KS:
            ad.kernel(max_ops=kk - done, gtol=1e-4, verbose=False)
            if ops0 and done == 0:
                assert abs(ad.trace[0][1] - e_spa) < 1e-8, 'pre-loaded state is not the SPA-OO state'
            done = len(ad.ops) - len(ops0)
            C = ci_matrix(ad.k, ad.c)
            assert abs(energy(C, b) - ad.e_tot) < 1e-6, 'sign convention of the sparse determinants'
            lab = 'ADAPT/%s %d' % (ref, done)
            src[lab] = conv_(C)
            info[lab] = dict(nparam=len(ad.ops), n_grad=int(ad.stats['n_grad']))
            if done < kk:  # converged before the checkpoint
                break
        print(
            '  ADAPT from %s: %d operators  [%.0fs]' % (ref, done, time.time() - t0),
            flush=True,
        )

STATE = {s: {'HF': C, 'SPA': to_spa(C)} for s, C in src.items()}
for s, d in STATE.items():
    eh, es = energy(d['HF'], 'HF'), energy(d['SPA'], 'SPA')
    assert abs(eh - es) < 1e-8, (s, eh, es)
    info[s]['state_err_mHa'] = 1e3 * (eh - e_fci)
    info[s]['S2'] = fs.s2_value(sp, d['HF'] / np.linalg.norm(d['HF']))


# ---------------------------------------------------------------------------- OBDF-guided SQD
guide_rows = []
if 'guide' in OPTS:
    from qiskit.primitives import BitArray

    from pycmf.qcsolver import sqd

    inp = sqd.obdf_sqd_inputs(obdf)
    assert np.allclose(np.asarray(inp['h1']).real, h1, atol=1e-10) and abs(inp['e_core'] - ec) < 1e-10
    cols = np.arange(n - 1, -1, -1)

    def to_bit_array(C, nshots, seed):
        """Sample |C|^2; row layout of qiskit-addon-sqd: [beta | alpha], column c = orbital n-1-c."""
        P = np.abs(C.reshape(-1)) ** 2
        idx = np.random.default_rng(seed).choice(sp.d, size=nshots, p=P / P.sum())
        ia, ib = np.divmod(idx, sp.ds)
        a_, b_ = sp.strs[ia], sp.strs[ib]
        mat = np.concatenate([(b_[:, None] >> cols) & 1, (a_[:, None] >> cols) & 1], axis=1).astype(bool)
        return BitArray.from_bool_array(mat, order='big'), np.unique(np.concatenate([ia, ib]))

    GSRC = ['LUCJ(CCSD)', 'HF+uCJ', 'SPA-OO', 'SPA+uCJ', 'ADAPT/HF 4', 'ADAPT/HF 8', 'ADAPT/SPA 4']
    GSRC = ['uniform'] + [x for x in GSRC + ['ADAPT/SPA 8'] if x in STATE]
    GM = {'sqd': None, 'guide': dict(phase2='pt1'), 'guide_np': dict(phase2='pt1', prior_trust=0.0)}
    for s in GSRC:
        for N in SHOTS:
            acc = {k: [] for k in ('union', *GM)}
            for r in range(GUIDE_REP):
                seed = zlib.crc32(('%s|%d|%d' % (s, N, r)).encode()) % 2**31
                if s == 'uniform':
                    bits = sqd.uniform_bit_array(N, 2 * n, seed=seed)
                else:
                    bits, A = to_bit_array(STATE[s]['HF'], N, seed)
                    acc['union'].append((1e3 * (e_sub('HF', A) - e_fci), len(A) ** 2))
                for mth, opts in GM.items():
                    try:
                        if opts is None:
                            e, dd, _ = sqd.sqd_baseline(inp, bits, samples_per_batch=GUIDE_SPB, seed=seed)
                        else:
                            ob = sqd.OBDFGuideSQD.from_inputs(inp, samples_per_batch=GUIDE_SPB, **opts)
                            e = ob.kernel(bits, seed=seed)
                            dd = ob.dim[0] * ob.dim[1]
                    except Exception as exc:  # report, do not hide
                        print('  guide %s %s N=%d FAILED %s: %s' % (s, mth, N, type(exc).__name__, exc))
                        continue
                    acc[mth].append((1e3 * (e - ec - e_fci), int(dd)))
            row = dict(source=s, shots=N)
            for k, v in acc.items():
                row[k] = [float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))] if v else None
            guide_rows.append(row)
    print('  OBDF-guided SQD done  [%.0fs]' % (time.time() - t0), flush=True)
    print('  HF basis, mean of %d repetitions: err/mHa (D)' % GUIDE_REP)
    print(
        '  source       shots |       all strings |      original SQD |     OBDF-guided   |  guided, no ref'
    )
    g = lambda x: '%9.3f (%5.0f)' % tuple(x) if x else '        -        '
    for row in guide_rows:
        print(
            '  %-12s %5d | %s | %s | %s | %s'
            % (
                row['source'],
                row['shots'],
                g(row['union']),
                g(row['sqd']),
                g(row['guide']),
                g(row['guide_np']),
            ),
            flush=True,
        )


# ---------------------------------------------------------------------------- fixed-M curves
def weights(C):
    P = np.abs(C) ** 2
    P = P / P.sum()
    return P.sum(1) + P.sum(0), P


def best_sets(b, oracle_order):
    """Swap-optimised string sets for M = 1 .. ds: {M: (indices, energy)}."""
    out, prev = {}, None
    allidx = np.arange(sp.ds)
    for M in range(1, sp.ds + 1):
        starts = [np.sort(oracle_order[:M])]
        if prev is not None:
            rest = np.setdiff1d(allidx, prev)
            starts.append(np.sort(np.append(prev, min(rest, key=lambda s: e_sub(b, np.append(prev, s))))))
        best = None
        for A in starts:
            e = e_sub(b, A)
            improved = True
            while improved:
                improved = False
                for i in range(M):
                    for s in np.setdiff1d(allidx, A):
                        B = A.copy()
                        B[i] = s
                        eb = e_sub(b, B)
                        if eb < e - 1e-10:
                            A, e, improved = np.sort(B), eb, True
                            break
                    if improved:
                        break
            if best is None or e < best[1]:
                best = (A, e)
        out[M], prev = best, best[0]
    return out


def first_M(curve, thr):
    for M, err in curve:
        if err < thr:
            return int(M)
    return None


res = {}
for b in INTS:
    for s, d in STATE.items():
        w, P = weights(d[b])
        rng = np.random.default_rng([2026, zlib.crc32((s + '|' + b).encode())])  # one stream per row
        order = np.argsort(-w, kind='stable')
        nsup = int((w > WCUT).sum())
        curve = [(M, 1e3 * (e_sub(b, order[:M]) - e_fci)) for M in range(1, nsup + 1)]
        shots = []
        for N in SHOTS:
            rows = []
            for _ in range(NREP):
                ia, ib = np.divmod(rng.choice(sp.d, size=N, p=P.ravel()), sp.ds)
                A = np.unique(np.concatenate([ia, ib]))
                rows.append((len(A), 1e3 * (e_sub(b, A) - e_fci)))
            rows = np.array(rows)
            shots.append(
                dict(
                    shots=N,
                    M=float(rows[:, 0].mean()),
                    err_mHa=float(rows[:, 1].mean()),
                )
            )
        res[(s, b)] = dict(source=s, basis=b, support=nsup, curve=curve, shots=shots, **info[s])
    oracle_order = np.argsort(-weights(STATE['FCI'][b])[0], kind='stable')
    bs = best_sets(b, oracle_order)
    res[('best', b)] = dict(
        source='best',
        basis=b,
        support=sp.ds,
        curve=[(M, 1e3 * (bs[M][1] - e_fci)) for M in sorted(bs)],
        shots=[],
        nparam=0,
        state_err_mHa=0.0,
        S2=0.0,
    )
    print('  basis %s done  [%.0fs]' % (b, time.time() - t0), flush=True)

Mh = sp.ds // 2
print(
    '  source      basis  state/mHa  supp | M for 1.6, 0.1 mHa | err/mHa at M=%d (d=%d) |'
    ' shots: M, err/mHa at N = %s' % (Mh, Mh * Mh, ', '.join(map(str, SHOTS)))
)
for (s, b), r in sorted(res.items(), key=lambda kv: (kv[0][1], kv[0][0] != 'best', kv[0][0] != 'FCI')):
    c = dict(r['curve'])
    f = lambda x: '%3d' % x if x else '  -'
    print(
        '  %-11s %-5s %9.3f %5d |      %s  %s      | %s | %s'
        % (
            (
                s,
                b,
                r['state_err_mHa'],
                r['support'],
                f(first_M(r['curve'], 1.6)),
                f(first_M(r['curve'], 0.1)),
            )
            + ('%12.4f' % c[Mh] if Mh in c else '           -',)
            + ('  '.join('%4.1f %8.3f' % (x['M'], x['err_mHa']) for x in r['shots']),)
        ),
        flush=True,
    )
json.dump(
    dict(
        key=key,
        dim=sp.d,
        nstrings=sp.ds,
        e_fci=e_fci + ec,
        hf_mHa=1e3 * (e_hf - e_fci),
        spa_oo_mHa=1e3 * (e_spa - e_fci),
        pairs=[list(map(int, p)) for p in m.pairs],
        runs=list(res.values()),
        guide=guide_rows,
    ),
    open('fixed_m_sqd_%s.json' % key, 'w'),
    indent=1,
)
print('done %s in %.0f s' % (key, time.time() - t0))
