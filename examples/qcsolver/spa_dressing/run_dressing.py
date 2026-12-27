"""
Driver: all dressing variants on one system.  Usage: python3 run_dressing.py <key>
Results are printed and saved to results_<key>.json.
CNOT numbers are textbook estimates (no compilation, all-to-all connectivity):
  SPA pair            1 CNOT in the hard-core-boson (HCB) register
  HCB -> JW decode    1 CNOT per spatial orbital
  pair hop in HCB     2 CNOT          ZZ phase            2 CNOT
  Givens (one spin)   2 CNOT, full rotation n(n-1)/2 Givens per spin
  pair exchange in JW 13 CNOT         spin-free double    >= 52 CNOT (4 spin-orbital doubles, 1 Trotter step)
"""

import sys
import json
import time
import itertools
import numpy as np
import dressing as dr

SYSTEMS = {}
for R in (1.0, 2.0, 3.0):
    SYSTEMS['H4_%.1f' % R] = ('H4 R=%.1f' % R, [('H', (0, 0, R * i)) for i in range(4)], '6-31g', 4, 4)
for R in (1.0, 2.0):
    SYSTEMS['H6_%.1f' % R] = ('H6 R=%.1f' % R, [('H', (0, 0, R * i)) for i in range(6)], '6-31g', 6, 6)
for R in (1.10, 1.75, 2.40):
    SYSTEMS['N2_%.2f' % R] = ('N2 R=%.2f' % R, [('N', (0, 0, 0)), ('N', (0, 0, R))], '6-31g', 6, 6)


def main(key):
    label, atoms, basis, ncas, nelecas = SYSTEMS[key]
    t0 = time.time()
    h1, h2, ecore, e_casci = dr.active_integrals(atoms, basis, ncas, nelecas)
    n, K = ncas, nelecas // 2
    sp = dr.Space(n, K)
    H = sp.hamiltonian(h1, h2)
    S2 = sp.s2_matrix()
    w, v = np.linalg.eigh(H)
    s2e = np.array([v[:, k] @ S2 @ v[:, k] for k in range(len(w))])
    e_fci = float(w[np.where(s2e < 1e-6)[0][0]])
    C0 = sp.hf()
    print(
        '%s: n=%d K=%d  E_FCI(singlet)=%.6f  (pyscf CASCI %.6f)' % (label, n, K, e_fci + ecore, e_casci),
        flush=True,
    )

    rot, rotc = dr.block_rot(sp), dr.block_rotc(sp)
    nrot, npair2 = len(rot), n * (n - 1) // 2
    rows = []

    def record(name, ans, x, cnot, note=''):
        C = dr.prepare(ans.gens, x, C0)
        e = float(np.real(np.vdot(C.reshape(-1), H @ C.reshape(-1))))
        inner = [g for b, gs in ans.blocks if b not in ('rot', 'rotc') for g in gs]
        xin = np.concatenate(
            [x[ans.slices[b]] for b, _ in ans.blocks if b not in ('rot', 'rotc')] or [np.zeros(0)]
        )
        Cin = dr.prepare(inner, xin, C0)
        row = dict(
            name=name,
            err_mHa=(e - e_fci) * 1e3,
            S2=dr.s2_value(S2, C),
            sen_pos=dr.seniority_pos(Cin),
            n_circ=len(inner),
            n_class=ans.nparam - len(inner),
            cnot=cnot,
            note=note,
        )
        rows.append(row)
        print(
            '  %-22s err %9.3f mHa  <S2> %7.4f  Omega>0 %.3f  circ.params %3d  CNOT~%4d  %s  [%.0fs]'
            % (name, row['err_mHa'], row['S2'], row['sen_pos'], row['n_circ'], cnot, note, time.time() - t0),
            flush=True,
        )
        return e

    # ---- SPA (theta only, canonical orbitals) and SPA-OO over all pairings
    occ, vir = list(range(K)), list(range(K, n))
    best_spa, best_oo = None, None
    for perm in itertools.permutations(vir):
        pairs = list(zip(occ, perm))
        px = dr.block_px(sp, pairs)
        a0 = dr.Ansatz('SPA', [('px', px)])
        e0, x0 = dr.optimise(a0, C0, H, n_starts=6, seed=1)
        if best_spa is None or e0 < best_spa[0] - 1e-10:
            best_spa = (e0, x0, pairs, a0)
        a1 = dr.Ansatz('SPA-OO', [('px', px), ('rot', rot)])
        e1, x1 = dr.optimise(a1, C0, H, warm={'px': x0}, n_starts=8, seed=2)
        if best_oo is None or e1 < best_oo[0] - 1e-10:
            best_oo = (e1, x1, pairs, a1)
    record('SPA', best_spa[3], best_spa[1], K, 'pairs %s' % best_spa[2])
    e_oo, x_oo, pairs, a_oo = best_oo
    record('SPA-OO', a_oo, x_oo, K, 'pairs %s' % pairs)
    base = a_oo.split(x_oo)  # blocks px, rot
    px = dr.block_px(sp, pairs)

    # ---- seniority-zero ceilings
    R0 = np.eye(sp.ds)
    M = np.einsum('ai,bi->abi', R0, R0).reshape(sp.d, sp.ds)
    e_doci = float(np.linalg.eigvalsh(M.T @ H @ M)[0])
    rng = np.random.default_rng(5)
    starts = [np.zeros(nrot), base['rot']] + [rng.normal(0, 0.3, nrot) for _ in range(4)]
    e_oodoci = dr.oo_doci(sp, H, rot, starts)
    print(
        '  %-22s err %9.3f mHa   (ceiling of seniority-zero dressings without OO)'
        % ('DOCI', (e_doci - e_fci) * 1e3)
    )
    print(
        '  %-22s err %9.3f mHa   (ceiling of seniority-zero dressings with OO)  [%.0fs]'
        % ('OO-DOCI', (e_oodoci - e_fci) * 1e3, time.time() - t0),
        flush=True,
    )

    hop, jsf, jsr, sc = dr.block_hop(sp, pairs), dr.block_jsf(sp), dr.block_jsr(sp), dr.block_sc(sp, pairs)
    c_rot = 2 * n * (n - 1)
    c_jas = 8 * npair2 + 2 * n

    # 1. pair hopping between pairs (seniority zero)
    a = dr.Ansatz('hop', [('px', px), ('hop', hop), ('rot', rot)])
    e, x = dr.optimise(a, C0, H, warm=base, n_starts=8, seed=11)
    record('SPA+hop', a, x, K + 2 * len(hop))
    sol_hop = a.split(x)

    # 2a. phase Jastrow on the seniority-zero state (complex outer rotation is classical)
    a = dr.Ansatz('jsen0', [('px', px), ('jsf', jsf), ('rot', rot), ('rotc', rotc)])
    e, x = dr.optimise(a, C0, H, warm=base, n_starts=8, seed=12)
    record('SPA+J(sen0)', a, x, K + 2 * npair2)

    # 2b. uCJ-type dressing: inner complex rotation + Jastrow
    a = dr.Ansatz(
        'ucj_sf', [('px', px), ('rot_in', rot), ('rotc_in', rotc), ('jsf', jsf), ('rot', rot), ('rotc', rotc)]
    )
    e, x = dr.optimise(a, C0, H, warm=base, n_starts=10, seed=13)
    record('SPA+uCJ(spin-free)', a, x, K + n + c_rot + c_jas)
    sol = a.split(x)
    warm = dict(sol)
    warm['jsr'] = np.concatenate([np.repeat(sol['jsf'][:npair2], 2), sol['jsf'][npair2:]])
    a = dr.Ansatz(
        'ucj_sr', [('px', px), ('rot_in', rot), ('rotc_in', rotc), ('jsr', jsr), ('rot', rot), ('rotc', rotc)]
    )
    e, x = dr.optimise(a, C0, H, warm=warm, n_starts=10, seed=14)
    record('SPA+uCJ(spin-res.)', a, x, K + n + c_rot + c_jas)
    a = dr.Ansatz('hf_ucj', [('rot_in', rot), ('rotc_in', rotc), ('jsf', jsf), ('rot', rot), ('rotc', rotc)])
    e, x = dr.optimise(a, C0, H, warm=None, n_starts=10, seed=15)
    record('HF+uCJ(spin-free)', a, x, 4 * K * (n - K) + c_jas, 'no SPA layer')

    # 3. layers: SPA pair exchange + in-circuit Givens network (tUPS-like)
    a = dr.Ansatz('L2', [('px', px), ('rot_in', rot), ('px2', px), ('rot', rot)])
    e, x = dr.optimise(a, C0, H, warm=base, n_starts=10, seed=16)
    record('SPA 2 layers', a, x, K + n + c_rot + 13 * K)
    a3 = dr.Ansatz(
        'L3', [('px', px), ('rot_in', rot), ('px2', px), ('rot_in2', rot), ('px3', px), ('rot', rot)]
    )
    e, x = dr.optimise(a3, C0, H, warm=a.split(x), n_starts=10, seed=17)
    record('SPA 3 layers', a3, x, K + n + 2 * (c_rot + 13 * K))

    # 4. spin-preserving inter-pair doubles
    a = dr.Ansatz('sc', [('px', px), ('sc', sc), ('rot', rot)])
    e, x = dr.optimise(a, C0, H, warm=base, n_starts=10, seed=18)
    record('SPA+SC', a, x, K + n + 52 * len(sc))
    sol_sc = a.split(x)
    a = dr.Ansatz('hop_sc', [('px', px), ('hop', hop), ('sc', sc), ('rot', rot)])
    e1, x1 = dr.optimise(a, C0, H, warm=sol_sc, n_starts=6, seed=19)
    e2, x2 = dr.optimise(a, C0, H, warm=sol_hop, n_starts=6, seed=20)
    record('SPA+hop+SC', a, x1 if e1 < e2 else x2, K + 2 * len(hop) + n + 52 * len(sc))

    # 5. ADAPT with the spin-free GSD pool: HF reference vs SPA-OO reference
    pool = dr.build_pool(sp)
    print('  ADAPT pool size %d  [%.0fs]' % (len(pool), time.time() - t0), flush=True)
    Rm = dr.rot_matrix(rot, base['rot'], sp.ds).real
    W = np.kron(Rm, Rm)
    H_oo = W.T @ H @ W
    C_spa = dr.prepare(px, base['px'], C0)
    assert abs(np.real(np.vdot(C_spa.reshape(-1), H_oo @ C_spa.reshape(-1))) - e_oo) < 1e-8
    adapt_out = {}
    for ref, Href, Cref in (('HF', H, C0), ('SPA-OO', H_oo, C_spa)):
        errs, labels = dr.adapt(sp, Href, Cref, pool, e_fci, max_ops=80, tol=1e-5)

        def first(th):
            hit = [k for k, e_ in enumerate(errs) if e_ < th]
            return hit[0] if hit else None

        adapt_out[ref] = dict(
            errs_mHa=[e_ * 1e3 for e_ in errs], labels=labels,
            n_1p6=first(1.6e-3), n_0p1=first(1e-4)
        )
        print(
            '  ADAPT from %-7s start %8.3f mHa | ops to 1.6 mHa: %s | to 0.1 mHa: %s'
            ' | final %.4f mHa with %d ops  [%.0fs]'
            % (ref, errs[0] * 1e3, first(1.6e-3), first(1e-4), errs[-1] * 1e3, len(labels), time.time() - t0),
            flush=True,
        )
        print('     first operators: %s' % labels[:8])
        print('     error path (mHa): %s' % ' '.join('%.2f' % (e_ * 1e3) for e_ in errs[:25]), flush=True)

    json.dump(
        dict(
            label=label,
            e_fci=e_fci + ecore,
            pairs=pairs,
            doci_mHa=(e_doci - e_fci) * 1e3,
            oodoci_mHa=(e_oodoci - e_fci) * 1e3,
            rows=rows,
            adapt=adapt_out,
        ),
        open('results_%s.json' % key, 'w'),
        indent=1,
    )
    print('done %s in %.0f s' % (label, time.time() - t0), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
