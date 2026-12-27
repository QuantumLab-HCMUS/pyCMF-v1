"""
Follow-up study of the Jastrow dressing: which parts of uCJ are needed on top of SPA,
and how much the SPA reference buys compared with the Hartree-Fock reference.

Usage: python3 run_ucj_study.py <key>      (keys as in run_dressing.py)

Variants, each on the SPA reference and on the HF reference:
  full   k=1   complex inner rotation + all spin-free J_pq (N_p N_q) + on-site
  real   k=1   real inner rotation only (Re-uCJ)
  loc-sf k=1   J restricted to on-site + nearest-neighbour N_p N_{p+1}   (spin-free, keeps S^2)
  LUCJ   k=1   J restricted to on-site opposite-spin + nearest-neighbour same-spin (the LUCJ pattern)
  full   k=2   two (rotation, Jastrow) layers
The outer (final) orbital rotation is complex and counted as classical (a change of basis of H).
CNOT numbers are textbook estimates, all-to-all connectivity, no compilation:
  SPA K, HCB->JW decode n, Givens network on a general state 2n(n-1), on a determinant 4K(n-K),
  each n_p n_q phase 2 CNOT.
"""

import sys, json, time
import numpy as np
import dressing as dr
from run_dressing import SYSTEMS


def block_j_local_sf(sp):
    n, occ = sp.n, sp.occ
    N = occ[:, :, None] + occ[:, None, :]
    gens = [dr.Diag(N[p] * N[p + 1], 'Jsf(%d,%d)' % (p, p + 1)) for p in range(n - 1)]
    gens += [dr.Diag(occ[p][:, None] * occ[p][None, :], 'Jon(%d)' % p) for p in range(n)]
    return gens


def block_j_lucj(sp):
    n, occ = sp.n, sp.occ
    gens = []
    for p in range(n - 1):
        same = (occ[p] * occ[p + 1])[:, None] + (occ[p] * occ[p + 1])[None, :]
        gens.append(dr.Diag(same + 0.0 * occ[p][:, None] * occ[p][None, :], 'Jss(%d,%d)' % (p, p + 1)))
    gens += [dr.Diag(occ[p][:, None] * occ[p][None, :], 'Jon(%d)' % p) for p in range(n)]
    return gens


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
    print('%s: n=%d K=%d  E_FCI(singlet)=%.6f' % (label, n, K, e_fci + ecore), flush=True)

    rot, rotc = dr.block_rot(sp), dr.block_rotc(sp)
    pairs = [(i, K + i) for i in range(K)]
    px = dr.block_px(sp, pairs)
    a0 = dr.Ansatz('SPA', [('px', px)])
    e0, x0 = dr.optimise(a0, C0, H, n_starts=6, seed=1)
    a1 = dr.Ansatz('SPA-OO', [('px', px), ('rot', rot)])
    e1, x1 = dr.optimise(a1, C0, H, warm={'px': x0}, n_starts=8, seed=2)
    base = a1.split(x1)
    print(
        '  SPA-OO (pairs %s) err %.3f mHa  [%.0fs]' % (pairs, (e1 - e_fci) * 1e3, time.time() - t0),
        flush=True,
    )

    jfull, jloc, jlucj = dr.block_jsf(sp), block_j_local_sf(sp), block_j_lucj(sp)
    npair2 = n * (n - 1) // 2
    c_gen, c_det = 2 * n * (n - 1), 4 * K * (n - K)
    c_jfull = 2 * (n * n + n * (n - 1))
    c_jloc = 2 * n + 8 * (n - 1)
    c_jlucj = 2 * n + 4 * (n - 1)

    variants = [
        ('full k=1', [('rot_in', rot), ('rotc_in', rotc), ('j', jfull)], c_jfull, 1),
        ('real k=1', [('rot_in', rot), ('j', jfull)], c_jfull, 1),
        ('loc-sf k=1', [('rot_in', rot), ('rotc_in', rotc), ('j', jloc)], c_jloc, 1),
        ('LUCJ k=1', [('rot_in', rot), ('rotc_in', rotc), ('j', jlucj)], c_jlucj, 1),
        (
            'full k=2',
            [
                ('rot_in', rot),
                ('rotc_in', rotc),
                ('j', jfull),
                ('rot_in2', rot),
                ('rotc_in2', rotc),
                ('j2', jfull),
            ],
            2 * c_jfull,
            2,
        ),
    ]
    rows = []
    prev = {}
    for ref in ('SPA', 'HF'):
        for name, mid, cj, k in variants:
            blocks = ([('px', px)] if ref == 'SPA' else []) + mid + [('rot', rot), ('rotc', rotc)]
            ans = dr.Ansatz(name, blocks)
            warm = dict(base) if ref == 'SPA' else None
            if name == 'full k=2' and (ref, 'full k=1') in prev:
                warm = dict(prev[(ref, 'full k=1')])
            e, x = dr.optimise(ans, C0, H, warm=warm, n_starts=12, seed=31 + len(rows))
            prev[(ref, name)] = ans.split(x)
            C = dr.prepare(ans.gens, x, C0)
            ncirc = sum(len(g) for b, g in blocks if b not in ('rot', 'rotc'))
            if ref == 'SPA':
                cnot = K + n + k * c_gen + cj
            else:
                cnot = c_det + (k - 1) * c_gen + cj
            row = dict(
                ref=ref, name=name, err_mHa=(e - e_fci) * 1e3, S2=dr.s2_value(S2, C), n_circ=ncirc, cnot=cnot
            )
            rows.append(row)
            print(
                '  %-3s + %-11s err %9.3f mHa  <S2> %7.4f  circ.params %3d  CNOT~%4d  [%.0fs]'
                % (ref, name, row['err_mHa'], row['S2'], ncirc, cnot, time.time() - t0),
                flush=True,
            )
    json.dump(
        dict(label=label, e_fci=e_fci + ecore, spa_oo_mHa=(e1 - e_fci) * 1e3, rows=rows),
        open('ucj_%s.json' % key, 'w'),
        indent=1,
    )
    print('done %s in %.0f s' % (label, time.time() - t0), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
