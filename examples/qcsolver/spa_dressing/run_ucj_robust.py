"""Robustness of the k=1 optimisation at stretched N2: many more starts, wider start scales.
Usage: python3 run_ucj_robust.py <key> <ref: SPA|HF> <variant: full|loc> <seed>"""

import sys, json, time
import numpy as np
import dressing as dr
from run_dressing import SYSTEMS
from run_ucj_study import block_j_local_sf

key, ref, var, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
label, atoms, basis, ncas, nelecas = SYSTEMS[key]
t0 = time.time()
h1, h2, ecore, _ = dr.active_integrals(atoms, basis, ncas, nelecas)
n, K = ncas, nelecas // 2
sp = dr.Space(n, K)
H = sp.hamiltonian(h1, h2)
S2 = sp.s2_matrix()
w, v = np.linalg.eigh(H)
e_fci = float(w[[k for k in range(len(w)) if v[:, k] @ S2 @ v[:, k] < 1e-6][0]])
C0 = sp.hf()
rot, rotc = dr.block_rot(sp), dr.block_rotc(sp)
px = dr.block_px(sp, [(i, K + i) for i in range(K)])
a0 = dr.Ansatz('SPA', [('px', px)])
e0, x0 = dr.optimise(a0, C0, H, n_starts=6, seed=1)
a1 = dr.Ansatz('SPA-OO', [('px', px), ('rot', rot)])
e1, x1 = dr.optimise(a1, C0, H, warm={'px': x0}, n_starts=8, seed=2)
j = dr.block_jsf(sp) if var == 'full' else block_j_local_sf(sp)
blocks = ([('px', px)] if ref == 'SPA' else []) + [
    ('rot_in', rot),
    ('rotc_in', rotc),
    ('j', j),
    ('rot', rot),
    ('rotc', rotc),
]
ans = dr.Ansatz(var, blocks)
e, x = dr.optimise(
    ans,
    C0,
    H,
    warm=dict(a1.split(x1)) if ref == 'SPA' else None,
    n_starts=16,
    seed=seed,
    scales=(0.1, 0.3, 0.6, 1.0),
)
C = dr.prepare(ans.gens, x, C0)
print(
    '%s %s %s seed %d: err %.3f mHa  <S2> %.4f  [%.0fs]'
    % (key, ref, var, seed, (e - e_fci) * 1e3, dr.s2_value(S2, C), time.time() - t0),
    flush=True,
)
