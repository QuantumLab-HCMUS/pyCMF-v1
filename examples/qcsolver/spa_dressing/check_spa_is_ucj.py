"""Is the SPA state a one-layer uCJ state on HF with pair-block rotations and on-site Jastrow only?
Maximise |<SPA|uCJ_pair(x)|HF>|^2 for arbitrary SPA angles."""

import numpy as np
import dressing as dr

for n, K in ((4, 2), (6, 3)):
    sp = dr.Space(n, K)
    C0 = sp.hf()
    E = sp.E
    occ = sp.occ
    pairs = [(i, K + i) for i in range(K)]
    px = dr.block_px(sp, pairs)
    rng = np.random.default_rng(3)
    theta = rng.uniform(0.2, 1.3, K)
    Cs = dr.prepare(px, theta, C0).reshape(-1)
    Hproj = -np.outer(Cs, Cs.conj())

    def blk():
        g = [dr.OneBody(E[p, q] - E[q, p]) for p, q in pairs]
        g += [dr.OneBody(1j * (E[p, q] + E[q, p])) for p, q in pairs]
        g += [dr.OneBody(1j * E[p, p]) for p in range(n)]
        return g

    jon = [dr.Diag(occ[p][:, None] * occ[p][None, :]) for p in range(n)]
    ans = dr.Ansatz('pair-uCJ', [('k_in', blk()), ('j', jon), ('k_out', blk())])
    e, x = dr.optimise(ans, C0, Hproj, n_starts=30, seed=7, scales=(0.3, 0.8, 1.5))
    print(
        'n=%d K=%d  SPA angles %s  max fidelity %.10f  (params %d)'
        % (n, K, np.round(theta, 3), -e, ans.nparam)
    )
