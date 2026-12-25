import numpy as np
from scipy.optimize import minimize
from spa_spin_rot import active_integrals, Model, best_pairing, antisym_from_params

atoms = [('H', (0, 0, 1.0 * i)) for i in range(4)]
h1, h2, ec, ecas, mo, nc = active_integrals(atoms, '6-31g', 4, 4)
m = Model(h1, h2, ec, 4)
print('FCI', m.fci(), flush=True)
pairs, r = best_pairing(m, [0, 1], [2, 3])
print('pairs', pairs, 'theta-only E', r['E'], flush=True)
th = r['theta']
n = m.n
nk = n * (n - 1) // 2
rng = np.random.default_rng(0)


def f(x, kind):
    Ka = antisym_from_params(x[2 : 2 + nk], n)
    Kb = Ka if kind == 'ss' else antisym_from_params(x[2 + nk : 2 + 2 * nk], n)
    return m.energy(pairs, x[:2], Ka, Kb)[0]


for kind, npar in [('ss', 2 + nk), ('sd', 2 + 2 * nk)]:
    best = None
    for k in range(12):
        x0 = np.zeros(npar)
        x0[:2] = th
        if k:
            x0[2:] = rng.normal(0, 0.3, npar - 2)
        res = minimize(f, x0, args=(kind,), method='BFGS', options={'gtol': 1e-7, 'maxiter': 1000})
        print(kind, k, round((res.fun - m.fci()) * 1e3, 3), 'mHa', res.nit, res.message, flush=True)
        if best is None or res.fun < best.fun:
            best = res
    print(kind, 'best err mHa', round((best.fun - m.fci()) * 1e3, 3), flush=True)
