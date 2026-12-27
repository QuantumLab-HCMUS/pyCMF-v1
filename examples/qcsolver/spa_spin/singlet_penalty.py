"""
Singlet-penalty optimisation for the spin-dependent SPA + orbital rotation.

Objective (per penalty weight lam):
    F(theta, Ka, Kb) = E(psi) + lam * <S^2>(psi),   psi = exp(G) |SPA(theta)> / norm

lam is increased step by step (warm start from the previous solution). The
final energy is reported together with <S^2> and the weight of S = 0. This is
an approximate singlet, so the result is NOT a projected energy: the reported
error is E - E_FCI(singlet), and the sign of any gain must be read with <S^2>.
"""

import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import minimize

from spa_spin_rot import active_integrals, Model, antisym_from_params


def s2_operator(m):
    n = m.n
    Sp = sum((m.cre[2 * p] @ m.ann[2 * p + 1] for p in range(n)), sp.csr_matrix((m.dim, m.dim)))
    Sm = Sp.T.tocsr()
    Sz = sum(
        (0.5 * ((m.cre[2 * p] @ m.ann[2 * p]) - (m.cre[2 * p + 1] @ m.ann[2 * p + 1])) for p in range(n)),
        sp.csr_matrix((m.dim, m.dim)),
    )
    return (Sm @ Sp + Sz @ Sz + Sz).tocsr()


def run_penalty(model, S2op, pairs, theta0, kind, lams, scale=0.3, n_starts=4, seed=1):
    n = model.n
    npair = len(pairs)
    nk = n * (n - 1) // 2
    rng = np.random.default_rng(seed)
    nparam = npair + (0 if kind == 'theta' else nk if kind == 'spin_summed' else 2 * nk)

    def unpack(x):
        theta = x[:npair]
        if kind == 'theta':
            return theta, np.zeros((n, n)), np.zeros((n, n))
        Ka = antisym_from_params(x[npair : npair + nk], n)
        if kind == 'spin_summed':
            return theta, Ka, Ka
        Kb = antisym_from_params(x[npair + nk : npair + 2 * nk], n)
        return theta, Ka, Kb

    def state(x):
        theta, Ka, Kb = unpack(x)
        psi = model.spa_state(pairs, theta)
        if np.any(Ka) or np.any(Kb):
            psi = expm_multiply(model.rotation_generator(Ka, Kb), psi)
        return psi / np.linalg.norm(psi)

    def make_f(lam):
        def f(x):
            psi = state(x)
            e = float(psi @ (model.H @ psi)) + model.ecore
            s2 = float(psi @ (S2op @ psi))
            return e + lam * s2

        return f

    x = np.zeros(nparam)
    x[:npair] = theta0
    best_x = x.copy()
    history = []
    for lam in lams:
        f = make_f(lam)
        best = None
        starts = [best_x]
        for k in range(1, n_starts):
            xs = best_x.copy()
            xs[npair:] = rng.normal(0.0, scale, nparam - npair)
            starts.append(xs)
        for x0 in starts:
            res = minimize(f, x0, method='BFGS', options={'gtol': 1e-7, 'maxiter': 500})
            if best is None or res.fun < best.fun:
                best = res
        best_x = best.x
        psi = state(best_x)
        e = float(psi @ (model.H @ psi)) + model.ecore
        s2 = float(psi @ (S2op @ psi))
        history.append((lam, e, s2))
    psi = state(best_x)
    w_s0 = float(np.sum(np.abs(psi[model.omega0]) ** 2))
    return dict(E=history[-1][1], S2=history[-1][2], history=history, omega_pos=1.0 - w_s0)


def study(label, atoms, basis, ncas, nelecas):
    h1, h2, ecore, e_casci, mo, ncore = active_integrals(atoms, basis, ncas, nelecas)
    model = Model(h1, h2, ecore, nelecas)
    S2op = s2_operator(model)
    e_fci = model.fci()
    from spa_spin_rot import best_pairing

    nocc = nelecas // 2
    pairs, r_theta = best_pairing(model, list(range(nocc)), list(range(nocc, ncas)))
    th0 = r_theta['theta']
    lams = [0.0, 0.1, 1.0, 10.0]
    out = []
    for kind, name in [('spin_summed', 'spin-summed rot.'), ('spin_dependent', 'spin-dependent rot.')]:
        r = run_penalty(model, S2op, pairs, th0, kind, lams)
        out.append((label, name, r['E'], (r['E'] - e_fci) * 1e3, r['S2'], r['omega_pos'], r['history']))
    return e_fci, out


if __name__ == '__main__':
    cases = []
    for R in (2.0, 3.0):
        atoms = [('H', (0, 0, R * i)) for i in range(4)]
        cases.append(('H4 R=%.1f' % R, atoms, '6-31g', 4, 4))
    for R in (1.75, 2.40):
        atoms = [('N', (0, 0, 0)), ('N', (0, 0, R))]
        cases.append(('N2 R=%.2f' % R, atoms, '6-31g', 6, 6))
    print('%-12s %-18s %14s %12s %8s %10s' % ('system', 'ansatz', 'E (Ha)', 'E-FCI mHa', '<S2>', 'Omega>0'))
    for label, atoms, basis, ncas, nelecas in cases:
        e_fci, rows = study(label, atoms, basis, ncas, nelecas)
        print('%-12s %-18s %14.6f %12s' % (label, 'FCI (singlet)', e_fci, '0.000'))
        for lab, name, e, err, s2, om, hist in rows:
            print('%-12s %-18s %14.6f %12.3f %8.3f %10.3f' % (lab, name, e, err, s2, om))
            print('   path (lam, E, S2):', ['(%g, %.5f, %.3f)' % h for h in hist])
        sys.stdout.flush()
