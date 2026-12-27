import numpy as np
import scipy.sparse as sp
from spa_spin_rot import active_integrals, Model, best_pairing, run_ansatz


def s2_operator(m):
    n = m.n
    Sp = sum((m.cre[2 * p] @ m.ann[2 * p + 1] for p in range(n)), sp.csr_matrix((m.dim, m.dim)))
    Sm = Sp.T.tocsr()
    Sz = sum(
        (0.5 * ((m.cre[2 * p] @ m.ann[2 * p]) - (m.cre[2 * p + 1] @ m.ann[2 * p + 1])) for p in range(n)),
        sp.csr_matrix((m.dim, m.dim)),
    )
    return (Sm @ Sp + Sz @ Sz + Sz).tocsr()


def analyse(m, S2, pairs, theta, Ka, Kb):
    e, psi = m.energy(pairs, theta, Ka, Kb)
    s2 = float(psi @ (S2 @ psi))
    idx = np.where(m.sector)[0]
    S2s = S2[idx][:, idx].toarray()
    w, V = np.linalg.eigh(S2s)
    P0 = V[:, np.abs(w) < 1e-6]
    c = P0.T @ psi[idx]
    w0 = float(c @ c)
    psi_p = np.zeros(m.dim)
    psi_p[idx] = P0 @ c
    if w0 < 1e-12:
        return e, s2, w0, float('nan')
    psi_p /= np.linalg.norm(psi_p)
    e_proj = float(psi_p @ (m.H @ psi_p)) + m.ecore
    return e, s2, w0, e_proj


if __name__ == '__main__':
    cases = []
    for R in (2.0, 3.0):
        cases.append(('H4 R=%.1f' % R, [('H', (0, 0, R * i)) for i in range(4)], 4, 4))
    for R in (1.10, 1.75, 2.40):
        cases.append(('N2 R=%.2f' % R, [('N', (0, 0, 0)), ('N', (0, 0, R))], 6, 6))

    print(
        '%-11s %-14s %12s %10s %12s %12s %12s'
        % ('system', 'ansatz', 'E (Ha)', '<S2>', 'S=0 wt', 'E_proj-FCI', 'E-FCI'),
        flush=True,
    )
    for label, atoms, ncas, nelecas in cases:
        h1, h2, ec, _, _, _ = active_integrals(atoms, '6-31g', ncas, nelecas)
        m = Model(h1, h2, ec, nelecas)
        S2 = s2_operator(m)
        fci = m.fci()
        pairs, r0 = best_pairing(m, list(range(nelecas // 2)), list(range(nelecas // 2, ncas)))
        for kind in ('spin_summed', 'spin_dependent'):
            r = run_ansatz(m, pairs, kind, n_starts=4, theta0=r0['theta'])
            e, s2, w0, ep = analyse(m, S2, pairs, r['theta'], r['Ka'], r['Kb'])
            print(
                '%-11s %-14s %12.6f %10.4f %12.4f %12.3f %12.3f'
                % (label, kind, e, s2, w0, (ep - fci) * 1e3, (e - fci) * 1e3),
                flush=True,
            )
