import numpy as np
from spa_spin_rot import active_integrals, Model
import scipy.sparse as sp


def s2_operator(m):
    n = m.n
    Sp = sum((m.cre[2 * p] @ m.ann[2 * p + 1] for p in range(n)), sp.csr_matrix((m.dim, m.dim)))
    Sm = Sp.T.tocsr()
    Sz = sum(
        (0.5 * ((m.cre[2 * p] @ m.ann[2 * p]) - (m.cre[2 * p + 1] @ m.ann[2 * p + 1])) for p in range(n)),
        sp.csr_matrix((m.dim, m.dim)),
    )
    return (Sm @ Sp + Sz @ Sz + Sz).tocsr()


cases = [
    ('H4 R=2.0', [('H', (0, 0, 2.0 * i)) for i in range(4)], 4, 4),
    ('H4 R=3.0', [('H', (0, 0, 3.0 * i)) for i in range(4)], 4, 4),
    ('N2 R=1.75', [('N', (0, 0, 0)), ('N', (0, 0, 1.75))], 6, 6),
    ('N2 R=2.40', [('N', (0, 0, 0)), ('N', (0, 0, 2.40))], 6, 6),
]
for label, atoms, ncas, ne in cases:
    h1, h2, ec, _, _, _ = active_integrals(atoms, '6-31g', ncas, ne)
    m = Model(h1, h2, ec, ne)
    S2 = s2_operator(m)
    idx = np.where(m.sector)[0]
    Hs = m.H[idx][:, idx].toarray()
    S2s = S2[idx][:, idx].toarray()
    e_all = np.linalg.eigvalsh(Hs)[0] + ec
    w, V = np.linalg.eigh(S2s)
    P0 = V[:, np.abs(w) < 1e-6]
    H0 = P0.T @ Hs @ P0
    e_singlet = np.linalg.eigvalsh(H0)[0] + ec
    print(
        f'{label}: E_min(all spins)={e_all:.6f}  E_min(S=0)={e_singlet:.6f}  '
        f'diff={(e_singlet - e_all) * 1e3:.3f} mHa',
        flush=True,
    )
