"""Self-checks: Hamiltonian vs pyscf CASCI, S^2 spectrum, analytic gradient vs finite differences."""

import numpy as np
import dressing as dr

atoms = [('H', (0, 0, 2.0 * i)) for i in range(4)]
h1, h2, ecore, e_casci = dr.active_integrals(atoms, '6-31g', 4, 4)
sp = dr.Space(4, 2)
H = sp.hamiltonian(h1, h2)
S2 = sp.s2_matrix()
w, v = np.linalg.eigh(H)
print(
    'E0 sector + ecore = %.10f   pyscf CASCI = %.10f   diff = %.2e'
    % (w[0] + ecore, e_casci, w[0] + ecore - e_casci)
)
print('[H, S2] norm = %.2e' % np.linalg.norm(H @ S2 - S2 @ H))
s2vals = sorted(set(np.round([v[:, k] @ S2 @ v[:, k] for k in range(len(w))], 6)))
print('S2 expectation values on eigenstates (should be 0, 2, 6):', s2vals[:6])

pairs = [(0, 2), (1, 3)]
blocks = [
    ('px', dr.block_px(sp, pairs)),
    ('rot_in', dr.block_rot(sp)),
    ('rotc_in', dr.block_rotc(sp)),
    ('jsr', dr.block_jsr(sp)),
    ('sc', dr.block_sc(sp, pairs)),
    ('hop', dr.block_hop(sp, pairs)),
    ('jsf', dr.block_jsf(sp)),
    ('rot', dr.block_rot(sp)),
    ('rotc', dr.block_rotc(sp)),
]
ans = dr.Ansatz('all', blocks)
rng = np.random.default_rng(3)
x = rng.normal(0, 0.4, ans.nparam)
C0 = sp.hf()
e, g = dr.energy_grad(x, ans.gens, C0, H)
gfd = np.zeros_like(g)
for k in range(len(x)):
    xp = x.copy()
    xp[k] += 1e-6
    xm = x.copy()
    xm[k] -= 1e-6
    gfd[k] = (dr.energy_grad(xp, ans.gens, C0, H)[0] - dr.energy_grad(xm, ans.gens, C0, H)[0]) / 2e-6
print(
    'nparam %d   max |grad - fd| = %.2e   norm check = %.2e'
    % (ans.nparam, np.abs(g - gfd).max(), abs(np.linalg.norm(dr.prepare(ans.gens, x, C0)) - 1))
)

# spin-free blocks must keep S^2 = 0; the spin-resolved Jastrow may not
for names in (['px', 'rot_in', 'rotc_in', 'sc', 'hop', 'jsf', 'rot', 'rotc'], ['px', 'rot_in', 'jsr', 'rot']):
    a = dr.Ansatz('t', [(n_, g_) for n_, g_ in blocks if n_ in names])
    C = dr.prepare(a.gens, rng.normal(0, 0.4, a.nparam), C0)
    print('%-60s <S2> = %.2e' % ('+'.join(names), dr.s2_value(S2, C)))

# SPA closed form check: E(theta) from the px block equals c|ii> + s|aa> product state energy
a = dr.Ansatz('spa', [('px', dr.block_px(sp, pairs))])
th = np.array([0.3, -0.7])
C = dr.prepare(a.gens, th, C0)
print(
    'SPA state: seniority>0 weight = %.2e, nonzero amplitudes = %d'
    % (dr.seniority_pos(C), int((np.abs(C) > 1e-12).sum()))
)
