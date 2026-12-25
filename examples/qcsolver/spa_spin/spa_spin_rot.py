"""
Classical feasibility test: SPA followed by a spin-dependent generalized
orbital rotation (SPA + per-spin GS), beyond the seniority-zero space.

Ansatz (exact statevector, Jordan-Wigner, number-conserving sector):
    |psi(theta, Ka, Kb)> = exp(G(Ka, Kb)) |SPA(theta)>
    G = sum_s sum_pq K^s_pq a^+_{p s} a_{q s},   K^s real antisymmetric.

Spin-summed K^a = K^b reproduces an orbital rotation of the SPA pairs
(the SPA-OO family, Omega = 0 in the rotated orbitals).
Spin-dependent K^a != K^b is the extension tested here: it can create
configurations with singly occupied orbitals (Omega > 0).

Diagnostics: E - E_FCI (mHa) in the same active space, and the weight of
Omega > 0 configurations in |psi>.
"""

import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import minimize
from pyscf import gto, scf, mcscf, ao2mo

rng_seed = 1


def popcount_array(x):
    return np.array([bin(int(v)).count('1') for v in x], dtype=np.int64)


def build_jw(M):
    dim = 1 << M
    xs = np.arange(dim)
    ann = []
    for m in range(M):
        mask = ((xs >> m) & 1) == 1
        src = xs[mask]
        dst = src ^ (1 << m)
        sign = (-1.0) ** popcount_array(src & ((1 << m) - 1))
        ann.append(sp.csr_matrix((sign, (dst, src)), shape=(dim, dim)))
    cre = [a.T.tocsr() for a in ann]
    return ann, cre


def active_integrals(atoms, basis, ncas, nelecas):
    mol = gto.M(atom=atoms, basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, ncas, nelecas)
    h1, ecore = mc.get_h1eff()
    h2 = ao2mo.restore(1, mc.get_h2eff(), ncas)
    e_casci = mc.kernel()[0]
    mo = mf.mo_coeff[:, mc.ncore : mc.ncore + ncas]
    return np.asarray(h1), np.asarray(h2), float(ecore), float(e_casci), mo, mc.ncore


class Model:
    def __init__(self, h1, h2, ecore, nelecas):
        self.n = h1.shape[0]
        self.nelec = nelecas // 2
        self.M = 2 * self.n
        self.dim = 1 << self.M
        self.ecore = ecore
        ann, cre = build_jw(self.M)
        self.ann, self.cre = ann, cre
        n = self.n
        # A[s][p][q] = a^+_{p s} a_{q s}
        self.A = [[[None] * n for _ in range(n)] for _ in range(2)]
        for s in range(2):
            for p in range(n):
                for q in range(n):
                    self.A[s][p][q] = (cre[2 * p + s] @ ann[2 * q + s]).tocsr()
        # Hamiltonian
        H = sp.csr_matrix((self.dim, self.dim))
        for s in range(2):
            for p in range(n):
                for q in range(n):
                    if h1[p, q] != 0.0:
                        H = H + h1[p, q] * self.A[s][p][q]
        H2 = sp.csr_matrix((self.dim, self.dim))
        for s in range(2):
            for t in range(2):
                for p in range(n):
                    for q in range(n):
                        for r in range(n):
                            for ss in range(n):
                                g = h2[p, q, r, ss]
                                if abs(g) < 1e-14:
                                    continue
                                term = self.A[s][p][q] @ self.A[t][r][ss]
                                if s == t and q == r:
                                    term = term - self.A[s][p][ss]
                                H2 = H2 + 0.5 * g * term
        self.H = (H + H2).tocsr()
        # Omega > 0 mask: a determinant is in Omega = 0 if every spatial orbital
        # is doubly occupied or empty.
        xs = np.arange(self.dim)
        ok = np.ones(self.dim, dtype=bool)
        for p in range(n):
            b0 = (xs >> (2 * p)) & 1
            b1 = (xs >> (2 * p + 1)) & 1
            ok &= b0 == b1
        self.omega0 = ok
        # particle-number sector
        pc = popcount_array(xs)
        self.sector = pc == 2 * self.nelec
        self.vac = 0

    def pair_op(self, p):
        return self.cre[2 * p] @ self.cre[2 * p + 1]

    def spa_state(self, pairs, theta):
        psi = np.zeros(self.dim)
        psi[self.vac] = 1.0
        for (i, a), t in zip(pairs, theta):
            c, s = np.cos(t / 2), np.sin(t / 2)
            psi = c * (self.pair_op(i) @ psi) + s * (self.pair_op(a) @ psi)
        return psi

    def rotation_generator(self, Ka, Kb):
        G = sp.csr_matrix((self.dim, self.dim))
        n = self.n
        for s, K in enumerate((Ka, Kb)):
            for p in range(n):
                for q in range(n):
                    if K[p, q] != 0.0:
                        G = G + K[p, q] * self.A[s][p][q]
        return G.tocsr()

    def energy(self, pairs, theta, Ka, Kb):
        psi = self.spa_state(pairs, theta)
        if np.any(Ka) or np.any(Kb):
            G = self.rotation_generator(Ka, Kb)
            psi = expm_multiply(G, psi)
        nrm = np.linalg.norm(psi)
        psi = psi / nrm
        return float(psi @ (self.H @ psi)) + self.ecore, psi

    def fci(self):
        idx = np.where(self.sector)[0]
        Hs = self.H[idx][:, idx].toarray()
        w = np.linalg.eigvalsh(Hs)
        return float(w[0]) + self.ecore


def antisym_from_params(x, n):
    K = np.zeros((n, n))
    iu = np.triu_indices(n, 1)
    K[iu] = x
    return K - K.T


def run_ansatz(model, pairs, kind, n_starts=4, scale=0.3, seed=rng_seed, theta0=None):
    n = model.n
    npair = len(pairs)
    nk = n * (n - 1) // 2
    rng = np.random.default_rng(seed)

    def unpack(x):
        theta = x[:npair]
        if kind == 'theta':
            Ka = np.zeros((n, n))
            Kb = np.zeros((n, n))
        elif kind == 'spin_summed':
            Ka = antisym_from_params(x[npair : npair + nk], n)
            Kb = Ka
        else:  # 'spin_dependent'
            Ka = antisym_from_params(x[npair : npair + nk], n)
            Kb = antisym_from_params(x[npair + nk : npair + 2 * nk], n)
        return theta, Ka, Kb

    def f(x):
        theta, Ka, Kb = unpack(x)
        return model.energy(pairs, theta, Ka, Kb)[0]

    if kind == 'theta':
        nparam = npair
    elif kind == 'spin_summed':
        nparam = npair + nk
    else:
        nparam = npair + 2 * nk

    best = None
    th = np.zeros(npair) if theta0 is None else np.asarray(theta0, float)
    starts = []
    for k in range(n_starts):
        x = np.zeros(nparam)
        x[:npair] = th
        if k > 0 and kind != 'theta':
            x[npair:] = rng.normal(0.0, scale, nparam - npair)
        if kind == 'theta' and k > 0:
            x[:npair] = th + rng.normal(0.0, scale, npair)
        starts.append(x)
    for x0 in starts:
        res = minimize(f, x0, method='BFGS', options={'gtol': 1e-7, 'maxiter': 500})
        if best is None or res.fun < best.fun:
            best = res
    theta, Ka, Kb = unpack(best.x)
    e, psi = model.energy(pairs, theta, Ka, Kb)
    w_omega0 = float(np.sum(np.abs(psi[model.omega0]) ** 2))
    return dict(E=e, theta=theta, Ka=Ka, Kb=Kb, omega_pos=1.0 - w_omega0)


def best_pairing(model, mo_occ_idx, mo_vir_idx):
    import itertools

    best = None
    for perm in itertools.permutations(mo_vir_idx, len(mo_occ_idx)):
        pairs = list(zip(mo_occ_idx, perm))
        r = run_ansatz(model, pairs, 'theta', n_starts=3)
        if best is None or r['E'] < best[1]['E']:
            best = (pairs, r)
    return best


def study(label, atoms, basis, ncas, nelecas):
    h1, h2, ecore, e_casci, mo, ncore = active_integrals(atoms, basis, ncas, nelecas)
    model = Model(h1, h2, ecore, nelecas)
    e_fci = model.fci()
    nocc = nelecas // 2
    occ = list(range(nocc))
    vir = list(range(nocc, ncas))
    pairs, r_theta = best_pairing(model, occ, vir)
    th0 = r_theta['theta']
    r_ss = run_ansatz(model, pairs, 'spin_summed', n_starts=4, theta0=th0)
    r_sd = run_ansatz(model, pairs, 'spin_dependent', n_starts=4, theta0=th0)
    out = []
    out.append((label, 'FCI (CAS, N=%d)' % nelecas, e_fci, 0.0, 0.0))
    out.append((label, 'SPA (theta, RHF orbitals)', r_theta['E'], (r_theta['E'] - e_fci) * 1e3, 0.0))
    out.append((label, 'SPA + spin-summed rot.', r_ss['E'], (r_ss['E'] - e_fci) * 1e3, r_ss['omega_pos']))
    out.append((label, 'SPA + spin-dependent rot.', r_sd['E'], (r_sd['E'] - e_fci) * 1e3, r_sd['omega_pos']))
    return out, pairs


if __name__ == '__main__':
    cases = []
    for R in (1.0, 2.0, 3.0):
        atoms = [('H', (0, 0, R * i)) for i in range(4)]
        cases.append(('H4 R=%.1f' % R, atoms, '6-31g', 4, 4))
    for R in (1.10, 1.75, 2.40):
        atoms = [('N', (0, 0, 0)), ('N', (0, 0, R))]
        cases.append(('N2 R=%.2f' % R, atoms, '6-31g', 6, 6))
    print('%-12s %-28s %14s %12s %10s' % ('system', 'ansatz', 'E (Ha)', 'E-FCI mHa', 'Omega>0'))
    for label, atoms, basis, ncas, nelecas in cases:
        rows, pairs = study(label, atoms, basis, ncas, nelecas)
        for lab, name, e, err, om in rows:
            print('%-12s %-28s %14.6f %12.3f %10.3f' % (lab, name, e, err, om))
        sys.stdout.flush()
