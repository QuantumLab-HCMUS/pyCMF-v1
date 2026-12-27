"""
Dressing study for SPA: exact statevector prototype in the (N_alpha, N_beta) sector.

Every ansatz is a product of exponentials of fixed anti-Hermitian generators
applied to the Hartree-Fock determinant:

    |psi(x)> = exp(x_m G_m) ... exp(x_1 G_1) |HF>

so the energy gradient is analytic (one forward and one backward sweep).

State representation: C[I_alpha, I_beta], strings in ascending orbital order,
|I_a I_b> = prod_{p in I_a} a+_{p,alpha} prod_{q in I_b} a+_{q,beta} |0>.

Generator types
    OneBody   spin-summed one-body generator (orbital rotation, Givens)
    Diag      diagonal phase generator (Jastrow, i * D)
    General   dense generator on the full sector (pair exchange, spin-free doubles)

Blocks used to assemble the ansaetze
    px        pair exchange on the SPA pairs: exp(t (P+_a P_i - h.c.))  -> SPA state
    rot       real spin-summed Givens rotations (all p < q)
    rotc      imaginary Givens + orbital phases (makes the rotation complex unitary)
    hop       pair hopping between orbitals of different pairs (seniority zero)
    jsf       spin-free Jastrow  exp(i J_pq N_p N_q), plus on-site n_up n_dn
    jsr       spin-resolved Jastrow (same-spin and opposite-spin parameters)
    sc        inter-pair spin-free doubles E_{a_k i_k} E_{a_l i_l} and the exchange
              E_{a_l i_k} E_{a_k i_l}  (both minus h.c.): breaks seniority, keeps S^2
"""

import itertools
import numpy as np
import scipy.sparse as sps
from scipy.optimize import minimize
from pyscf import gto, scf, mcscf, ao2mo


# ----------------------------------------------------------------------------
# integrals
# ----------------------------------------------------------------------------
def active_integrals(atoms, basis, ncas, nelecas):
    mol = gto.M(atom=atoms, basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, ncas, nelecas)
    h1, ecore = mc.get_h1eff()
    h2 = ao2mo.restore(1, mc.get_h2eff(), ncas)
    e_casci = mc.kernel()[0]
    return np.asarray(h1), np.asarray(h2), float(ecore), float(e_casci)


# ----------------------------------------------------------------------------
# sector space and operators
# ----------------------------------------------------------------------------
class Space:
    def __init__(self, n, k):
        self.n, self.k = n, k
        self.strs = list(itertools.combinations(range(n), k))
        self.ds = len(self.strs)
        self.d = self.ds**2
        idx = {s: i for i, s in enumerate(self.strs)}
        E = np.zeros((n, n, self.ds, self.ds))
        for J, s in enumerate(self.strs):
            for pos, q in enumerate(s):
                rest = s[:pos] + s[pos + 1 :]
                for p in range(n):
                    if p in rest:
                        continue
                    sgn = (-1) ** pos * (-1) ** sum(1 for x in rest if x < p)
                    new = tuple(sorted(rest + (p,)))
                    E[p, q, idx[new], J] += sgn
        self.E = E  # E[p,q] = a+_p a_q in the string space of one spin
        self.occ = np.array([[1.0 if p in s else 0.0 for s in self.strs] for p in range(n)])
        eye = np.eye(self.ds)
        self.Eh = np.zeros((n, n, self.d, self.d))
        for p in range(n):
            for q in range(n):
                self.Eh[p, q] = np.kron(E[p, q], eye) + np.kron(eye, E[p, q])

    def hamiltonian(self, h1, h2):
        n, Eh = self.n, self.Eh
        hp = h1 - 0.5 * np.einsum('prrq->pq', h2)
        H = np.einsum('pq,pqij->ij', hp, Eh)
        for p in range(n):
            for q in range(n):
                W = np.einsum('rs,rsij->ij', h2[p, q], Eh)
                H += 0.5 * Eh[p, q] @ W
        return 0.5 * (H + H.T)

    def s2_matrix(self):
        # S^2 = S_z(S_z+1) + S_- S_+ ,  S_- S_+ = N_beta - sum_pq E^alpha_qp E^beta_pq   (S_z = 0)
        S2 = self.k * np.eye(self.d)
        for p in range(self.n):
            for q in range(self.n):
                S2 -= np.kron(self.E[q, p], self.E[p, q])
        return S2

    def hf(self):
        C = np.zeros((self.ds, self.ds), dtype=complex)
        C[0, 0] = 1.0
        return C


class OneBody:
    """exp(t (g x 1 + 1 x g)), g anti-Hermitian in the one-spin string space."""

    def __init__(self, g, label=''):
        self.g = np.asarray(g, dtype=complex)
        self.lam, self.V = np.linalg.eigh(-1j * self.g)
        self.label = label

    def matrix(self, t):
        return (self.V * np.exp(1j * t * self.lam)) @ self.V.conj().T

    def expo(self, t, C):
        R = self.matrix(t)
        return R @ C @ R.T

    def gen(self, C):
        return self.g @ C + C @ self.g.T


class Diag:
    """exp(i t D), D real diagonal given as an array with the shape of C."""

    def __init__(self, D, label=''):
        self.D = D
        self.label = label

    def expo(self, t, C):
        return np.exp(1j * t * self.D) * C

    def gen(self, C):
        return 1j * self.D * C


class General:
    """exp(t G), G anti-Hermitian d x d acting on vec(C)."""

    def __init__(self, G, label=''):
        self.G = np.asarray(G)
        self.lam, self.V = np.linalg.eigh(-1j * self.G)
        self.label = label

    def expo(self, t, C):
        v = self.V.conj().T @ C.reshape(-1)
        return (self.V @ (np.exp(1j * t * self.lam) * v)).reshape(C.shape)

    def gen(self, C):
        return (self.G @ C.reshape(-1)).reshape(C.shape)


# ----------------------------------------------------------------------------
# blocks
# ----------------------------------------------------------------------------
def pair_exchange(sp, a, i, label=None):
    E = sp.E
    G = np.kron(E[a, i], E[a, i]) - np.kron(E[i, a], E[i, a])
    return General(G, label or 'PX(%d<-%d)' % (a, i))


def block_px(sp, pairs):
    return [pair_exchange(sp, a, i) for (i, a) in pairs]


def block_rot(sp):
    n, E = sp.n, sp.E
    return [OneBody(E[p, q] - E[q, p], 'G(%d,%d)' % (p, q)) for p in range(n) for q in range(p + 1, n)]


def block_rotc(sp):
    n, E = sp.n, sp.E
    gens = [
        OneBody(1j * (E[p, q] + E[q, p]), 'Gi(%d,%d)' % (p, q)) for p in range(n) for q in range(p + 1, n)
    ]
    gens += [OneBody(1j * E[p, p], 'ph(%d)' % p) for p in range(n)]
    return gens


def block_hop(sp, pairs):
    n = sp.n
    same = {frozenset(pr) for pr in pairs}
    gens = []
    for p in range(n):
        for q in range(p + 1, n):
            if frozenset((p, q)) in same:
                continue
            gens.append(pair_exchange(sp, p, q, 'HOP(%d,%d)' % (p, q)))
    return gens


def block_jsf(sp):
    n, occ = sp.n, sp.occ
    N = occ[:, :, None] + occ[:, None, :]  # N[p, Ia, Ib]
    gens = [Diag(N[p] * N[q], 'Jsf(%d,%d)' % (p, q)) for p in range(n) for q in range(p + 1, n)]
    gens += [Diag(occ[p][:, None] * occ[p][None, :], 'Jon(%d)' % p) for p in range(n)]
    return gens


def block_jsr(sp):
    n, occ = sp.n, sp.occ
    gens = []
    for p in range(n):
        for q in range(p + 1, n):
            same = (occ[p] * occ[q])[:, None] + (occ[p] * occ[q])[None, :]
            opp = occ[p][:, None] * occ[q][None, :] + occ[q][:, None] * occ[p][None, :]
            gens.append(Diag(same + 0 * opp, 'Jss(%d,%d)' % (p, q)))
            gens.append(Diag(opp, 'Jos(%d,%d)' % (p, q)))
    gens += [Diag(occ[p][:, None] * occ[p][None, :], 'Jon(%d)' % p) for p in range(n)]
    return gens


def spin_free_double(sp, p, q, r, s, label=None):
    T = sp.Eh[p, q] @ sp.Eh[r, s]
    return General(T - T.T, label or 'D(%d%d|%d%d)' % (p, q, r, s))


def block_sc(sp, pairs):
    gens = []
    for k in range(len(pairs)):
        for l in range(k + 1, len(pairs)):
            ik, ak = pairs[k]
            il, al = pairs[l]
            gens.append(spin_free_double(sp, ak, ik, al, il, 'SCd(%d,%d)' % (k, l)))
            gens.append(spin_free_double(sp, al, ik, ak, il, 'SCx(%d,%d)' % (k, l)))
    return gens


# ----------------------------------------------------------------------------
# energy, gradient, optimisation
# ----------------------------------------------------------------------------
def prepare(gens, x, C0):
    C = C0
    for t, g in zip(x, gens):
        C = g.expo(t, C)
    return C


def energy_grad(x, gens, C0, H):
    states = [C0]
    C = C0
    for t, g in zip(x, gens):
        C = g.expo(t, C)
        states.append(C)
    HC = (H @ C.reshape(-1)).reshape(C.shape)
    e = float(np.real(np.vdot(C, HC)))
    grad = np.zeros(len(gens))
    phi = HC
    for k in range(len(gens) - 1, -1, -1):
        grad[k] = 2.0 * np.real(np.vdot(phi, gens[k].gen(states[k + 1])))
        phi = gens[k].expo(-x[k], phi)
    return e, grad


class Ansatz:
    def __init__(self, name, blocks):
        """blocks: list of (block_name, [generators])."""
        self.name = name
        self.blocks = blocks
        self.gens = [g for _, gs in blocks for g in gs]
        self.slices = {}
        o = 0
        for bname, gs in blocks:
            self.slices[bname] = slice(o, o + len(gs))
            o += len(gs)
        self.nparam = o

    def embed(self, warm):
        x = np.zeros(self.nparam)
        for bname, vals in (warm or {}).items():
            if bname in self.slices:
                x[self.slices[bname]] = vals
        return x

    def split(self, x):
        return {b: np.array(x[s]) for b, s in self.slices.items()}


def optimise(ans, C0, H, warm=None, n_starts=8, seed=0, scales=(0.05, 0.2, 0.5), verbose=False):
    rng = np.random.default_rng(seed)
    x_warm = ans.embed(warm)
    new_mask = np.ones(ans.nparam, dtype=bool)
    for bname in warm or {}:
        if bname in ans.slices:
            new_mask[ans.slices[bname]] = False
    starts = [x_warm.copy()]
    for k in range(1, n_starts):
        x = x_warm.copy()
        sc = scales[(k - 1) % len(scales)]
        if new_mask.any() and k % 4 != 0:
            x[new_mask] += rng.normal(0.0, sc, int(new_mask.sum()))
        else:
            x += rng.normal(0.0, sc, ans.nparam)
        starts.append(x)
    best = None
    for x0 in starts:
        res = minimize(
            energy_grad,
            x0,
            args=(ans.gens, C0, H),
            jac=True,
            method='BFGS',
            options={'gtol': 1e-7, 'maxiter': 3000},
        )
        if verbose:
            print('     start -> %.8f  (nit %d)' % (res.fun, res.nit), flush=True)
        if best is None or res.fun < best.fun - 1e-12:
            best = res
    return best.fun, best.x


# ----------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------
def s2_value(S2, C):
    v = C.reshape(-1)
    return float(np.real(np.vdot(v, S2 @ v)))


def seniority_pos(C):
    """Weight outside seniority zero in the orbital basis in which C is written."""
    return float(1.0 - np.sum(np.abs(np.diag(C)) ** 2))


def rot_matrix(gens, x, ds):
    R = np.eye(ds, dtype=complex)
    for t, g in zip(x, gens):
        R = g.matrix(t) @ R
    return R


def oo_doci(sp, H, rot_gens, starts):
    """Seniority-zero CI with (real) orbital optimisation: ceiling of any seniority-zero dressing."""
    ds, d = sp.ds, sp.d

    def f(x):
        R = rot_matrix(rot_gens, x, ds).real
        M = np.einsum('ai,bi->abi', R, R).reshape(d, ds)
        return float(np.linalg.eigvalsh(M.T @ H @ M)[0])

    best = None
    for x0 in starts:
        res = minimize(f, x0, method='BFGS', options={'gtol': 1e-7, 'maxiter': 2000})
        if best is None or res.fun < best:
            best = res.fun
    return best


# ----------------------------------------------------------------------------
# ADAPT with a spin-free generalised singles and doubles pool
# ----------------------------------------------------------------------------
def build_pool(sp):
    n = sp.n
    pool = []
    for p in range(n):
        for q in range(p + 1, n):
            pool.append(('S(%d,%d)' % (p, q), 'one', sp.E[p, q] - sp.E[q, p]))
    rng = np.random.default_rng(7)
    v = rng.normal(size=sp.d)
    fps = []
    ordered = [(p, q) for p in range(n) for q in range(n)]
    for a, (p, q) in enumerate(ordered):
        for r, s in ordered[a:]:
            if p == q and r == s:
                continue
            T = sp.Eh[p, q] @ sp.Eh[r, s]
            G = T - T.T
            if np.abs(G).max() < 1e-12:
                continue
            fp = G @ v
            fp = fp / np.linalg.norm(fp)
            if any(abs(abs(fp @ f) - 1.0) < 1e-9 for f in fps):
                continue
            fps.append(fp)
            pool.append(('D(%d%d|%d%d)' % (p, q, r, s), 'gen', sps.csr_matrix(G)))
    return pool


def pool_apply(sp, item, C):
    _, kind, data = item
    if kind == 'one':
        return data @ C + C @ data.T
    return (data @ C.reshape(-1)).reshape(C.shape)


def adapt(sp, H, C0, pool, e_fci, max_ops=60, tol=1e-5, verbose=False):
    gens, x, errs, labels = [], np.zeros(0), [], []
    cache = {}
    while True:
        if len(gens):
            res = minimize(
                energy_grad,
                x,
                args=(gens, C0, H),
                jac=True,
                method='BFGS',
                options={'gtol': 1e-8, 'maxiter': 2000},
            )
            x = res.x
        C = prepare(gens, x, C0)
        HC = (H @ C.reshape(-1)).reshape(C.shape)
        e = float(np.real(np.vdot(C, HC)))
        errs.append(e - e_fci)
        if verbose:
            print('     adapt %2d ops  err %.4f mHa' % (len(gens), errs[-1] * 1e3), flush=True)
        if errs[-1] < tol or len(gens) >= max_ops:
            break
        grads = np.array([2.0 * np.real(np.vdot(HC, pool_apply(sp, it, C))) for it in pool])
        k = int(np.argmax(np.abs(grads)))
        if abs(grads[k]) < 1e-7:
            break
        label, kind, data = pool[k]
        if k not in cache:
            cache[k] = OneBody(data, label) if kind == 'one' else General(data.toarray(), label)
        gens.append(cache[k])
        labels.append(label)
        x = np.append(x, 0.0)
    return errs, labels
