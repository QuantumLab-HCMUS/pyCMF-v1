"""
Matrix-free version of the dressing simulator, for sectors too large for dense operators.

State: C[I_alpha, I_beta] with PySCF string ordering (pyscf.fci.cistring), so that C is a
PySCF FCI vector and the Hamiltonian is applied with direct_spin1.contract_2e.
Generators have the same interface as in dressing.py (expo(t, C), gen(C)), so
dressing.energy_grad, dressing.Ansatz and dressing.optimise are reused unchanged.

    Givens(p, q)    exp(t (E_pq - E_qp)), spin-summed          (real orbital rotation)
    GivensI(p, q)   exp(i t (E_pq + E_qp)), spin-summed        (imaginary part of a complex rotation)
    Phase(p)        exp(i t E_pp)
    JDiag           exp(i t D), D a product of number operators (Jastrow)
    PairX(a, i)     exp(t (P+_a P_i - h.c.))                    (SPA pair rotation)
"""

import numpy as np
from pyscf import ao2mo
from pyscf.fci import cistring, direct_spin1, selected_ci, addons


class FSpace:
    def __init__(self, n, k):
        self.n, self.k = n, k
        self.strs = np.asarray(cistring.make_strings(range(n), k), dtype=np.int64)
        self.ds = len(self.strs)
        self.d = self.ds**2
        self.occ = np.array([[(int(s) >> p) & 1 for s in self.strs] for p in range(n)], dtype=float)
        link = cistring.gen_linkstr_index(range(n), k)  # rows: (cre, des, address, sign)
        tmp = {}
        for J in range(self.ds):
            for a, i, addr, sgn in link[J]:
                if a != i:
                    tmp.setdefault((int(a), int(i)), []).append((J, int(addr), int(sgn)))
        self.hop = {}
        for key, v in tmp.items():
            v = np.array(v)
            self.hop[key] = (v[:, 0].copy(), v[:, 1].copy(), v[:, 2].astype(float))

    def hf(self):
        C = np.zeros((self.ds, self.ds), dtype=complex)
        C[0, 0] = 1.0
        return C


class Givens:
    def __init__(self, sp, p, q, label=''):
        self.src, self.dst, self.sgn = sp.hop[(p, q)]
        self.p, self.q = p, q
        self.label = label or 'G(%d,%d)' % (p, q)

    def expo(self, t, C):
        c, s = np.cos(t), np.sin(t)
        src, dst, sg = self.src, self.dst, self.sgn
        C = C.copy()
        A, B = C[src, :], C[dst, :]
        C[dst, :], C[src, :] = c * B + s * sg[:, None] * A, c * A - s * sg[:, None] * B
        A, B = C[:, src], C[:, dst]
        C[:, dst], C[:, src] = c * B + s * sg[None, :] * A, c * A - s * sg[None, :] * B
        return C

    def gen(self, C):
        src, dst, sg = self.src, self.dst, self.sgn
        out = np.zeros_like(C)
        out[dst, :] += sg[:, None] * C[src, :]
        out[src, :] -= sg[:, None] * C[dst, :]
        out[:, dst] += sg[None, :] * C[:, src]
        out[:, src] -= sg[None, :] * C[:, dst]
        return out


class GivensI:
    def __init__(self, sp, p, q, label=''):
        self.src, self.dst, self.sgn = sp.hop[(p, q)]
        self.label = label or 'Gi(%d,%d)' % (p, q)

    def expo(self, t, C):
        c, s = np.cos(t), 1j * np.sin(t)
        src, dst, sg = self.src, self.dst, self.sgn
        C = C.copy()
        A, B = C[src, :], C[dst, :]
        C[dst, :], C[src, :] = c * B + s * sg[:, None] * A, c * A + s * sg[:, None] * B
        A, B = C[:, src], C[:, dst]
        C[:, dst], C[:, src] = c * B + s * sg[None, :] * A, c * A + s * sg[None, :] * B
        return C

    def gen(self, C):
        src, dst, sg = self.src, self.dst, self.sgn
        out = np.zeros_like(C)
        out[dst, :] += 1j * sg[:, None] * C[src, :]
        out[src, :] += 1j * sg[:, None] * C[dst, :]
        out[:, dst] += 1j * sg[None, :] * C[:, src]
        out[:, src] += 1j * sg[None, :] * C[:, dst]
        return out


class JDiag:
    def __init__(self, D, label=''):
        self.D = D
        self.label = label

    def expo(self, t, C):
        return np.exp(1j * t * self.D) * C

    def gen(self, C):
        return 1j * self.D * C


class PairX:
    def __init__(self, sp, a, i, label=''):
        src, dst, sg = sp.hop[(a, i)]
        self.ss, self.dd = np.ix_(src, src), np.ix_(dst, dst)
        self.S = sg[:, None] * sg[None, :]
        self.label = label or 'PX(%d<-%d)' % (a, i)

    def expo(self, t, C):
        c, s = np.cos(t), np.sin(t)
        C = C.copy()
        A, B = C[self.ss], C[self.dd]
        C[self.dd], C[self.ss] = c * B + s * self.S * A, c * A - s * self.S * B
        return C

    def gen(self, C):
        out = np.zeros_like(C)
        out[self.dd] = self.S * C[self.ss]
        out[self.ss] = -self.S * C[self.dd]
        return out


# ---------------------------------------------------------------------------- blocks
def block_px(sp, pairs):
    return [PairX(sp, a, i) for (i, a) in pairs]


def block_rot(sp):
    return [Givens(sp, p, q) for p in range(sp.n) for q in range(p + 1, sp.n)]


def block_rotc(sp):
    n, occ = sp.n, sp.occ
    gens = [GivensI(sp, p, q) for p in range(n) for q in range(p + 1, n)]
    gens += [JDiag(occ[p][:, None] + occ[p][None, :], 'ph(%d)' % p) for p in range(n)]
    return gens


def block_j(sp, pairs_pq):
    """Spin-free Jastrow: N_p N_q for the listed (p, q), plus on-site n_up n_dn for every orbital."""
    n, occ = sp.n, sp.occ
    N = occ[:, :, None] + occ[:, None, :]
    gens = [JDiag(N[p] * N[q], 'Jsf(%d,%d)' % (p, q)) for p, q in pairs_pq]
    gens += [JDiag(occ[p][:, None] * occ[p][None, :], 'Jon(%d)' % p) for p in range(n)]
    return gens


def block_j_full(sp):
    return block_j(sp, [(p, q) for p in range(sp.n) for q in range(p + 1, sp.n)])


def block_j_local(sp):
    return block_j(sp, [(p, p + 1) for p in range(sp.n - 1)])


# ---------------------------------------------------------------------------- Hamiltonian
class Hop:
    """H @ vec through direct_spin1.contract_2e (complex vectors: real and imaginary parts)."""

    def __init__(self, h1, h2, n, nelec):
        self.n, self.nelec = n, nelec
        self.h1, self.h2 = np.asarray(h1), np.asarray(h2)
        self.h2e = direct_spin1.absorb_h1e(self.h1, ao2mo.restore(1, self.h2, n), n, nelec, 0.5)
        self.ds = cistring.num_strings(n, nelec[0])

    def __matmul__(self, v):
        C = np.asarray(v).reshape(self.ds, self.ds)
        out = direct_spin1.contract_2e(self.h2e, np.ascontiguousarray(C.real), self.n, self.nelec).astype(
            complex
        )
        if np.iscomplexobj(C):
            out += 1j * direct_spin1.contract_2e(self.h2e, np.ascontiguousarray(C.imag), self.n, self.nelec)
        return out.reshape(-1)


def fci_singlet(h1, h2, n, nelec):
    solver = addons.fix_spin_(direct_spin1.FCI(), shift=0.5, ss=0)
    solver.conv_tol = 1e-11
    e, c = solver.kernel(h1, ao2mo.restore(1, h2, n), n, nelec)
    return float(e), np.asarray(c)


def s2_value(sp, C):
    """<S^2> for S_z = 0:  N_beta - sum_pq <E^alpha_qp E^beta_pq>."""
    val = sp.k * np.real(np.vdot(C, C))
    for p in range(sp.n):
        val -= np.real(np.vdot(C, sp.occ[p][:, None] * sp.occ[p][None, :] * C))
    for (q, p), (src, dst, sg) in sp.hop.items():  # E_qp on alpha, E_pq on beta
        src2, dst2, sg2 = sp.hop[(p, q)]
        T = np.zeros_like(C)
        T[np.ix_(dst, dst2)] = sg[:, None] * sg2[None, :] * C[np.ix_(src, src2)]
        val -= np.real(np.vdot(C, T))
    return float(val)


# ---------------------------------------------------------------------------- orbital rotation
def orbital_matrix(n, x):
    """One-particle matrix U of the real Givens sequence block_rot with angles x (applied in order):
    R a+_q R^-1 = sum_p U[p, q] a+_p."""
    U = np.eye(n)
    k = 0
    for p in range(n):
        for q in range(p + 1, n):
            c, s = np.cos(x[k]), np.sin(x[k])
            G = np.eye(n)
            G[q, q] = c
            G[p, p] = c
            G[p, q] = s
            G[q, p] = -s
            U = G @ U
            k += 1
    return U


def rotate_integrals(h1, h2, U):
    """Integrals of R^-1 H R, i.e. H expressed in the orbitals a'+_q = sum_p U[p, q] a+_p."""
    h1r = U.T @ h1 @ U
    h2r = np.einsum('pqrs,pa,qb,rc,sd->abcd', h2, U, U, U, U, optimize=True)
    return h1r, h2r


# ---------------------------------------------------------------------------- SQD
def solve_fixed(h1, h2, n, nelec, strs):
    """Ground-state energy in the determinant space strs x strs (same solver as qiskit-addon-sqd)."""
    strs = np.sort(np.asarray(strs, dtype=np.int64))
    myci = selected_ci.SelectedCI()
    myci.conv_tol = 1e-9
    myci.max_cycle = 200
    e, _ = selected_ci.kernel_fixed_space(myci, h1, ao2mo.restore(8, h2, n), n, nelec, (strs, strs))
    return float(e)


def sample_strings(sp, C, shots, rng):
    P = np.abs(C.reshape(-1)) ** 2
    P /= P.sum()
    idx = rng.choice(sp.d, size=shots, p=P)
    ia, ib = np.divmod(idx, sp.ds)
    return np.unique(np.concatenate([sp.strs[ia], sp.strs[ib]]))


def sqd_curve(sp, C, h1, h2, nelec, shots_list, n_rep, seed, e_ref):
    """Noiseless closed-shell SQD: sample, take the union U of alpha and beta strings,
    diagonalise in U x U."""
    rng = np.random.default_rng(seed)
    cache, out = {}, []
    for M in shots_list:
        rows = []
        for _ in range(n_rep):
            U = sample_strings(sp, C, M, rng)
            key = U.tobytes()
            if key not in cache:
                cache[key] = solve_fixed(h1, h2, sp.n, nelec, U) if len(U) > 1 else np.nan
            rows.append((len(U), (cache[key] - e_ref) * 1e3))
        rows = np.array(rows)
        out.append(
            dict(
                shots=int(M),
                nstr=float(rows[:, 0].mean()),
                err_mHa=float(np.nanmean(rows[:, 1])),
                err_std=float(np.nanstd(rows[:, 1])),
            )
        )
    return out


def oracle_curve(sp, Cfci, h1, h2, nelec, sizes, e_ref):
    """Best strings by marginal weight of the exact ground state in this orbital basis."""
    w = (np.abs(Cfci) ** 2).sum(1) + (np.abs(Cfci) ** 2).sum(0)
    order = np.argsort(-w)
    out = []
    for m in sizes:
        m = int(min(m, sp.ds))
        e = solve_fixed(h1, h2, sp.n, nelec, sp.strs[order[:m]])
        out.append(dict(nstr=m, err_mHa=(e - e_ref) * 1e3))
    return out
