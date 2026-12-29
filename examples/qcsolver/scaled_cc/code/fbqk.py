"""
FB-QK: Feedback-based Quantum Krylov -- statevector reference implementation.

Everything is simulated exactly in the fixed-(N_alpha, N_beta) determinant space,
which is the symmetry sector of the Jordan-Wigner qubit space that all operators
used here (H, number/Sz-conserving drivers) leave invariant.  Sampling a
determinant = measuring a bitstring in the computational basis (JW occupation).

Conventions
  spin orbitals: 0..n-1 = alpha, n..2n-1 = beta  (JW order)
  determinant  : integer bitstring  alpha_bits | (beta_bits << n)
  drivers      : G_m = i K_m, K_m = tau_m - tau_m^dagger (real antisymmetric)
  layer        : phi_{k} = exp(-i dt sum_m beta_m G_m) exp(-i H dt) phi_{k-1}
                 (= exp(dt sum_m beta_m K_m) exp(-i H dt) phi_{k-1})
  feedback     : A_m = i <[G_m, H]> = -2 Im <G_m phi | H phi>
                 Lyapunov : beta = -w A
                 ITE      : beta = -w (S + lam I)^{-1} A,
                            S_mn = Re<G_m G_n> - <G_m><G_n>   (covariance metric)
"""
import itertools
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from pyscf import gto, scf, ao2mo, fci, mcscf


# ----------------------------------------------------------------------------
# Molecule / integrals
# ----------------------------------------------------------------------------
def molecule(atom, basis="sto-3g", ncore=0, nact=None, charge=0, spin=0, mo=None):
    mol = gto.M(atom=atom, basis=basis, charge=charge, spin=spin, verbose=0)
    mf = scf.RHF(mol).run()
    nmo = mf.mo_coeff.shape[1]
    nact = nmo - ncore if nact is None else nact
    nelec_act = mol.nelectron - 2 * ncore
    mc = mcscf.CASCI(mf, nact, nelec_act)
    if mo is not None:
        mc.mo_coeff = mo
    h1, ecore = mc.get_h1eff()
    eri = ao2mo.restore(1, mc.get_h2eff(), nact)
    efci = fci.direct_spin1.kernel(h1, eri, nact, nelec_act, ecore=ecore)[0]
    return dict(mol=mol, mf=mf, h1=h1, eri=eri, ecore=ecore, n=nact,
                na=nelec_act // 2, nb=nelec_act // 2, ehf=mf.e_tot, efci=efci)


# ----------------------------------------------------------------------------
# Determinant space and second-quantized operators
# ----------------------------------------------------------------------------
class Space:
    def __init__(self, n, na, nb):
        self.n, self.na, self.nb = n, na, nb
        astr = [sum(1 << i for i in c) for c in itertools.combinations(range(n), na)]
        bstr = [sum(1 << i for i in c) for c in itertools.combinations(range(n), nb)]
        self.astr, self.bstr = np.array(astr, np.int64), np.array(bstr, np.int64)
        dets = (self.astr[:, None] | (self.bstr[None, :] << n)).ravel()
        self.dets = dets
        self.order = np.argsort(dets)
        self.sorted = dets[self.order]
        self.dim = dets.size
        hf = (1 << na) - 1 | (((1 << nb) - 1) << n)
        self.hf = int(self.index(np.array([hf]))[0])

    def index(self, d):
        pos = np.searchsorted(self.sorted, d)
        return self.order[pos]

    def op(self, seq):
        """Sparse matrix of a product of ladder ops. seq = [(p, dag), ...] applied
        right-to-left as written (last element acts first)."""
        d = self.dets.copy()
        sign = np.ones(self.dim)
        ok = np.ones(self.dim, bool)
        for p, dag in reversed(seq):
            occ = (d >> p) & 1
            ok &= (occ == 0) if dag else (occ == 1)
            below = np.bitwise_count(d & ((1 << p) - 1)).astype(np.int64)
            sign *= 1 - 2 * (below & 1)
            d = d ^ (1 << p)
        cols = np.nonzero(ok)[0]
        rows = self.index(d[cols])
        return sp.csr_matrix((sign[cols], (rows, cols)), shape=(self.dim, self.dim))

    def E(self, p, q):
        n = self.n
        return self.op([(p, 1), (q, 0)]) + self.op([(p + n, 1), (q + n, 0)])

    def hamiltonian(self, h1, eri, ecore):
        n = self.n
        hp = h1 - 0.5 * np.einsum("prrq->pq", eri)
        Es = [[self.E(p, q) for q in range(n)] for p in range(n)]
        H = sp.csr_matrix((self.dim, self.dim))
        for p in range(n):
            for q in range(n):
                W = hp[p, q] * sp.identity(self.dim, format="csr")
                for r in range(n):
                    for s in range(n):
                        if abs(eri[p, q, r, s]) > 1e-12:
                            W = W + 0.5 * eri[p, q, r, s] * Es[r][s]
                H = H + Es[p][q] @ W
        H = H.toarray()
        H = 0.5 * (H + H.T) + ecore * np.eye(self.dim)
        self._E = Es
        return H

    def s2(self):
        n = self.n
        smsp = sp.csr_matrix((self.dim, self.dim))
        for p in range(n):
            for q in range(n):
                smsp = smsp + self.op([(p + n, 1), (p, 0), (q, 1), (q + n, 0)])
        sz = 0.5 * (self.na - self.nb)
        return smsp + (sz * sz + sz) * sp.identity(self.dim)


def driver_pool(space, kind="singlet", nocc=None):
    """Excitation generators K = tau - tau^dagger (real antisymmetric).
    kind='singlet' : spin-adapted  E_ai - E_ia  and  E_ai E_bj - h.c.  (commute with S^2)
    kind='spinorb' : Sz-conserving spin-orbital singles/doubles (UCCSD-like)."""
    n = space.n
    nocc = space.na if nocc is None else nocc
    occ, vir = range(nocc), range(nocc, n)
    pool, labels, taus = [], [], []
    if kind == "singlet":
        E = getattr(space, "_E", None) or [[space.E(p, q) for q in range(n)] for p in range(n)]
        singles = [(a, i) for i in occ for a in vir]
        for a, i in singles:
            pool.append((E[a][i] - E[i][a]).tocsr()); labels.append(("S", a, i)); taus.append(E[a][i].tocsr())
        for x, (a, i) in enumerate(singles):
            for (b, j) in singles[x:]:
                t = E[a][i] @ E[b][j]
                K = (t - t.T).tocsr(); K.eliminate_zeros()
                if K.nnz:
                    pool.append(K); labels.append(("D", a, i, b, j)); taus.append(t.tocsr())
    else:
        so_occ = [p for p in occ] + [p + n for p in occ]
        so_vir = [p for p in vir] + [p + n for p in vir]
        spin = lambda p: p >= n
        for i in so_occ:
            for a in so_vir:
                if spin(i) == spin(a):
                    t = space.op([(a, 1), (i, 0)])
                    pool.append((t - t.T).tocsr()); labels.append(("s", a, i)); taus.append(t.tocsr())
        for i, j in itertools.combinations(so_occ, 2):
            for a, b in itertools.combinations(so_vir, 2):
                if spin(i) + spin(j) == spin(a) + spin(b):
                    t = space.op([(a, 1), (b, 1), (j, 0), (i, 0)])
                    K = (t - t.T).tocsr(); K.eliminate_zeros()
                    if K.nnz:
                        pool.append(K); labels.append(("d", a, b, i, j)); taus.append(t.tocsr())
    return pool, labels, taus


# ----------------------------------------------------------------------------
# Feedback trajectory
# ----------------------------------------------------------------------------
class Problem:
    def __init__(self, mold, pool_kind="singlet"):
        self.m = mold
        self.sp = Space(mold["n"], mold["na"], mold["nb"])
        self.H = self.sp.hamiltonian(mold["h1"], mold["eri"], mold["ecore"])
        self.evals, self.evecs = np.linalg.eigh(self.H)
        assert abs(self.evals[0] - mold["efci"]) < 1e-7, (self.evals[0], mold["efci"])
        self.e0 = self.evals[0]
        self.psi0 = self.evecs[:, 0]
        self.pool, self.labels, self.taus = driver_pool(self.sp, pool_kind)
        self.phi0 = np.zeros(self.sp.dim, complex); self.phi0[self.sp.hf] = 1.0
        self.S2 = self.sp.s2()

    def U_H(self, phi, dt):
        c = self.evecs.T @ phi
        return self.evecs @ (np.exp(-1j * self.evals * dt) * c)

    def energy(self, phi):
        return float(np.real(np.vdot(phi, self.H @ phi)))

    def signals(self, phi, metric=False):
        Hphi = self.H @ phi
        Gphi = [1j * (K @ phi) for K in self.pool]
        A = np.array([-2.0 * np.imag(np.vdot(g, Hphi)) for g in Gphi])
        if not metric:
            return A, None
        Gm = np.array(Gphi)                      # (M, dim)
        mean = np.real(Gm.conj() @ phi)          # <G_m>
        S = np.real(Gm.conj() @ Gm.T) - np.outer(mean, mean)
        return A, S

    def driver_step(self, phi, beta, dt):
        K = sum(b * Km for b, Km in zip(beta, self.pool) if b != 0.0)
        if np.isscalar(K):
            return phi
        return expm_multiply(dt * K, phi)

    def trajectory(self, K=60, dt=0.5, w=1.0, mode="lyapunov", lam=1e-3,
                   theta_max=0.5, seed=0, backtrack=True, ite_every=0, tau=0.2,
                   lag=True, hstep=True, topk=None, noise_A=0.0):
        """mode: 'lyapunov' | 'ite' | 'zero' (beta=0, pure real-time) |
                 'random' (random direction, norm matched to a lyapunov run)
        ite_every>0: insert normalized exp(-tau H) every ite_every layers
                     (iFALQON-type, non-unitary: simulation only).
        lag=True : FALQON scheme, beta_{k+1} from A(phi_k) but applied after exp(-iH dt).
        lag=False: A measured on exp(-iH dt) phi_k, i.e. on the state the driver acts on
                   (same measurement cost: measure the circuit prefix).
        hstep=False: drop the exp(-iH dt) step (pure feedback descent on the pool).
        topk=k     : apply only the k drivers with the largest |A_m| in each layer.
        noise_A    : std of Gaussian noise added to every measured A_m (finite shots)."""
        rng = np.random.default_rng(seed)
        phi = self.phi0.copy()
        states, energies, betas, attempts = [phi.copy()], [self.energy(phi)], [], 0
        A, S = self.signals(phi, metric=(mode == "ite"))
        ngates, htime, att_layer = 0, 0.0, []
        for k in range(1, K + 1):
            psi_t = self.U_H(phi, dt) if hstep else phi
            htime += dt if hstep else 0.0
            if not lag and mode != "zero":
                A, S = self.signals(psi_t, metric=(mode == "ite"))
            if noise_A > 0:
                A = A + noise_A * rng.standard_normal(len(A))
            if mode == "zero":
                beta = np.zeros(len(self.pool))
            elif mode == "lyapunov" or mode == "random":
                beta = -w * A
            elif mode == "ite":
                beta = -w * np.linalg.solve(S + lam * np.eye(len(A)), A)
            if mode == "random":
                r = rng.standard_normal(len(beta))
                beta = r / np.linalg.norm(r) * np.linalg.norm(beta)
            if topk is not None and mode != "zero":
                keep = np.argsort(-np.abs(A))[:topk]
                mask = np.zeros(len(beta), bool); mask[keep] = True
                beta = np.where(mask, beta, 0.0)
            # cap the rotation angle of one driver step
            nb = np.linalg.norm(beta) * dt
            if nb > theta_max:
                beta = beta * theta_max / nb
            e_old = energies[-1]
            a0 = attempts
            while True:
                attempts += 1
                new = self.driver_step(psi_t, beta, dt)
                if not backtrack or mode in ("zero", "random") or \
                        self.energy(new) <= e_old + 1e-12 or np.linalg.norm(beta) * dt < 1e-8:
                    break
                beta = 0.5 * beta
            if ite_every and k % ite_every == 0:
                c = self.evecs.T @ new
                new = self.evecs @ (np.exp(-tau * (self.evals - self.e0)) * c)
            phi = new / np.linalg.norm(new)
            ngates += int(np.count_nonzero(beta))
            att_layer.append(attempts - a0)
            states.append(phi.copy()); energies.append(self.energy(phi)); betas.append(beta)
            A, S = self.signals(phi, metric=(mode == "ite"))
        return dict(states=np.array(states), E=np.array(energies),
                    beta=betas, attempts=attempts, ngates=ngates, htime=htime,
                    att_layer=att_layer)

    # ------------------------------------------------------------------
    # ADAPT-VQE baseline on the same pool (exact statevector, BFGS, adjoint gradients)
    # ------------------------------------------------------------------
    def adapt_vqe(self, L=20, gtol=1e-6, maxiter_opt=500):
        from scipy.optimize import minimize
        phi0 = np.real(self.phi0)
        ops, theta, hist = [], np.zeros(0), []
        H = self.H
        def state(th):
            v = phi0.copy()
            for j, t in zip(ops, th):
                v = expm_multiply(t * self.pool[j], v)
            return v
        def fg(th):
            psis = [phi0.copy()]
            for j, t in zip(ops, th):
                psis.append(expm_multiply(t * self.pool[j], psis[-1]))
            v = psis[-1]; lam = H @ v; e = v @ lam
            g = np.zeros(len(th))
            for idx in range(len(th) - 1, -1, -1):
                Kj = self.pool[ops[idx]]
                g[idx] = 2.0 * lam @ (Kj @ psis[idx + 1])
                lam = expm_multiply(-th[idx] * Kj, lam)
            return e, g
        nfev_tot = 0
        for it in range(L):
            v = state(theta)
            grads = np.array([2.0 * (H @ v) @ (K @ v) for K in self.pool])
            if np.max(np.abs(grads)) < gtol:
                break
            ops.append(int(np.argmax(np.abs(grads))))
            theta = np.append(theta, 0.0)
            res = minimize(fg, theta, jac=True, method="BFGS",
                           options=dict(gtol=1e-8, maxiter=maxiter_opt))
            theta = res.x; nfev_tot += res.nfev
            v = state(theta)
            hist.append(dict(L=len(ops), E=float(v @ H @ v), state=v.astype(complex),
                             nfev=nfev_tot, maxgrad=float(np.max(np.abs(grads))),
                             ops=list(ops), theta=theta.tolist(), nfev_step=res.nfev))
        return hist

    def adapt_greedy(self, L=40, gtol=1e-6):
        """ADAPT without re-optimization: append argmax|grad| op, exact 1-D line search
        on its angle only (older angles frozen)."""
        from scipy.optimize import minimize_scalar
        v = np.real(self.phi0).copy(); H = self.H; hist = []; ops = []
        for it in range(L):
            grads = np.array([2.0 * (H @ v) @ (K @ v) for K in self.pool])
            if np.max(np.abs(grads)) < gtol:
                break
            j = int(np.argmax(np.abs(grads))); K = self.pool[j]
            f = lambda t: float((lambda u: u @ H @ u)(expm_multiply(t * K, v)))
            best = min((minimize_scalar(f, bounds=(lo, lo + 1.0), method="bounded")
                        for lo in np.arange(-np.pi, np.pi, 1.0)), key=lambda r: r.fun)
            v = expm_multiply(best.x * K, v); ops.append(j)
            hist.append(dict(L=len(ops), E=float(v @ H @ v), state=v.astype(complex), op=j))
        return hist


# ----------------------------------------------------------------------------
# Subspace methods
# ----------------------------------------------------------------------------
def gevp(Hs, Ss, eps=1e-10, nroots=1):
    """Canonical orthogonalization: keep S eigenvectors with s > eps * s_max."""
    s, V = np.linalg.eigh(Ss)
    keep = s >= eps * s.max()
    X = V[:, keep] / np.sqrt(s[keep])
    h = X.conj().T @ Hs @ X
    e, c = np.linalg.eigh(0.5 * (h + h.conj().T))
    return e[:nroots], X @ c[:, :nroots], int(keep.sum())


def qkd(prob, states, idx, eps=1e-10, noise=0.0, rng=None, nroots=1):
    """Subspace diagonalization.  Shot noise model: the constant E_ref = <HF|H|HF>
    is removed first (it is added classically as E_ref * S_ij on hardware), then
    independent Hermitian Gaussian noise of size noise*||H - E_ref|| on H' and
    noise on S, then E_ref is added back."""
    V = states[idx].T                          # dim x k
    eref = prob.energy(prob.phi0)
    Hs = V.conj().T @ prob.H @ V - eref * (V.conj().T @ V)
    Ss = V.conj().T @ V
    if noise > 0:
        rng = rng or np.random.default_rng(0)
        hnorm = max(abs(prob.evals[0] - eref), abs(prob.evals[-1] - eref))
        def herm_noise(k):
            X = rng.standard_normal((k, k)) + 1j * rng.standard_normal((k, k))
            return (X + X.conj().T) / 2
        Hs = Hs + noise * hnorm * herm_noise(len(idx))
        Ss = Ss + noise * herm_noise(len(idx))
    e, c, nk = gevp(Hs, Ss, eps, nroots)
    return e + eref, c, nk


def sample_dets(prob, states, idx, shots, rng):
    """Return set of (ia, ib) index pairs observed."""
    na_, nb_ = prob.sp.astr.size, prob.sp.bstr.size
    alphas, betas_ = set(), set()
    for k in idx:
        p = np.abs(states[k]) ** 2; p /= p.sum()
        x = rng.choice(prob.sp.dim, size=shots, p=p)
        alphas.update((x // nb_).tolist()); betas_.update((x % nb_).tolist())
    return sorted(alphas), sorted(betas_)


def sqd(prob, alphas, betas_):
    """Diagonalize H in the product space X_alpha x X_beta (spin-symmetrized:
    use the union of alpha and beta strings for both, valid when na == nb)."""
    nb_ = prob.sp.bstr.size
    if prob.sp.na == prob.sp.nb:
        u = sorted(set(alphas) | set(betas_)); alphas = betas_ = u
    sel = (np.array(alphas)[:, None] * nb_ + np.array(betas_)[None, :]).ravel()
    import scipy.linalg as sla
    Hd = prob.H[np.ix_(sel, sel)]
    e = sla.eigh(Hd, eigvals_only=True, subset_by_index=[0, 0])
    wfci = float(np.sum(np.abs(prob.psi0[sel]) ** 2))
    return e[0], len(sel), wfci


def qse(prob, psi, ops, eps=1e-10, noise=0.0, rng=None):
    """Quantum subspace expansion: basis {psi} U {O psi : O in ops}; H, S built from
    expectation values <psi|O_a^+ H O_b|psi>, <psi|O_a^+ O_b|psi> (no time evolution).
    Same noise model as qkd (E_ref removed, noise*||H-E_ref|| on H', noise on S)."""
    V = np.column_stack([psi] + [O @ psi for O in ops])
    eref = prob.energy(prob.phi0)
    Hs = V.conj().T @ prob.H @ V - eref * (V.conj().T @ V)
    Ss = V.conj().T @ V
    if noise > 0:
        rng = rng or np.random.default_rng(0)
        hnorm = max(abs(prob.evals[0] - eref), abs(prob.evals[-1] - eref))
        k = V.shape[1]
        def hn():
            X = rng.standard_normal((k, k)) + 1j * rng.standard_normal((k, k)); return (X + X.conj().T) / 2
        Hs = Hs + noise * hnorm * hn(); Ss = Ss + noise * hn()
    e, c, nk = gevp(Hs, Ss, eps, 1)
    return e + eref, nk
