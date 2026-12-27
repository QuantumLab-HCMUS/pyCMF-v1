"""Sparse-wavefunction ADAPT-VQE (experimental, 27/12/2026).

The ADAPT state prod_k exp(theta_k A_k)|HF> is kept as a sparse determinant vector; entries
below `trunc` are dropped after every exponential (trunc -> 0: exact).  Energies are exact
expectation values of the stored (normalised) vector, so they stay variational.

Analytic parameter gradient: dE/dtheta_k = 2 <lambda_k | A_k phi_k>, phi_k = U_k..U_1|HF>,
lambda_k = U_{k+1}^+..U_N^+ H psi; both propagated backwards from psi and H psi.
Pool gradients for selection: g_k = 2 <H psi | A_k psi>, with H psi on the connected
space (heat-bath cut `eps_sel`, 0 = exact).

Pools: the spin-adapted singlet GSD / SD generators of pycmf.qcsolver.adapt (same
operators as the state-vector code, so energies can be compared one to one)."""

import os
import time
import numpy as np
from scipy.optimize import minimize

from . import core as sc


def fop_to_terms(fop):
    """OpenFermion FermionOperator (qubit 2p = p alpha, 2p+1 = p beta) -> term arrays."""
    terms = list(fop.terms.items())
    L = max(len(t) for t, _ in terms)
    ops = np.zeros((len(terms), L, 3), np.int64)
    ln = np.zeros(len(terms), np.int64)
    cf = np.zeros(len(terms))
    for t, (term, c) in enumerate(terms):
        assert abs(np.imag(c)) < 1e-14
        ln[t] = len(term)
        cf[t] = np.real(c)
        for k, (q, dag) in enumerate(term):
            ops[t, k] = (q // 2, q % 2, dag)
    return ops, ln, cf


def hf_key(na, nb):
    a = (1 << na) - 1
    b = (1 << nb) - 1
    return np.array([a | (b << sc.SHIFT)], np.int64), np.ones(1)


MAX_DET = int(os.environ.get('SPARSE_MAX_DET', 20_000_000))  # hard cap on any intermediate vector


class TooManyDeterminants(RuntimeError):
    pass


def apply_cut(k, c, terms, cut):
    ok, oc, over = sc.apply_terms_cut(k, c, *terms, cut, MAX_DET)
    if over:
        raise TooManyDeterminants(
            f'more than {MAX_DET} determinants (cut {cut:g}); stopping before memory runs out'
        )
    return ok, oc


def t2_state(t2_terms, na, nb, cut, tol=1e-14, maxterm=40):
    """exp(T)|HF> with every Taylor term pruned at |c| < cut before it is propagated (bounded memory);
    contributions |t c| < cut are skipped while applying T."""
    k, c = hf_key(na, nb)
    keys, vals = [k], [c]
    tk, tc = k, c
    for m in range(1, maxterm):
        tk, tc = apply_cut(tk, tc, t2_terms, cut)
        tc = tc / m
        keep = np.abs(tc) >= cut
        tk, tc = tk[keep], tc[keep]
        if tk.size == 0 or np.abs(tc).max() < tol:
            break
        keys.append(tk)
        vals.append(tc)
    u, inv = np.unique(np.concatenate(keys), return_inverse=True)
    return u, np.bincount(inv, weights=np.concatenate(vals))


class SparseADAPT:
    """ADAPT-VQE on (h1, eri, ecore) with norb <= 31 active orbitals.

    eri: chemist notation (pq|rs), full 4-index array.  pool: list of FermionOperators.
    trunc: drop |c| < trunc after each exponential.  eps_sel: heat-bath cut for H psi in
    the selection step.  screen(idx_all, state) -> candidate indices (None: full pool)."""

    def __init__(self, h1, eri, ecore, norb, nelec, pool, trunc=1e-10, eps_sel=0.0, tol_exp=1e-14):
        assert norb <= 31
        self.h1 = np.ascontiguousarray(h1, float)
        self.eri = np.ascontiguousarray(eri, float)
        self.ecore = float(ecore)
        self.norb = norb
        self.na, self.nb = nelec
        self.pool = [fop_to_terms(f) for f in pool]
        self.trunc, self.eps_sel, self.tol_exp = trunc, eps_sel, tol_exp
        self.ops, self.theta = [], np.zeros(0)
        self.stats = dict(n_grad=0, n_fev=0, ndet=[])
        self.screen = None

    # -- state ------------------------------------------------------------------------
    def state(self, theta, ops=None):
        ops = self.ops if ops is None else ops
        k, c = hf_key(self.na, self.nb)
        for t, i in zip(theta, ops):
            k, c = sc.expm_apply(k, c, *self.pool[i], t, self.tol_exp, self.trunc)
        c = c / np.linalg.norm(c)
        return k, c

    def energy_of(self, k, c):
        s = sc.sigma_target(k, c, k, self.h1, self.eri, self.norb, self.na, self.nb)
        return float(c @ s) + self.ecore

    def energy(self, theta, ops=None):
        k, c = self.state(theta, ops)
        self.stats['n_fev'] += 1
        return self.energy_of(k, c)

    def energy_and_gradient(self, theta):
        ops = self.ops
        k, c = self.state(theta)
        self.stats['n_fev'] += 1
        e = self.energy_of(k, c)
        lk, lc = sc.sigma_full(k, c, self.h1, self.eri, self.norb, self.na, self.nb, 0.0)
        g = np.zeros(len(ops))
        pk, pc = k, c
        for n in range(len(ops) - 1, -1, -1):
            a = self.pool[ops[n]]
            ak, ac = sc.apply_terms(pk, pc, *a)
            g[n] = 2.0 * sc.dot_lookup(ak, ac, lk, lc)
            pk, pc = sc.expm_apply(pk, pc, *a, -theta[n], self.tol_exp, self.trunc)
            lk, lc = sc.expm_apply(lk, lc, *a, -theta[n], self.tol_exp, self.trunc)
        return e, g

    # -- selection --------------------------------------------------------------------
    def pool_gradients(self, k, c, idx, chunk=400, count=True):
        """g_i = 2 <H psi | A_i psi> for i in idx; H psi evaluated target driven, only on the
        determinants that the A_i psi of each chunk reach (exact)."""
        g = np.zeros(len(idx))
        for s0 in range(0, len(idx), chunk):
            sub = idx[s0 : s0 + chunk]
            imgs = [sc.apply_terms(k, c, *self.pool[i]) for i in sub]
            ks = [ik for ik, _ in imgs if ik.size]
            if not ks:
                continue
            T = np.unique(np.concatenate(ks))
            sT = sc.sigma_at(T, k, c, self.h1, self.eri, self.norb, self.na, self.nb)
            for j, (ik, ic) in enumerate(imgs):
                if ik.size:
                    g[s0 + j] = 2.0 * sc.dot_lookup(ik, ic, T, sT)
        if count:
            self.stats['n_grad'] += len(idx)
        return g

    def set_t2_screen(self, t2_fop, frac=0.3, sweep=None, fallback=0.5):
        """OBMP2 screen: importance |<t|[H,A_k]|t>| at t = exp(T2)|HF> (sparse, normalised);
        only the top `frac` of the pool (plus the chosen operators) is measured, the whole pool
        every `sweep` steps, when the best gradient drops below fallback x previous best, and
        at convergence."""
        k, c = hf_key(self.na, self.nb)
        tk, tc = sc.expm_apply(k, c, *fop_to_terms(t2_fop), 1.0, self.tol_exp, self.trunc)
        tc = tc / np.linalg.norm(tc)
        t0 = time.time()
        imp = np.abs(self.pool_gradients(tk, tc, np.arange(len(self.pool)), count=False))
        ntop = max(1, int(round(frac * len(self.pool))))
        self.top = set(np.argsort(-imp, kind='stable')[:ntop].tolist())
        self.screen_sweep, self.screen_fallback = sweep, fallback
        self.t_screen = time.time() - t0
        self.t_state_ndet = len(tk)
        return imp

    def after_step(self, k, c):
        pass

    def kernel(self, max_ops=200, gtol=1e-3, etol=None, verbose=True, log=print):
        t0 = time.time()
        k, c = self.state(self.theta)
        e = self.energy_of(k, c)
        self.trace = [(0, e, len(k), 0.0, 0)]
        allidx = np.arange(len(self.pool))
        top = getattr(self, 'top', None)
        prev_best = None
        for it in range(max_ops):
            if top is None:
                g = self.pool_gradients(k, c, allidx)
                gsel, isel = g, allidx
                best = abs(g).max()
            else:
                cand = np.array(sorted(top | set(self.ops)))
                gc = self.pool_gradients(k, c, cand)
                best = abs(gc).max()
                gsel, isel = gc, cand
                sweep = self.screen_sweep is not None and (it + 1) % int(self.screen_sweep) == 0
                if (
                    sweep
                    or best < gtol
                    or (prev_best is not None and best < self.screen_fallback * prev_best)
                ):
                    rest = np.setdiff1d(allidx, cand)
                    gr = self.pool_gradients(k, c, rest)
                    gsel, isel = np.concatenate([gc, gr]), np.concatenate([cand, rest])
                    best = abs(gsel).max()
            j = int(np.argmax(abs(gsel)))
            if abs(gsel[j]) < gtol:
                break
            prev_best = abs(gsel[j])
            self.ops.append(int(isel[j]))
            th0 = np.append(self.theta, 0.0)
            res = minimize(
                self.energy_and_gradient, th0, jac=True, method='BFGS', options=dict(gtol=1e-6, maxiter=500)
            )
            self.theta = res.x
            k, c = self.state(self.theta)
            e_new = self.energy_of(k, c)
            self.after_step(k, c)
            self.trace.append((it + 1, e_new, len(k), time.time() - t0, self.stats['n_grad']))
            if verbose:
                log(
                    f'  op {it + 1:4d} pool {isel[j]:6d} |g| {abs(gsel[j]):.2e}  E {e_new:.10f}  '
                    f'ndet {len(k):8d}  '
                    f'ngrad {self.stats["n_grad"]:9d}  {time.time() - t0:8.1f}s'
                )
            if etol is not None and abs(e_new - e) < etol:
                e = e_new
                break
            e = e_new
        self.e_tot, self.k, self.c = e, k, c
        return e


class T2SparseADAPT(SparseADAPT):
    """ADAPT-VQE confined to a determinant space V chosen by the OBMP2 amplitudes (third role of OBDF).

    V_0 = {D : |<D|exp(T2)|HF>| >= eta} (normalised).  The state is projected onto V after every
    exponential, psi = P U_N P ... P U_1 |HF>, so the energy stays variational and every quantity
    (energy, parameter gradients, pool gradients) needs H psi only on V.  After each accepted operator
    V grows by {D : |(T2 psi)_D| >= grow_eta} (T2-predicted determinants).  eta -> 0: plain ADAPT."""

    def set_t2_space(self, t2_fop, eta=1e-4, grow_eta=None, grow=True):
        self.t2 = fop_to_terms(t2_fop)
        k, c = hf_key(self.na, self.nb)
        tk, tc = sc.expm_apply(k, c, *self.t2, 1.0, self.tol_exp, 0.0)
        tc = tc / np.linalg.norm(tc)
        V = tk[np.abs(tc) >= eta]
        sk = self._hf_singles()
        self.V = np.unique(np.concatenate([V, k, sk]))
        self.eta, self.grow_eta, self.grow = eta, (eta if grow_eta is None else grow_eta), grow
        self.V_hist = [len(self.V)]
        return len(self.V)

    def _hf_singles(self):
        out = []
        for spin, (n, sh) in enumerate(((self.na, 0), (self.nb, sc.SHIFT))):
            a0 = (1 << self.na) - 1
            b0 = (1 << self.nb) - 1
            for i in range(n):
                for v in range(n, self.norb):
                    if spin == 0:
                        out.append((a0 ^ (1 << i) | (1 << v)) | (b0 << sc.SHIFT))
                    else:
                        out.append(a0 | ((b0 ^ (1 << i) | (1 << v)) << sc.SHIFT))
        return np.array(out, np.int64)

    def project(self, k, c):
        m = np.isin(k, self.V, assume_unique=True)
        return k[m], c[m]

    def pstate(self, theta, keep=False):
        k, c = hf_key(self.na, self.nb)
        chis = []
        for t, i in zip(theta, self.ops):
            k, c = sc.expm_apply(k, c, *self.pool[i], t, self.tol_exp, 0.0)
            if keep:
                chis.append((k, c))
            k, c = self.project(k, c)
        return k, c, np.linalg.norm(c), chis

    def state(self, theta, ops=None):
        assert ops is None
        k, c, nrm, _ = self.pstate(theta)
        return k, c / nrm

    def _mu_V(self, k, c):
        """(H - E) psi on V for the normalised psi = (k, c); returns (E_el, mu on V)."""
        sV = sc.sigma_at(self.V, k, c, self.h1, self.eri, self.norb, self.na, self.nb)
        e_el = sc.dot_lookup(k, c, self.V, sV)
        idx = np.searchsorted(self.V, k)
        mu = sV.copy()
        mu[idx] -= e_el * c
        return e_el, mu

    def energy_and_gradient(self, theta):
        k, c, nrm, chis = self.pstate(theta, keep=True)
        self.stats['n_fev'] += 1
        cn = c / nrm
        e_el, mu = self._mu_V(k, cn)
        lk, lc = self.V, mu / nrm
        g = np.zeros(len(self.ops))
        for n in range(len(self.ops) - 1, -1, -1):
            a = self.pool[self.ops[n]]
            ak, ac = sc.apply_terms(*chis[n], *a)
            g[n] = 2.0 * sc.dot_lookup(ak, ac, lk, lc)
            if n:
                lk, lc = sc.expm_apply(lk, lc, *a, -theta[n], self.tol_exp, 0.0)
                lk, lc = self.project(lk, lc)
        return e_el + self.ecore, g

    def pool_gradients(self, k, c, idx, chunk=None, count=True):
        """d/dtheta E(P exp(theta A_i) psi) at 0 = 2 <P (H - E) psi | A_i psi>: H psi on V only."""
        _, mu = self._mu_V(k, c)
        g = np.zeros(len(idx))
        for j, i in enumerate(idx):
            ak, ac = sc.apply_terms(k, c, *self.pool[i])
            if ak.size:
                g[j] = 2.0 * sc.dot_lookup(ak, ac, self.V, mu)
        if count:
            self.stats['n_grad'] += len(idx)
        return g

    def set_t2_screen(self, t2_fop, frac=0.3, sweep=None, fallback=0.5):
        """Importance from the unprojected sparse t (as SparseADAPT); measurement on V."""
        k, c = hf_key(self.na, self.nb)
        tk, tc = sc.expm_apply(k, c, *fop_to_terms(t2_fop), 1.0, self.tol_exp, 1e-12)
        tc = tc / np.linalg.norm(tc)
        t0 = time.time()
        imp = np.abs(SparseADAPT.pool_gradients(self, tk, tc, np.arange(len(self.pool)), count=False))
        ntop = max(1, int(round(frac * len(self.pool))))
        self.top = set(np.argsort(-imp, kind='stable')[:ntop].tolist())
        self.screen_sweep, self.screen_fallback = sweep, fallback
        self.t_screen, self.t_state_ndet = time.time() - t0, len(tk)
        return imp

    def after_step(self, k, c):
        """Grow V by (i) T2-predicted determinants |(T2 psi)_D| >= grow_eta and (ii) the determinants
        that the projection removed from the circuit states with |c| >= grow_eta."""
        if not self.grow:
            return
        dk, dc = sc.apply_terms(k, c, *self.t2)
        new = [dk[np.abs(dc) >= self.grow_eta]]
        _, _, _, chis = self.pstate(self.theta, keep=True)
        for ck, cc in chis:
            new.append(ck[np.abs(cc) >= self.grow_eta])
        self.V = np.unique(np.concatenate([self.V] + new))
        self.V_hist.append(len(self.V))


def active_mp2_t2(h1, h2, nocc):
    """First-order amplitudes of the active Hamiltonian itself, t[i,a,j,b] = (ia|jb)/(f_i+f_j-f_a-f_b)
    with the diagonal of its closed-shell Fock matrix (same orbitals as H; no external correlation)."""
    from pycmf.qcsolver.adapt import active_fock

    f = np.diag(active_fock(h1, h2, nocc))
    o, v = slice(0, nocc), slice(nocc, h1.shape[0])
    eo, ev = f[o], f[v]
    d = eo[:, None, None, None] - ev[None, :, None, None] + eo[None, None, :, None] - ev[None, None, None, :]
    return h2[o, v, o, v] / d


class SpaceADAPT(T2SparseADAPT):
    """ADAPT confined to a determinant space V, with interchangeable selection rules.

    init : 'hf'  -> HF + HF singles
           't2'  -> + {D : |<D|exp(T)|HF>| >= eta} for the amplitude operator `t2_fop` (OBMP2 or active MP2)
    grow : subset of
           't2'   |(T psi)_D| >= eta
           'hb'   heat-bath: some |H_DD' c_D'| >= eps_hb (D' in psi)
           'pt2'  CIPSI: |<D|H|psi>|^2 / |E - H_DD| >= eps_pt2
           'proj' determinants removed by the projection from the circuit states, |c| >= eta
    max_V: stop growing above this size (budget)."""

    def set_space(
        self, init='t2', grow=('t2', 'proj'), t2_fop=None, eta=1e-3, eps_hb=1e-3, eps_pt2=1e-6, max_V=None
    ):
        k, c = hf_key(self.na, self.nb)
        V = [k, self._hf_singles()]
        self.t2 = fop_to_terms(t2_fop) if t2_fop is not None else None
        if init == 't2':
            # truncate during the series: exp(T2)|HF> untruncated is near-FCI size
            # for large spaces (15 GB at 28o)
            tk, tc = t2_state(self.t2, self.na, self.nb, 1e-2 * eta)
            tc = tc / np.linalg.norm(tc)
            V.append(tk[np.abs(tc) >= eta])
        self.V = np.unique(np.concatenate(V))
        self.grow_rules, self.eta, self.grow_eta = tuple(grow), eta, eta
        self.eps_hb, self.eps_pt2, self.max_V = eps_hb, eps_pt2, max_V
        self.grow = bool(grow)
        self.V_hist = [len(self.V)]
        self.t_grow = 0.0
        return len(self.V)

    def after_step(self, k, c):
        if not self.grow or (self.max_V is not None and len(self.V) >= self.max_V):
            self.V_hist.append(len(self.V))
            return
        t0 = time.time()
        new = []
        if 't2' in self.grow_rules:
            dk, dc = apply_cut(k, c, self.t2, 0.1 * self.eta)
            new.append(dk[np.abs(dc) >= self.eta])
        if 'proj' in self.grow_rules:
            _, _, _, chis = self.pstate(self.theta, keep=True)
            for ck, cc in chis:
                new.append(ck[np.abs(cc) >= self.eta])
        if 'hb' in self.grow_rules:
            hk, _ = sc.sigma_full(k, c, self.h1, self.eri, self.norb, self.na, self.nb, self.eps_hb)
            new.append(hk)
        if 'pt2' in self.grow_rules:
            hk, hv = sc.sigma_full(k, c, self.h1, self.eri, self.norb, self.na, self.nb, 0.0)
            out = ~np.isin(hk, self.V, assume_unique=True)
            hk, hv = hk[out], hv[out]
            e_el = self.energy_of(k, c) - self.ecore
            hdd = sc.diag_energies(hk, self.h1, self.eri, self.norb)
            new.append(hk[hv**2 / np.abs(e_el - hdd) >= self.eps_pt2])
        add = np.unique(np.concatenate(new)) if new else np.zeros(0, np.int64)
        if self.max_V is not None and len(self.V) + len(add) > self.max_V:
            add = add[: max(0, self.max_V - len(self.V))]
        self.V = np.unique(np.concatenate([self.V, add]))
        self.V_hist.append(len(self.V))
        self.t_grow += time.time() - t0


def ci_in_space(V, h1, eri, norb, nelec, ecore):
    """Lowest eigenvalue of H in the determinant space V (selected-CI energy of V)."""
    from scipy.sparse.linalg import LinearOperator, eigsh

    na, nb = nelec
    mv = lambda x: sc.sigma_at(V, V, np.ascontiguousarray(x.ravel()), h1, eri, norb, na, nb)
    A = LinearOperator((len(V), len(V)), matvec=mv, dtype=float)
    hd = sc.diag_energies(V, h1, eri, norb)
    v0 = np.zeros(len(V))
    v0[np.argmin(hd)] = 1.0
    if len(V) < 3:
        return float(hd.min() + ecore)
    w = eigsh(A, k=1, which='SA', v0=v0, tol=1e-10)[0]
    return float(w[0] + ecore)


class FastADAPT(SpaceADAPT):
    """SpaceADAPT with the changes needed for active spaces beyond FCI (Lan 27/12):
    - T2 operator screen evaluated inside V (state t_V = exp(T2)|HF> restricted to V0), no full-space t;
    - local re-optimisation: after each addition only the last `nlocal` parameters are optimised, from
      the cached (projected) prefix state; a full BFGS every `full_every` additions and at convergence;
    - `nadd` operators added per iteration (largest |g| first)."""

    def set_space(self, *a, **kw):
        n = super().set_space(*a, **kw)
        k, c = hf_key(self.na, self.nb)
        if self.t2 is not None:
            tk, tc = t2_state(self.t2, self.na, self.nb, 1e-2 * self.eta)
            m = np.isin(tk, self.V, assume_unique=True)
            tk, tc = tk[m], tc[m]
            o = np.argsort(tk)
            self.tV = (tk[o], tc[o] / np.linalg.norm(tc))
        return n

    def set_screen_V(self, frac=0.1, sweep=10, fallback=0.5):
        t0 = time.time()
        imp = np.abs(T2SparseADAPT.pool_gradients(self, *self.tV, np.arange(len(self.pool)), count=False))
        ntop = max(1, int(round(frac * len(self.pool))))
        self.top = set(np.argsort(-imp, kind='stable')[:ntop].tolist())
        self.screen_sweep, self.screen_fallback = sweep, fallback
        self.t_screen = time.time() - t0
        return imp

    def _eg(self, theta, ops, k0, c0):
        """Energy and gradient of psi = P U(ops[-1]) ... P U(ops[0]) (k0, c0), normalised at the end."""
        k, c = k0, c0
        chis = []
        for t, i in zip(theta, ops):
            k, c = sc.expm_apply(k, c, *self.pool[i], t, self.tol_exp, 0.0)
            chis.append((k, c))
            k, c = self.project(k, c)
        self.stats['n_fev'] += 1
        nrm = np.linalg.norm(c)
        e_el, mu = self._mu_V(k, c / nrm)
        lk, lc = self.V, mu / nrm
        g = np.zeros(len(ops))
        for n in range(len(ops) - 1, -1, -1):
            a = self.pool[ops[n]]
            ak, ac = sc.apply_terms(*chis[n], *a)
            g[n] = 2.0 * sc.dot_lookup(ak, ac, lk, lc)
            if n:
                lk, lc = sc.expm_apply(lk, lc, *a, -theta[n], self.tol_exp, 0.0)
                lk, lc = self.project(lk, lc)
        return e_el + self.ecore, g

    def _optimise(self, full):
        n = len(self.ops)
        if full or self.nlocal is None or n <= self.nlocal:
            k0, c0 = hf_key(self.na, self.nb)
            f = lambda th: self._eg(th, self.ops, k0, c0)
            res = minimize(f, self.theta, jac=True, method='BFGS', options=dict(gtol=1e-6, maxiter=500))
            self.theta = res.x
            self.n_full += 1
            return
        m = n - self.nlocal
        k0, c0 = hf_key(self.na, self.nb)
        for t, i in zip(self.theta[:m], self.ops[:m]):
            k0, c0 = sc.expm_apply(k0, c0, *self.pool[i], t, self.tol_exp, 0.0)
            k0, c0 = self.project(k0, c0)
        ops = self.ops[m:]
        f = lambda th: self._eg(th, ops, k0, c0)
        res = minimize(f, self.theta[m:], jac=True, method='BFGS', options=dict(gtol=1e-6, maxiter=500))
        self.theta = np.concatenate([self.theta[:m], res.x])

    def energy_and_gradient(self, theta):
        k0, c0 = hf_key(self.na, self.nb)
        return self._eg(theta, self.ops, k0, c0)

    def kernel(
        self,
        max_ops=200,
        gtol=1e-3,
        etol=None,
        verbose=True,
        log=print,
        nlocal=None,
        full_every=10,
        nadd=1,
        max_time=None,
    ):
        self.nlocal, self.n_full = nlocal, 0
        t0 = time.time()
        k, c = self.state(self.theta)
        e = self.energy_of(k, c)
        self.trace = [(0, e, len(k), 0.0, 0, len(self.V))]
        allidx = np.arange(len(self.pool))
        top = getattr(self, 'top', None)
        prev_best, it, since_full, finished = None, 0, 0, False
        while len(self.ops) < max_ops:
            if top is None:
                gsel, isel = self.pool_gradients(k, c, allidx), allidx
            else:
                cand = np.array(sorted(top | set(self.ops)))
                gsel, isel = self.pool_gradients(k, c, cand), cand
                best = abs(gsel).max()
                sweep = self.screen_sweep is not None and (it + 1) % int(self.screen_sweep) == 0
                if (
                    sweep
                    or best < gtol
                    or (prev_best is not None and best < self.screen_fallback * prev_best)
                ):
                    rest = np.setdiff1d(allidx, cand)
                    gr = self.pool_gradients(k, c, rest)
                    gsel, isel = np.concatenate([gsel, gr]), np.concatenate([cand, rest])
            order = np.argsort(-abs(gsel), kind='stable')
            gbest = abs(gsel[order[0]])
            if gbest < gtol:
                if since_full:  # converged with local steps: one full pass, then re-check
                    self._optimise(full=True)
                    since_full = 0
                    k, c = self.state(self.theta)
                    e = self.energy_of(k, c)
                    continue
                finished = True
                break
            prev_best = gbest
            new = [int(isel[j]) for j in order[:nadd] if abs(gsel[j]) >= max(gtol, 0.5 * gbest)]
            self.ops += new
            self.theta = np.append(self.theta, np.zeros(len(new)))
            since_full += len(new)
            full = since_full >= full_every
            self._optimise(full=full)
            if full:
                since_full = 0
            k, c = self.state(self.theta)
            e_new = self.energy_of(k, c)
            self.after_step(k, c)
            it += 1
            self.trace.append(
                (len(self.ops), e_new, len(k), time.time() - t0, self.stats['n_grad'], len(self.V))
            )
            if verbose:
                log(
                    f'  ops {len(self.ops):4d} |g| {gbest:.2e}  E {e_new:.10f}  ndet {len(k):8d}  '
                    f'|V| {len(self.V):8d}  '
                    f'ngrad {self.stats["n_grad"]:9d}  {time.time() - t0:8.1f}s'
                )
            e = e_new
            if max_time is not None and time.time() - t0 > max_time:
                break
        if not finished and since_full:
            self._optimise(full=True)
            k, c = self.state(self.theta)
            e = self.energy_of(k, c)
        self.converged = finished
        self.e_tot, self.k, self.c = e, k, c
        return e
