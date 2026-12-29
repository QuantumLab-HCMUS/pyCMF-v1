"""P9: end-to-end real-time quantum Krylov (QKSD) cost at 20-24 qubits for different reference states.

Same Toeplitz shot-noise model as the small-molecule pipeline (exp19/exp26): Krylov states e^{-iH k dt}|phi>,
dt = f pi/(E_max - E_min), f in DTF (best f reported); S_k = g(k dt), h_k = <phi|(H - E_ref) e^{-iH k dt}|phi>, E_ref = E_HF; noise sigma on every
independent real number of S (relative) and of h (times hn = max|E_extreme - E_ref|); GEVP with canonical
orthogonalization at threshold 10 sigma; success = |E - E0| < 1.6 mHa; sigma* = largest sigma (bisection in
log10) with at most 10% failing seeds over 100 seeds; measurements = (4n - 3)/sigma*^2.
The spectral measure of each reference, sum_k p_k delta(E - E_k), is replaced by its m-point Gauss quadrature
from m = 1100 Lanczos steps started at |phi> (exact for polynomials of degree 2m - 1; at the longest time used,
39*16*dt, e^{-iEt} needs a polynomial degree of about 980, and each run logs the difference to the 800-node
quadrature at all times used); the true FCI energy E0 is used as the target. Checked against the exact spectral measure
for H6 (test mode).
References: HF; UCC s=1 (exact exponential); sCC-ref (exact exponential at s*); sCC-ref as compiled (largest 10%
of factors, one Trotter step, spin-split product, s from exp45); LUCJ L=4 (CCSD parameters, ffsim).
Usage: nice python3 exp46_e2e.py test | run <keys...>"""
import sys, os, json, math, time, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.linalg import eigh_tridiagonal
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from fbqk import gevp
TGT = 1.6; SEEDS = 100; Q = 0.10; NS = (3, 5, 7, 10, 15, 20, 30, 40)
DTF = (1, 2, 4, 8, 16)
MCHK = 800                     # nodes of the convergence-check quadrature

def lanczos_measure(Hv, phi, m, check=None):
    """Gauss quadrature (nodes, weights) of the spectral measure of phi from m Lanczos steps (no reorthogonalization;
    the quadrature stays accurate under loss of orthogonality). With check=m' < m also returns the m'-node quadrature
    from the leading m' x m' block of the same tridiagonal matrix, for a convergence check."""
    nrm = np.sqrt(np.real(np.vdot(phi, phi))); q = phi / nrm; qprev = np.zeros_like(q); a = []; b = []; beta = 0.0
    for j in range(m):
        w = Hv(q) - beta * qprev; al = np.real(np.vdot(q, w)); w = w - al * q; a.append(al)
        beta = np.sqrt(np.real(np.vdot(w, w)))
        if j == m - 1 or beta < 1e-12: break
        b.append(beta); qprev, q = q, w / beta
    a = np.array(a); b = np.array(b[:len(a) - 1])
    th, U = eigh_tridiagonal(a, b)
    if check is None: return th, U[0] ** 2
    k = min(check, len(a)); th2, U2 = eigh_tridiagonal(a[:k], b[:k - 1])
    return th, U[0] ** 2, th2, U2[0] ** 2

def tmoments(E, w, n, dt, eref):
    ph = np.exp(-1j * np.outer(np.arange(n), E) * dt)
    return ph @ (w * (E - eref)), ph @ w

def errs(h, s, eref, hn, sig, e0, seed=1):
    from scipy.linalg import toeplitz
    rng = np.random.default_rng(seed); n = len(h); out = []
    for _ in range(SEEDS):
        gh = rng.standard_normal(2 * n - 1); gs = rng.standard_normal(2 * n - 2)
        dh = np.zeros(n, complex); ds = np.zeros(n, complex)
        dh[0] = gh[0]; dh[1:] = gh[1:n] + 1j * gh[n:]; ds[1:] = gs[:n - 1] + 1j * gs[n - 1:]
        Hn = toeplitz(h + sig * hn * dh); Sn = toeplitz(s + sig * ds)
        out.append(1e3 * (gevp(Hn, Sn, 10 * sig, 1)[0][0] + eref - e0))
    return np.array(out)

def sigstar(h, s, eref, hn, e0):
    fr = lambda ls: np.mean(np.abs(errs(h, s, eref, hn, 10 ** ls, e0)) > TGT)
    lo, hi = -9.0, -2.0
    if fr(lo) > Q: return None
    for _ in range(10):
        mid = (lo + hi) / 2
        if fr(mid) <= Q: lo = mid
        else: hi = mid
    return 10 ** lo

def pipeline(E, w, e0, eref, dt, hn):
    rows = {}
    for n in NS:
        h, s = tmoments(E, w, n, dt, eref)
        ef = 1e3 * (gevp(np.array([[h[abs(j - k)] if k >= j else np.conj(h[abs(j - k)]) for k in range(n)] for j in range(n)]),
                         np.array([[s[abs(j - k)] if k >= j else np.conj(s[abs(j - k)]) for k in range(n)] for j in range(n)]), 1e-10, 1)[0][0] + eref - e0)
        sg = sigstar(h, s, eref, hn, e0); nel = 1 if n == 1 else 4 * n - 3
        rows[n] = dict(err_exact=float(ef), sigma=sg, shots=None if sg is None else nel / sg ** 2)
    ok = [r["shots"] for r in rows.values() if r["shots"]]
    return rows, (min(ok) if ok else None), next((n for n in NS if rows[n]["shots"]), None)

def references(key, S, f, sstar, s10):
    from exp45_qiskit import split_product
    from exp40_lucj import lucj_state
    refs = {"HF": S.hf.astype(float), "UCC s=1": S.expA(1.0, S.hf), "sCC exact": S.expA(sstar, S.hf)}
    m = max(1, int(round(0.1 * len(f.F)))); refs["sCC 10% r=1"] = split_product(f, f.F[:m], s10)
    n = S.n; sq = ([(p, p + 1) for p in range(n - 1)], [(p, p) for p in range(n)])
    refs["LUCJ L=4"] = lucj_state(S, 1.0, 4, sq)[0]
    return refs

def run_sys(key, S, f, sstar, s10, m=1100):
    t0 = time.time(); Hv = lambda v: S.Hv(v.reshape(S.shape)).ravel()
    # spectrum ends and dt from a Lanczos run on HF (extreme Ritz values converge first)
    th, _ = lanczos_measure(Hv, S.hf.ravel().astype(float), 120)
    emin, emax = min(th.min(), S.e0), th.max(); dt = np.pi / (emax - emin)
    eref = S.E(S.hf); hn = max(abs(emin - eref), abs(emax - eref))
    res = dict(e0=S.e0, emin=emin, emax=emax, dt=dt, refs={})
    for name, phi in references(key, S, f, sstar, s10).items():
        v = phi.ravel(); v = v / np.linalg.norm(v)
        if np.iscomplexobj(v):
            Hc = lambda x: Hv(x.real) + 1j * Hv(x.imag)
        else: Hc = Hv
        E, w, E2, w2 = lanczos_measure(Hc, v, m, check=MCHK)
        tt = np.arange(max(NS)) * max(DTF) * dt                        # all times used
        d1 = np.abs(np.exp(-1j * np.outer(tt, E)) @ w - np.exp(-1j * np.outer(tt, E2)) @ w2).max()
        d2 = np.abs(np.exp(-1j * np.outer(tt, E)) @ (w * (E - eref)) - np.exp(-1j * np.outer(tt, E2)) @ (w2 * (E2 - eref))).max()
        print(f"{key} {name}: quadrature check, max |S({m})-S({MCHK})| {d1:.1e}, max |h({m})-h({MCHK})| {d2:.1e}, lowest node - E0 {E.min()-S.e0:.1e}", flush=True)
        p0 = float(abs(np.vdot(S.c0.ravel(), v)) ** 2)
        byf = {}
        for fac in DTF:
            rows, best, nmin = pipeline(E, w, S.e0, eref, fac * dt, hn); byf[fac] = dict(rows=rows, best_shots=best, n_min=nmin)
            print(f"{key} {name:12s} p0 {p0:.3f} dt x{fac:<2d} | " + " ".join(f"n{n}:{('%.1e' % r['shots']) if r['shots'] else '--'}({r['err_exact']:.1f})" for n, r in rows.items())
                  + f" | best {('%.1e' % best) if best else 'not reached'} ({time.time()-t0:.0f}s)", flush=True)
        ok = [(v["best_shots"], f_) for f_, v in byf.items() if v["best_shots"]]
        res["refs"][name] = dict(p0=p0, quad_check=dict(dS=float(d1), dh=float(d2)), by_dt=byf, best_shots=min(ok)[0] if ok else None, best_dt_factor=min(ok)[1] if ok else None)
    return res

if __name__ == "__main__":
    from exp38_p2 import Sys, geom
    from exp39_cost import Fac
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    if mode == "test":
        S = Sys(geom("chain", 6, 1.5)); N = S.c0.size
        Hd = np.array([S.Hv(e.reshape(S.shape)).ravel() for e in np.eye(N)]); ev, U = np.linalg.eigh(Hd)
        phi = S.expA(0.874, S.hf).ravel(); phi /= np.linalg.norm(phi); wex = np.abs(U.T @ phi) ** 2
        E, w = lanczos_measure(lambda v: S.Hv(v.reshape(S.shape)).ravel(), phi, 200)
        dt = np.pi / (ev[-1] - ev[0]); eref = S.E(S.hf); hn = max(abs(ev[0] - eref), abs(ev[-1] - eref))
        for n in (10, 40):
            h1, s1 = tmoments(ev, wex, n, dt, eref); h2, s2 = tmoments(E, w, n, dt, eref)
            print(f"n={n}: max|dS| {np.abs(s1 - s2).max():.2e} max|dh| {np.abs(h1 - h2).max():.2e}")
        r1 = pipeline(ev, wex, S.e0, eref, dt, hn); r2 = pipeline(E, w, S.e0, eref, dt, hn)
        print("exact measure: best", r1[1], "n_min", r1[2], "| Lanczos: best", r2[1], "n_min", r2[2]); sys.exit()
    fn = os.environ.get("OUT", "results_exp46_e2e.json")
    q45 = {}
    for g in glob.glob("results_exp45_*.json"): q45.update(json.load(open(g)))
    for key in sys.argv[2:]:
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        if key in out: continue
        if key.startswith("N2"):
            from exp42_molecules import SysA, MOLS
            atoms, ne, nc = MOLS[key]; S = SysA(atoms, ne, nc); ss = json.load(open("results_exp42_molecules.json"))[key]["s_star"]
        else:
            which = "".join(ch for ch in key.split("_")[0] if ch.isalpha()); N = int("".join(ch for ch in key.split("_")[0] if ch.isdigit()))
            R = float(key.split("_")[1]); kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
            S = Sys(geom(kind, N, R)); ss = None
            for g in glob.glob("results_exp38_*.json"):
                d = json.load(open(g))
                if key in d: ss = d[key]["s_star"]
        f = Fac(S); res = run_sys(key, S, f, ss, q45[key]["scc"]["0.1"]["s"])
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        out[key] = res; json.dump(out, open(fn, "w"), indent=1, default=float); del S, f
    print("ALLDONE")
