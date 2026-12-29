"""P11: SPA-OO reference (separable pair approximation with orbital optimization, pycmf.qcsolver.spa.SPAOO) in
place of sCC-ref, for real-time QKSD and for single-ancilla phase estimation (QCELS-type fit), at 20-24 qubits.

SPA-OO: product of pair states cos(theta_k/2)|i_k i_k> + sin(theta_k/2)|a_k a_k> in optimized orbitals; optimized
classically (polynomial cost, pycmf defaults: pairing 'pt', 12 starts, ideal statevector). Its circuit is 3 CNOTs per
pair on Jordan-Wigner qubits plus the orbital rotation (Givens network, n(n-1)/2 rotations, 2 CNOTs each for a
real rotation on adjacent qubits; not compiled here). The CI vector is built in the SPA orbitals and transformed to the
canonical MO basis (pyscf transform_ci); check: its energy equals the SPA-OO energy.

For every reference (HF, LUCJ L=4, UCC s=1, sCC exact, sCC 10% r=1, SPA-OO) the spectral measure is obtained by
Lanczos quadrature (as in exp46, m = 1100, check against 800 nodes) and saved (npz). Then
 (a) QKSD measurement count, exp46 pipeline (only SPA-OO; the others are in results_exp46_*.json);
 (b) QCELS-type phase estimation (as exp37, Ding & Lin 2023): Z(t_n) = g(t_n), t_n = n T/N, N = 200, fitted by
     r e^{-i theta t}; minimal T on a geometric grid (2..3000) with |theta - E0| < 1.6 mHa, noise-free (1 run) and with
     Gaussian noise sigma = 0.05 on Re and Im of each Z (max over 5 seeds); prior theta in [E_ref - 1.5, E_ref].
     Done with the 1100- and the 800-node measure; both are stored.
Usage: <pyCMF venv python> exp48_spa.py test | spa <keys...>   (SPA-OO states)
       <pyCMF venv python> exp48_spa.py run <keys...>             (spectral measures, QKSD, QCELS; same env as "spa",
                                                                   because the CI vector depends on the MO phases)"""
import sys, os, json, time, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from exp46_e2e import lanczos_measure, pipeline
from pyscf.fci import cistring, addons

def spa_state(S, n_starts=12, pairing="pt"):
    from pycmf.qcsolver.spa import SPAOO
    from pyscf import lib
    sp = SPAOO(S.h1, S.eri, S.ec, S.ne); sp.n_starts = n_starts; sp.pairing = pairing; sp.verbose = 0
    t0 = time.time(); sp.kernel()
    n, no = S.n, S.no; strs = cistring.make_strings(range(n), no); idx = {int(x): k for k, x in enumerate(strs)}
    V = np.zeros(S.shape); npair = len(sp.pairs)
    for m in range(2 ** npair):
        amp = 1.0; occ = 0
        for k, (i, a) in enumerate(sp.pairs):
            if (m >> k) & 1: amp *= np.sin(sp.theta[k] / 2); occ |= 1 << a
            else: amp *= np.cos(sp.theta[k] / 2); occ |= 1 << i
        V[idx[occ], idx[occ]] = amp
    Vold = addons.transform_ci(V, S.nel, sp.u.T)
    Vold = Vold / np.linalg.norm(Vold)
    info = dict(e_spa=float(sp.e_tot), e_check=S.E(Vold), converged=bool(sp.converged), pairs=[list(map(int, p)) for p in sp.pairs],
                theta=[float(x) for x in sp.theta], npair=npair, sec=time.time() - t0)
    return Vold, info

def qcels(E, w, T, N, sig, rng):
    t = np.arange(1, N + 1) * T / N; Z = np.exp(-1j * np.outer(t, E)) @ w
    if sig > 0: Z = Z + sig * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    Eref = float(w @ E); L = lambda th: -abs(np.mean(Z * np.exp(1j * th * t)))
    grid = np.arange(Eref - 1.5, Eref + 1e-9, min(2e-3, 0.25 / T)); v = [L(g) for g in grid]; g0 = grid[int(np.argmin(v))]
    return minimize_scalar(L, bounds=(g0 - 0.5 / T - 2e-3, g0 + 0.5 / T + 2e-3), method="bounded").x
TS = np.round(np.geomspace(2, 3000, 40), 2); NQ = 200
def qcels_T(E, w, e0):
    out = {}
    for sig in (0.0, 0.05):
        Tneed = None
        for T in TS:
            errs = [abs(qcels(E, w, T, NQ, sig, np.random.default_rng(k)) - e0) for k in range(5 if sig else 1)]
            if max(errs) < 1.6e-3: Tneed = float(T); break
        out[str(sig)] = Tneed
    return out

def load(key):
    from exp38_p2 import Sys, geom
    if key.startswith("N2"):
        from exp42_molecules import SysA, MOLS
        atoms, ne, nc = MOLS[key]; return SysA(atoms, ne, nc)
    which = "".join(ch for ch in key.split("_")[0] if ch.isalpha()); N = int("".join(ch for ch in key.split("_")[0] if ch.isdigit()))
    R = float(key.split("_")[1]); kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
    return Sys(geom(kind, N, R))

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pairing":              # sensitivity of SPA-OO to the pairing rule and the number of starts (venv)
        for key in sys.argv[2:]:
            S = load(key)
            for pr, ns in (("pt", 12), ("best", 12), ("doci", 12), ("pt", 40)):
                try:
                    V, info = spa_state(S, ns, pr)
                    print(f"{key} pairing {pr} starts {ns}: ov {abs(np.vdot(S.c0.ravel(), V.ravel()))**2:.3f} E-E0 {1e3*(info['e_spa']-S.e0):.1f} mHa conv {info['converged']} ({info['sec']:.0f}s)", flush=True)
                except Exception as e: print(f"{key} pairing {pr}: failed {e}", flush=True)
        sys.exit()
    if mode in ("test", "spa"):          # run with the pyCMF venv (openfermion); writes the SPA-OO state for "run"
        for key in (["chain6_1.5"] if mode == "test" else sys.argv[2:]):
            if mode == "spa" and os.path.exists(f"spa_exp48_{key}.npz"): continue
            S = load(key); V, info = spa_state(S)
            print(key, info, "| ov", abs(np.vdot(S.c0.ravel(), V.ravel())) ** 2, "| E0", S.e0, flush=True)
            if mode == "spa": np.savez_compressed(f"spa_exp48_{key}.npz", V=V, info=json.dumps(info))
            del S
        sys.exit()
    fn = os.environ.get("OUT", "results_exp48_spa.json")
    q45 = {}
    for g in glob.glob("results_exp45_*.json"): q45.update(json.load(open(g)))
    e46 = {}
    for g in glob.glob("results_exp46_[abc].json"): e46.update(json.load(open(g)))
    for key in sys.argv[2:]:
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        if key in out: continue
        t0 = time.time(); S = load(key)
        ONLY = [x for x in os.environ.get("REFS", "").split(",") if x]   # optional subset of references
        if ONLY and "SPA-OO" not in ONLY:
            Vspa = None; info = dict(e_spa=None, e_check=None, converged=None, skipped=True)
        else:
            z = np.load(f"spa_exp48_{key}.npz"); Vspa = z["V"]; info = json.loads(str(z["info"]))
        if Vspa is not None: info["e_check_run"] = S.E(Vspa); info["ov_run"] = float(abs(np.vdot(S.c0.ravel(), Vspa.ravel())) ** 2)
        if Vspa is not None and abs(info["e_check_run"] - info["e_spa"]) > 1e-6:      # MO phases must be those of the SPA step (same Python env)
            raise RuntimeError(f"{key}: SPA state energy {info['e_check_run']} != SPA-OO energy {info['e_spa']}: different MO basis")
        if Vspa is not None: print(f"{key} SPA-OO: E-E0 {1e3*(info['e_spa']-S.e0):.1f} mHa (check {1e3*(info['e_check']-S.e0):.1f}) pairs {info['npair']} conv {info['converged']} ({info['sec']:.0f}s)", flush=True)
        from exp39_cost import Fac
        from exp46_e2e import references
        ss = None
        if key.startswith("N2"): ss = json.load(open("results_exp42_molecules.json"))[key]["s_star"]
        else:
            for g in glob.glob("results_exp38_*.json"):
                d = json.load(open(g))
                if key in d: ss = d[key]["s_star"]
        f = Fac(S); refs = references(key, S, f, ss, q45[key]["scc"]["0.1"]["s"]); refs["SPA-OO"] = Vspa
        if ONLY: refs = {k_: v_ for k_, v_ in refs.items() if k_ in ONLY}
        # RCCSD does not converge for the H12 ladder and lattice: the last-iteration amplitudes depend on the
        # numerical environment, so the CCSD-based references of those systems must be run with the Python of
        # exp38/exp45/exp46 (REFS without SPA-OO), and SPA-OO with the pyCMF venv (REFS=HF,SPA-OO)
        if not getattr(S, "ccconv", True): print(f"{key}: RCCSD not converged in this environment", flush=True)
        Hv = lambda v: S.Hv(v.reshape(S.shape)).ravel()
        v46 = e46[key]; dt, eref = v46["dt"], S.E(S.hf); hn = max(abs(v46["emin"] - eref), abs(v46["emax"] - eref))
        res = dict(spa=info, refs={}); meas = {}
        for name, phi in refs.items():
            v = phi.ravel(); v = v / np.linalg.norm(v)
            Hc = (lambda x: Hv(x.real) + 1j * Hv(x.imag)) if np.iscomplexobj(v) else Hv
            E, w, E2, w2 = lanczos_measure(Hc, v, 1100, check=800)
            meas[name + "|E"] = E; meas[name + "|w"] = w; meas[name + "|E800"] = E2; meas[name + "|w800"] = w2
            p0 = float(abs(np.vdot(S.c0.ravel(), v)) ** 2); r = dict(p0=p0, E_ref=S.E(v.real) if not np.iscomplexobj(v) else float(np.real(np.vdot(v, Hc(v)))))
            r["qcels"] = qcels_T(E, w, S.e0); r["qcels_800"] = qcels_T(E2, w2, S.e0)
            if name == "SPA-OO":
                byf = {}
                for fac in (1, 2, 4, 8, 16):
                    rows, best, nmin = pipeline(E, w, S.e0, eref, fac * dt, hn); byf[fac] = dict(rows=rows, best_shots=best, n_min=nmin)
                ok = [(x["best_shots"], f_) for f_, x in byf.items() if x["best_shots"]]
                r.update(by_dt=byf, best_shots=min(ok)[0] if ok else None, best_dt_factor=min(ok)[1] if ok else None)
            res["refs"][name] = r
            print(f"{key} {name:12s} p0 {p0:.3f} E-E0 {1e3*(r['E_ref']-S.e0):7.1f} | QCELS T: noise-free {r['qcels']['0.0']} sigma .05 {r['qcels']['0.05']}"
                  f" (800 nodes: {r['qcels_800']['0.0']}, {r['qcels_800']['0.05']})" + (f" | QKSD best {r['best_shots']:.2e} (f {r['best_dt_factor']})" if r.get("best_shots") else (" | QKSD not reached" if name == "SPA-OO" else "")) + f" ({time.time()-t0:.0f}s)", flush=True)
        np.savez_compressed(f"measures_exp48_{key}{'_' + '_'.join(ONLY).replace(' ', '').replace('%', 'p').replace('=', '') if ONLY else ''}.npz", **meas)
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        out[key] = res; json.dump(out, open(fn, "w"), indent=1, default=float); del S, f
    print("ALLDONE")
