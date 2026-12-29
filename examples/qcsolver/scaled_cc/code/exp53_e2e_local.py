"""P16: end-to-end QKSD (exp46 pipeline) and QCELS (exp48) for the pruned sCC-ref built in localized orbitals (exp52):
the m factors of largest |c| in the Pipek-Mezey basis, s from the BCH4 rule of the pruned generator, one Trotter step
of the spin-split product. Fractions given on the command line (env FRACS, default 0.05,0.1). The state is simulated
in the localized basis with the rotated Hamiltonian; spectral measure, p0 and E are basis independent. dt, E_min,
E_max are those of exp46 for the same system. Usage: nice python3 exp53_e2e_local.py <keys...> (system Python)."""
import sys, os, json, time, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from exp46_e2e import lanczos_measure, pipeline
from exp48_spa import qcels_T
from exp52_local import localize, rotate, system
from exp43_prune import bch4
from exp39_cost import Fac
import exp45_qiskit as E45

if __name__ == "__main__":
    fn = os.environ.get("OUT", "results_exp53_e2e_local.json"); FR = os.environ.get("FRACS", "0.05,0.1").split(",")
    e46 = {}
    for g in glob.glob("results_exp46_[abc].json"): e46.update(json.load(open(g)))
    l52 = {}
    for g in glob.glob("results_exp52_local_*.json"): l52.update(json.load(open(g)))
    for key in sys.argv[1:]:
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        if key in out: continue
        t0 = time.time(); S = system(key); U, perm = localize(S, key); R = rotate(S, U)
        f = Fac(R); Fall = list(f.F); v46 = e46[key]; dt, eref = v46["dt"], R.E(R.hf)
        hn = max(abs(v46["emin"] - eref), abs(v46["emax"] - eref)); Hv = lambda v: R.Hv(v.reshape(R.shape)).ravel()
        res = dict(refs={})
        for frac in FR:
            m = max(1, int(round(float(frac) * len(Fall)))); f.F = Fall[:m]; s = float(bch4(R, f.A)); f.F = Fall
            V = E45.split_product(f, Fall[:m], s); v = V.ravel() / np.linalg.norm(V)
            p0 = float(abs(np.vdot(R.c0.ravel(), v)) ** 2)
            ref52 = l52.get(key, {}).get("rows", {}).get(frac)
            if ref52: assert abs(ref52["ov"] - p0) < 1e-6 and ref52["m"] == m, (ref52["ov"], p0)
            E, w, E2, w2 = lanczos_measure(Hv, v, 1100, check=800)
            r = dict(m=m, s=s, p0=p0, E_ref=R.E(V), qcels=qcels_T(E, w, R.e0), qcels_800=qcels_T(E2, w2, R.e0))
            byf = {}
            for fac in (1, 2, 4, 8, 16):
                rows, best, nmin = pipeline(E, w, R.e0, eref, fac * dt, hn); byf[fac] = dict(rows=rows, best_shots=best, n_min=nmin)
            ok = [(x["best_shots"], f_) for f_, x in byf.items() if x["best_shots"]]
            r.update(by_dt=byf, best_shots=min(ok)[0] if ok else None, best_dt_factor=min(ok)[1] if ok else None)
            res["refs"][f"sCC-loc {frac}"] = r
            print(f"{key} sCC-loc {frac}: m {m} p0 {p0:.3f} E-E0 {1e3*(r['E_ref']-R.e0):.1f} | QCELS T {r['qcels']['0.0']} / {r['qcels']['0.05']} (800: {r['qcels_800']['0.0']} / {r['qcels_800']['0.05']})"
                  f" | QKSD best {('%.2e' % r['best_shots']) if r['best_shots'] else 'n.r.'} (f {r['best_dt_factor']}) ({time.time()-t0:.0f}s)", flush=True)
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        out[key] = res; json.dump(out, open(fn, "w"), indent=1, default=float)
    print("ALLDONE")
