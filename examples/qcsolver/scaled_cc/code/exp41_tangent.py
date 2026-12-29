"""P5: why s < 1.  Two-level picture: a factor K_x with K_x|HF> = lambda_x |D_x> rotates HF towards |D_x>;
linearized CC gives c_D/c_HF = c_x lambda_x, while exp(theta K_x)|HF> gives tan(theta lambda_x).  Matching the
two gives theta_x = arctan(c_x lambda_x)/lambda_x, i.e. a per-factor scale g_x = arctan(u_x)/u_x < 1, u_x = c_x lambda_x
(the tangent relation of Freericks for a single factor).
Tests, for every exp38 system:
  s_tan = sum_x u_x^2 g_x / sum_x u_x^2    (weighted mean of the per-factor scales) vs s* (exp38) and s_BCH4 (exp39b)
  per-factor tangent map: psi_tan = exp(sum_x theta_x K_x)|HF>, theta_x = arctan(u_x)/lambda_x  (no global s)
  per-factor tangent map followed by a global scale (s' minimized exactly on [0, 1.5])
Reported: s_tan, s*, max u, overlaps and energy errors of psi_tan and of psi_{s*} (exp38).
Usage: nice python3 exp41_tangent.py"""
import sys, json, math, time, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from exp38_p2 import Sys, geom
from exp39_cost import Fac

def expop(Aop, s, v, dt=0.05):
    nst = max(1, int(math.ceil(abs(s) / dt))); h = s / nst; w = v.copy()
    for _ in range(nst):
        term = w.copy(); acc = w.copy()
        for k in range(1, 14):
            term = h * Aop(term) / k; acc += term
            if np.abs(term).max() < 1e-14: break
        w = acc
    return w / np.linalg.norm(w)

def ref38(key):
    for fn in glob.glob("results_exp38_*.json"):
        d = json.load(open(fn))
        if key in d: return d[key]

if __name__ == "__main__":
    out = {}; fn = "results_exp41_tangent.json"
    try: out = json.load(open(fn))
    except Exception: pass
    todo = [("chain", 1.5, N) for N in (4, 6, 8, 10, 12)] + [("ladder", 1.5, N) for N in (4, 6, 8, 10, 12)] + \
           [("lattice", 1.5, 12)] + [("chain", 1.0, N) for N in (6, 10)]
    for which, R, N in todo:
        key = f"{which}{N}_{R}"
        if key in out: continue
        t0 = time.time(); kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
        S = Sys(geom(kind, N, R)); f = Fac(S); r38 = ref38(key)
        lam = np.array([np.linalg.norm(f.K(l, S.hf)) for c, l in f.F]); cs = np.array([c for c, l in f.F])
        u = cs * lam; g = np.where(np.abs(u) > 1e-12, np.arctan(u) / np.where(np.abs(u) > 1e-12, u, 1), 1.0)
        s_tan = float((u ** 2 * g).sum() / (u ** 2).sum())
        th = np.where(lam > 1e-12, np.arctan(u) / np.where(lam > 1e-12, lam, 1), 0.0)
        Atan = lambda V: sum(t * f.K(l, V) for t, (c, l) in zip(th, f.F) if abs(t) > 1e-12)
        vt = expop(Atan, 1.0, S.hf)
        sp = minimize_scalar(lambda x: S.E(expop(Atan, x, S.hf)), bounds=(0.3, 1.5), method="bounded", options=dict(xatol=2e-3)).x
        vts = expop(Atan, sp, S.hf)
        r = dict(s_star=r38["s_star"], s_tan=s_tan, umax=float(np.abs(u).max()), ov_ss=r38["ov_ss"], ov_s1=r38["ov_s1"],
                 ov_tan=S.ov(vt), de_tan=1e3 * (S.E(vt) - S.e0), sprime=float(sp), ov_tan_s=S.ov(vts), de_tan_s=1e3 * (S.E(vts) - S.e0),
                 sec=time.time() - t0)
        out[key] = r; json.dump(out, open(fn, "w"), indent=1)
        print(f"{key:14s} s* {r['s_star']:.3f} s_tan {s_tan:.3f} umax {r['umax']:.2f} | ov: s=1 {r['ov_s1']:.3f} s* {r['ov_ss']:.3f} "
              f"tangent {r['ov_tan']:.3f} (dE {r['de_tan']:.1f}) tangent+s'={sp:.2f} {r['ov_tan_s']:.3f} ({r['sec']:.0f}s)", flush=True)
    print("ALLDONE")
