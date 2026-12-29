"""P3b: does the classical BCH rule for s still work at H8-H12?  For every exp38 system: moments
c_k = <HF| ad_A^k(H) |HF>, k <= 6 (A = T - T^dag, exp38 Av), via u_q = A^q|HF>:
  <HF|A^p H A^q|HF> = (-1)^p <u_p|H|u_q>,   ad_A^k(H) = sum_j C(k,j) (-1)^j A^(k-j) H A^j   (ad_A X = [X, A]... see sign check)
E_K(s) = sum_{k<=K} c_k s^k / k!  minimized on [0, 1.5] -> s_BCH4, s_BCH6. Sign convention checked against the exact
E(s) = <HF|e^{-sA} H e^{sA}|HF> by comparing E_6(s) with E(s) at small s.
Reported: s_BCH4, s_BCH6, s* (exp38), and the exact-exponential overlap and energy error at s_BCH4 and s_BCH6.
Usage: nice python3 exp39b_bch.py"""
import sys, json, math, time, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from exp38_p2 import Sys, geom

def moments(S, K=6):
    u = [S.hf.copy()]
    for q in range(K): u.append(S.Av(u[-1]))
    Hu = [S.Hv(x) for x in u]
    G = lambda p, q: (-1) ** p * float(np.vdot(u[p], Hu[q]))      # <HF|A^p H A^q|HF>
    # E(s) = <HF| e^{-sA} H e^{sA} |HF>, (e^{sA})^dag = e^{-sA}: d^k/ds^k at 0 = sum_j C(k,j) <HF|(-A)^(k-j) H A^j|HF>
    return [sum(math.comb(k, j) * (-1) ** (k - j) * G(k - j, j) for j in range(k + 1)) for k in range(K + 1)]

def sstar_of(key):
    for fn in glob.glob("results_exp38_*.json"):
        d = json.load(open(fn))
        if key in d: return d[key]
    return None

if __name__ == "__main__":
    out = {}; fn = "results_exp39b_bch.json"
    try: out = json.load(open(fn))
    except Exception: pass
    todo = [("chain", 1.5, N) for N in (4, 6, 8, 10, 12)] + [("chain", 1.0, N) for N in (4, 6, 8, 10, 12)] + \
           [("ladder", 1.5, N) for N in (4, 6, 8, 10, 12)] + [("lattice", 1.5, 12)]
    for which, R, N in todo:
        key = f"{which}{N}_{R}"
        if key in out: continue
        t0 = time.time(); kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
        S = Sys(geom(kind, N, R)); c = moments(S); ref = sstar_of(key)
        e_small = S.E(S.expA(0.1, S.hf)); e6_small = sum(c[k] * 0.1 ** k / math.factorial(k) for k in range(7))
        r = dict(c=c, check_small_s=1e3 * (e6_small - e_small), s_star=ref["s_star"] if ref else None)
        for K in (4, 6):
            s = minimize_scalar(lambda x: sum(c[k] * x ** k / math.factorial(k) for k in range(K + 1)), bounds=(0, 1.5), method="bounded").x
            v = S.expA(s, S.hf); r[f"s_bch{K}"] = float(s); r[f"ov_bch{K}"] = S.ov(v); r[f"de_bch{K}"] = 1e3 * (S.E(v) - S.e0)
        r["sec"] = time.time() - t0; out[key] = r; json.dump(out, open(fn, "w"), indent=1)
        print(f"{key:14s} s* {r['s_star']:.3f} | BCH4 s {r['s_bch4']:.3f} ov {r['ov_bch4']:.3f} dE {r['de_bch4']:.1f} | BCH6 s {r['s_bch6']:.3f} "
              f"ov {r['ov_bch6']:.3f} dE {r['de_bch6']:.1f} | ov(s*) {ref['ov_ss']:.3f} | check {r['check_small_s']:.2e} mHa ({r['sec']:.0f}s)", flush=True)
    print("ALLDONE")
