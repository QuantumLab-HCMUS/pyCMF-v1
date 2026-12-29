"""P7: (a) cheaper sCC-ref circuits by pruning; (b) does scaling also rescue the full UCJ ansatz?
(a) keep the m factors with the largest |c_x| (m = fraction f of all factors, f in 0.05, 0.1, 0.2, 0.4, 1);
    s from the BCH4 rule applied to the pruned generator A_m (moments as in exp39b, with A_m), state = one Trotter
    step (r = 1) of the pruned product at that s. CNOT = sum of driver_cnots of the kept factors (exp39 convention).
(b) full UCJ from CCSD (ffsim, all interaction pairs, all double-factorization terms) with t1, t2 scaled by s;
    s chosen by exact classical minimization of the UCJ energy on [0, 1.5]; s = 1 is exp40.
Usage: nice python3 exp43_prune.py"""
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from exp38_p2 import Sys, geom
from exp39_cost import Fac
from exp40_lucj import lucj_state, ovl
from costs import driver_cnots

def bch4(S, Aop):
    u = [S.hf.copy()]
    for q in range(4): u.append(Aop(u[-1]))
    Hu = [S.Hv(x) for x in u]; G = lambda p, q: (-1) ** p * float(np.vdot(u[p], Hu[q]))
    c = [sum(math.comb(k, j) * (-1) ** (k - j) * G(k - j, j) for j in range(k + 1)) for k in range(5)]
    return minimize_scalar(lambda x: sum(c[k] * x ** k / math.factorial(k) for k in range(5)), bounds=(0, 1.5), method="bounded").x

if __name__ == "__main__":
    out = {}; fn = "results_exp43_prune.json"
    try: out = json.load(open(fn))
    except Exception: pass
    for which, R, N in [("chain", 1.5, 8), ("ladder", 1.5, 8), ("chain", 1.5, 10), ("ladder", 1.5, 10),
                        ("chain", 1.5, 12), ("ladder", 1.5, 12), ("lattice", 1.5, 12)]:
        key = f"{which}{N}_{R}"
        if key in out: continue
        t0 = time.time(); kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
        S = Sys(geom(kind, N, R)); f = Fac(S); Fall = list(f.F); res = dict(prune={})
        for frac in (0.05, 0.1, 0.2, 0.4, 1.0):
            m = max(1, int(round(frac * len(Fall)))); f.F = Fall[:m]
            s = bch4(S, f.A); v = f.trotter(s, 1)
            res["prune"][frac] = dict(m=m, s=float(s), cnot=int(sum(driver_cnots(l, S.n) for c, l in f.F)), ov=S.ov(v), de=1e3 * (S.E(v) - S.e0))
        f.F = Fall
        so = minimize_scalar(lambda x: S.E(lucj_state(S, x, None, (None, None))[0]), bounds=(0, 1.5), method="bounded", options=dict(xatol=2e-3)).x
        vs, _ = lucj_state(S, so, None, (None, None)); v1, _ = lucj_state(S, 1.0, None, (None, None))
        res["ucj"] = dict(ov_s1=ovl(S, v1), s_opt=float(so), ov_sopt=ovl(S, vs), de_sopt=1e3 * (S.E(vs) - S.e0))
        res["sec"] = time.time() - t0; out[key] = res; json.dump(out, open(fn, "w"), indent=1)
        print(f"{key:13s} prune " + " ".join(f"{k}:{x['m']}f s{x['s']:.2f} ov {x['ov']:.3f}@{x['cnot']}" for k, x in res["prune"].items()) +
              f" | UCJ full s=1 {res['ucj']['ov_s1']:.3f} s={so:.2f} {res['ucj']['ov_sopt']:.3f} ({res['sec']:.0f}s)", flush=True)
    print("ALLDONE")
