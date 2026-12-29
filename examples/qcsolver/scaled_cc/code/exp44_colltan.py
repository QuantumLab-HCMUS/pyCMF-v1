"""P8: collective tangent rule  s_ct = arctan(Lambda)/Lambda,  Lambda = ||T|HF>||  (no BCH moments needed).
Derivation: linearized CC gives |HF> + Lambda|chi>, |chi> = T|HF>/Lambda; the unitary rotates |HF> towards |chi>
by the angle s Lambda (two-dimensional picture), so tan(s Lambda) = Lambda.  For RCCSD (spin-free amplitudes)
  Lambda^2 = 2 sum_ia t1_ia^2 + sum_ijab t2_ijab (2 t2_ijab - t2_ijba)       (checked against ||Av(HF)||).
For every exp38 system and every exp42 molecule: Lambda, s_ct, and overlap / energy error of exp(s_ct A)|HF>,
compared with s* and s_BCH4 (from the earlier JSON files).
Usage: nice python3 exp44_colltan.py [h|mol] [key ...]"""
import sys, json, math, glob, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from exp38_p2 import Sys, geom

def lam(S):
    t1, t2 = S.t1, S.t2
    return float(np.sqrt(2 * (t1 ** 2).sum() + np.einsum("ijab,ijab->", t2, 2 * t2 - t2.transpose(0, 1, 3, 2))))

def J(pat):
    d = {}
    for fn in glob.glob(pat):
        if "test" not in fn: d.update(json.load(open(fn)))
    return d

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "h"; only = sys.argv[2:]
    import os; fn = os.environ.get("OUT", f"results_exp44_colltan_{mode}.json")
    try: out = json.load(open(fn))
    except Exception: out = {}
    if mode == "h":
        ref = J("results_exp38_*.json"); bch = json.load(open("results_exp39b_bch.json"))
        todo = [(f"{w}{N}_{R}", w, R, N) for w, R, Ns in (("chain", 1.5, (4, 6, 8, 10, 12)), ("ladder", 1.5, (4, 6, 8, 10, 12)),
                                                          ("lattice", 1.5, (12,)), ("chain", 1.0, (4, 6, 8, 10, 12))) for N in Ns]
    else:
        from exp42_molecules import SysA, MOLS
        ref = json.load(open("results_exp42_molecules.json")); bch = None; todo = [(k, None, None, None) for k in MOLS]
    for key, w, R, N in todo:
        if key in out or (only and key not in only): continue
        t0 = time.time()
        if mode == "h":
            kind = "chain" if w == "chain" else (2, N // 2) if w == "ladder" else (3, N // 3); S = Sys(geom(kind, N, R))
        else:
            S = SysA(*MOLS[key])
        L = lam(S); chk = float(np.linalg.norm(S.Av(S.hf))); s = math.atan(L) / L; v = S.expA(s, S.hf)
        r = dict(Lambda=L, Lambda_check=chk, s_ct=s, ov_ct=S.ov(v), de_ct=1e3 * (S.E(v) - S.e0), s_star=ref[key]["s_star"], ov_ss=ref[key]["ov_ss"],
                 s_bch4=(bch[key]["s_bch4"] if bch else ref[key]["s_bch4"]), ov_bch4=(bch[key]["ov_bch4"] if bch else ref[key]["ov_bch4"]), sec=time.time() - t0)
        out[key] = r; json.dump(out, open(fn, "w"), indent=1)
        print(f"{key:13s} Lambda {L:.3f} (check {chk:.3f}) s_ct {s:.3f} ov {r['ov_ct']:.3f} dE {r['de_ct']:.1f} | s* {r['s_star']:.3f} ov {r['ov_ss']:.3f} | "
              f"BCH4 {r['s_bch4']:.3f} ov {r['ov_bch4']:.3f} ({r['sec']:.0f}s)", flush=True)
    print("ALLDONE")
