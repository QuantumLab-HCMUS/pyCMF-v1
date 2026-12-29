"""P4: LUCJ with CCSD-derived parameters (ffsim, the construction used in SQD) vs sCC-ref, same systems as exp39.

LUCJ (spin-balanced): ffsim.UCJOpSpinBalanced.from_t_amplitudes(s*t2, t1=s*t1, n_reps=L, interaction_pairs=square)
  square layout: alpha-alpha pairs (p, p+1), alpha-beta pairs (p, p)  (Motta et al., Chem. Sci. 2023).
  Unscaled (s = 1, the standard SQD construction) and scaled (s chosen by exact classical minimization of the
  LUCJ energy on [0, 1.5]; this is a classical cost, no device scan). n_reps L = 1, 2, 4.
  Full UCJ (all pairs, L = number of double-factorization terms) is reported as an overlap reference only.
CNOT estimate (JW, alpha and beta chains, nearest-neighbour Givens rotations, CPhase = 2 CNOT, Givens = 2 CNOT):
  first orbital rotation acting on HF: no*nv Givens per spin; each further orbital rotation (L of them, adjacent
  e^{-K_m} e^{K_{m+1}} and the final t1 rotation merged): n(n-1)/2 Givens per spin;
  each diagonal-Coulomb layer: 2(n-1) alpha-alpha + n alpha-beta CPhase gates.
  C = 2 * [2 no nv + 2 L n(n-1)/2] + 2 * L * (2(n-1) + n).
Overlaps with the PySCF FCI vector (ffsim uses the PySCF string addressing; checked by comparing energies).
Usage: nice python3 exp40_lucj.py [test|run]"""
import sys, json, time, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np, ffsim
from scipy.optimize import minimize_scalar
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from exp38_p2 import Sys, geom

def lucj_state(S, s, L, pairs):
    op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(s * S.t2, t1=s * S.t1, n_reps=L, interaction_pairs=pairs)
    v = ffsim.hartree_fock_state(S.n, S.nel)
    v = ffsim.apply_unitary(v, op, norb=S.n, nelec=S.nel)
    return v.reshape(S.shape), op.n_reps

def cnot_lucj(n, no, L):
    nv = n - no; return 2 * (2 * no * nv + 2 * L * n * (n - 1) // 2) + 2 * L * (2 * (n - 1) + n)

def ovl(S, v): return float(abs(np.vdot(S.c0, v)) ** 2 / np.real(np.vdot(v, v)))

def run(label, coords):
    t0 = time.time(); S = Sys(coords); n = S.n
    sq = ([(p, p + 1) for p in range(n - 1)], [(p, p) for p in range(n)])
    res = dict(N=len(coords), n=n, ccsd_conv=bool(S.ccconv), lucj={})
    for L in (1, 2, 4):
        v1, _ = lucj_state(S, 1.0, L, sq)
        f = lambda s: S.E(lucj_state(S, s, L, sq)[0])
        sopt = minimize_scalar(f, bounds=(0.0, 1.5), method="bounded", options=dict(xatol=2e-3)).x
        vs, _ = lucj_state(S, sopt, L, sq)
        res["lucj"][L] = dict(cnot=cnot_lucj(n, S.no, L), ov_s1=ovl(S, v1), de_s1=1e3 * (S.E(v1) - S.e0),
                              s_opt=float(sopt), ov_sopt=ovl(S, vs), de_sopt=1e3 * (S.E(vs) - S.e0))
    vf, Lf = lucj_state(S, 1.0, None, (None, None)); res["ucj_full"] = dict(n_reps=int(Lf), ov=ovl(S, vf), de=1e3 * (S.E(vf) - S.e0))
    res["sec"] = time.time() - t0
    print(f"{label:16s} " + " | ".join(f"LUCJ L{L} @{x['cnot']}: s=1 ov {x['ov_s1']:.3f} dE {x['de_s1']:.0f}; s={x['s_opt']:.2f} ov {x['ov_sopt']:.3f} dE {x['de_sopt']:.0f}"
          for L, x in res["lucj"].items()) + f" | UCJ full (L={Lf}) ov {res['ucj_full']['ov']:.3f} ({res['sec']:.0f}s)", flush=True)
    return res

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    if mode == "test":
        S = Sys(geom("chain", 6, 1.5)); sq = ([(p, p + 1) for p in range(S.n - 1)], [(p, p) for p in range(S.n)])
        v, _ = lucj_state(S, 1.0, 2, sq)
        ham = ffsim.MolecularHamiltonian(S.h1, S.eri, constant=S.ec); Hop = ffsim.linear_operator(ham, norb=S.n, nelec=S.nel)
        vf = v.ravel(); print("energy pyscf", S.E(v), "ffsim", float(np.real(np.vdot(vf, Hop @ vf))), "| ov", ovl(S, v), "| HF ov", ovl(S, S.hf))
        sys.exit()
    out = {}; fn = "results_exp40_lucj.json"
    try: out = json.load(open(fn))
    except Exception: pass
    for which, R, N in [("chain", 1.5, 8), ("ladder", 1.5, 8), ("chain", 1.5, 10), ("ladder", 1.5, 10), ("chain", 1.0, 10),
                        ("chain", 1.5, 12), ("ladder", 1.5, 12), ("lattice", 1.5, 12), ("chain", 1.0, 12)]:
        key = f"{which}{N}_{R}"
        if key in out: continue
        kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
        out[key] = run(f"H{N} {which} {R}", geom(kind, N, R)); json.dump(out, open(fn, "w"), indent=1)
    print("ALLDONE")
