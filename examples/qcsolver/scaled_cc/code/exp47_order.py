"""P10: sCC-ref compiled CNOT counts with interleaved qubit ordering (alpha_p -> 2p, beta_p -> 2p+1) instead of
block ordering (exp45). Same circuits otherwise (spin-split singlet factors, JW, default Pauli-network synthesis,
Qiskit transpile level 2, all-to-all and linear chain with SABRE). The prepared state is the same physical state
(checked for H6 by statevector against the CI split product mapped to the interleaved JW basis).
Usage: nice python3 exp47_order.py test | run <keys...>"""
import sys, os, json, time, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import exp45_qiskit as E
E.ORDER = "inter"
from qiskit.quantum_info import Statevector

def ci_to_sv_inter(S, V):
    from pyscf.fci import cistring
    n = S.n; strs = cistring.make_strings(range(n), S.no); sv = np.zeros(2 ** (2 * n), complex)
    bits = [[(int(x) >> p) & 1 for p in range(n)] for x in strs]
    for ia, A in enumerate(bits):
        above = [sum(A[q + 1:]) for q in range(n)]
        for ib, B in enumerate(bits):
            idx = sum(A[p] << (2 * p) for p in range(n)) + sum(B[p] << (2 * p + 1) for p in range(n))
            sgn = -1 if sum(B[q] * above[q] for q in range(n)) % 2 else 1
            sv[idx] = sgn * V[ia, ib]
    return sv

if __name__ == "__main__":
    from exp38_p2 import Sys, geom
    from exp39_cost import Fac
    mode = sys.argv[1]
    if mode == "test":
        S = Sys(geom("chain", 6, 1.5)); f = Fac(S); n = S.n; jw = E.JW(2 * n); s = 0.874
        qc, comps = E.scc_circuit(f.F, s, n, S.no, jw); V = E.split_product(f, f.F, s)
        cx, t = E.count(qc, "default", False); sv = Statevector(t).data; ref = ci_to_sv_inter(S, V)
        print(f"H6 interleaved: CX {cx} | fidelity(compiled, CI split product) = {abs(np.vdot(ref, sv))**2:.15f}"); sys.exit()
    fn = os.environ.get("OUT", "results_exp47_order.json")
    q45 = {}
    for g in glob.glob("results_exp45_*.json"): q45.update(json.load(open(g)))
    for key in sys.argv[2:]:
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        if key in out: continue
        if key.startswith("N2"):
            import types; sys.modules.setdefault("ffsim", types.ModuleType("ffsim"))
            from exp42_molecules import SysA, MOLS
            atoms, ne, nc = MOLS[key]; S = SysA(atoms, ne, nc)
        else:
            which = "".join(ch for ch in key.split("_")[0] if ch.isalpha()); N = int("".join(ch for ch in key.split("_")[0] if ch.isdigit()))
            R = float(key.split("_")[1]); kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
            S = Sys(geom(kind, N, R))
        f = Fac(S); n = S.n; jw = E.JW(2 * n); Fall = list(f.F); res = {}
        for frac in ("0.1", "0.2", "1.0"):
            m = max(1, int(round(float(frac) * len(Fall)))); sv_ = q45[key]["scc"][frac]["s"]
            t0 = time.time(); qc, _ = E.scc_circuit(Fall[:m], sv_, n, S.no, jw)
            cf, _ = E.count(qc, "default", False); cl, _ = E.count(qc, "default", True)
            b = q45[key]["scc"][frac]
            res[frac] = dict(m=m, s=sv_, cx_full=cf, cx_line=cl, block_full=b["cx_full"], block_line=b["cx_line"])
            print(f"{key} frac {frac}: interleaved CX full {cf} line {cl} | block full {b['cx_full']} line {b['cx_line']} ({time.time()-t0:.0f}s)", flush=True)
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        out[key] = res; json.dump(out, open(fn, "w"), indent=1); del S, f
    print("ALLDONE")
