"""P8c: recount of the sCC-ref CNOTs of exp45 with one PauliEvolutionGate per spin component (scc_circuit_grouped)
instead of one per Pauli string. Same factors, same s, same state (checked by statevector for H6, block and
interleaved ordering); block ordering (as exp45) and interleaved ordering (as exp47), all-to-all and linear chain.
Usage: nice python3 exp45c_recount.py test | run <keys...>"""
import sys, os, json, time, glob, types, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import exp45_qiskit as E
from qiskit.quantum_info import Statevector
from exp47_order import ci_to_sv_inter

def system(key):
    from exp38_p2 import Sys, geom
    if key.startswith("N2"):
        sys.modules.setdefault("ffsim", types.ModuleType("ffsim"))
        from exp42_molecules import SysA, MOLS
        atoms, ne, nc = MOLS[key]; return SysA(atoms, ne, nc)
    which = "".join(ch for ch in key.split("_")[0] if ch.isalpha()); N = int("".join(ch for ch in key.split("_")[0] if ch.isdigit()))
    R = float(key.split("_")[1]); kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
    return Sys(geom(kind, N, R))

if __name__ == "__main__":
    from exp39_cost import Fac
    mode = sys.argv[1]
    if mode == "test":
        S = system("chain6_1.5"); f = Fac(S); n = S.n
        for order in ("block", "inter"):
            E.ORDER = order; jw = E.JW(2 * n)
            for frac in (0.2, 1.0):
                m = max(1, int(round(frac * len(f.F)))); V = E.split_product(f, f.F[:m], 0.874)
                ref = E.ci_to_sv(S, V) if order == "block" else ci_to_sv_inter(S, V)
                qc, comps = E.scc_circuit_grouped(f.F[:m], 0.874, n, S.no, jw)
                cx, t = E.count(qc, "default", False); fid = abs(np.vdot(ref, Statevector(t).data)) ** 2
                print(f"H6 chain 1.5 {order} frac {frac}: gates {len(comps)} CX {cx} (level 3: {E.count(qc, 'default', False, 3)[0]}) | fidelity with CI split product {fid:.12f}", flush=True)
        sys.exit()
    fn = os.environ.get("OUT", "results_exp45c.json")
    q45 = {}
    for g in glob.glob("results_exp45_*.json"): q45.update(json.load(open(g)))
    for key in sys.argv[2:]:
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        if key in out: continue
        S = system(key); f = Fac(S); n = S.n; Fall = list(f.F); res = {}
        for frac in ("0.1", "0.2", "1.0"):
            m = max(1, int(round(float(frac) * len(Fall)))); sv_ = q45[key]["scc"][frac]["s"]; r = dict(m=m, s=sv_)
            for order in ("block", "inter"):
                E.ORDER = order; jw = E.JW(2 * n); t0 = time.time()
                qc, comps = E.scc_circuit_grouped(Fall[:m], sv_, n, S.no, jw)
                r[order] = dict(gates=len(comps), cx_full=E.count(qc, "default", False)[0], cx_line=E.count(qc, "default", True)[0], sec=time.time() - t0)
            o = q45[key]["scc"][frac]
            print(f"{key} frac {frac}: block CX full {r['block']['cx_full']} line {r['block']['cx_line']} | inter full {r['inter']['cx_full']} line {r['inter']['cx_line']} | exp45 per-string full {o['cx_full']} line {o['cx_line']}", flush=True)
            res[frac] = r
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        out[key] = res; json.dump(out, open(fn, "w"), indent=1); del S, f
    print("ALLDONE")
