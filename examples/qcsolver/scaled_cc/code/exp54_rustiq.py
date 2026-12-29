"""P17: compiled CNOT counts of the sCC-ref circuits with rustiq Pauli-network synthesis (Qiskit HLS plugin,
preserve_order=True, upto_phase=True), all-to-all and linear chain, block ordering; same circuits as exp45c
(canonical orbitals, fractions 0.1, 0.2, 1.0, s of exp45) and exp52 (Pipek-Mezey orbitals for the chains, fractions
0.05, 0.1, 0.2, s of exp52). The synthesized circuit prepares the state up to a final relabeling of the qubits
(t.layout), checked by statevector for H6 (fidelity 1.0000000000 for canonical/localized, 20%/100%, full/line).
Usage: nice python3 exp54_rustiq.py <keys...> (system Python)"""
import sys, os, json, time, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import exp52_local as L
from exp52_local import localize, rotate, system
from exp39_cost import Fac
import exp45_qiskit as E

if __name__ == "__main__":
    fn = os.environ.get("OUT", "results_exp54_rustiq.json")
    q45 = {}
    for g in glob.glob("results_exp45_*.json"): q45.update(json.load(open(g)))
    l52 = {}
    for g in glob.glob("results_exp52_local_*.json"): l52.update(json.load(open(g)))
    for key in sys.argv[1:]:
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        if key in out: continue
        t0 = time.time(); S = system(key); n = S.n; res = {}
        bases = [("canon", np.eye(n), np.arange(n), ("0.1", "0.2", "1.0"))]
        if key.startswith("chain"):
            U, perm = localize(S, key); bases.append(("local", U, perm, ("0.05", "0.1", "0.2")))
        for lab, U, perm, FR in bases:
            R = rotate(S, U); L.PERM = perm; f = Fac(R); Fall = list(f.F); E.ORDER = "block"; res[lab] = {}
            for frac in FR:
                m = max(1, int(round(float(frac) * len(Fall))))
                s = q45[key]["scc"][frac]["s"] if lab == "canon" else l52[key]["rows"][frac]["s"]
                if lab == "local": assert l52[key]["rows"][frac]["m"] == m
                qc, _ = E.scc_circuit_grouped(Fall[:m], s, n, S.no, E.JW(2 * n)); r = dict(m=m, s=s)
                for line in (False, True):
                    t1 = time.time(); r["rustiq_" + ("line" if line else "full")] = E.count(qc, "rustiq", line)[0]; r["sec_" + ("line" if line else "full")] = time.time() - t1
                res[lab][frac] = r
                print(f"{key} {lab} {frac}: m {m} rustiq CX full {r['rustiq_full']} line {r['rustiq_line']} ({time.time()-t0:.0f}s)", flush=True)
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        out[key] = res; json.dump(out, open(fn, "w"), indent=1)
    print("ALLDONE")
