"""P8b: MPS CNOT counts of exp45 recomputed without the unitary fallback.
In exp45 the isometry synthesis failed for some tensors ("Input matrix is not unitary": a round-off failure of
the atol = 1e-8 unitarity check on intermediate single-qubit gates), and the fallback counted a full unitary
completion (an upper bound). Here that check is relaxed to atol = 1e-6 and the circuit is taken from
Isometry(V).definition directly, then transpiled exactly as in exp45
(basis cx, rz, sx, x; optimization level 2; linear chain by routing afterwards). No fallback: any failure aborts.
Usage: nice python3 exp45b_mps.py <keys...>"""
import sys, os, json, math, time, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import Isometry
from qiskit.transpiler import CouplingMap
from exp45_qiskit import jw_interleaved, mps_trunc, BASIS
assert "ffsim" not in sys.modules
# Qiskit's isometry decomposition builds intermediate single-qubit gates whose unitarity check (atol 1e-8) fails
# by round-off for some of our tensors ("Input matrix is not unitary"); relax that check to 1e-6. This only
# changes the validation tolerance, not the decomposition or its gate count.
import qiskit.quantum_info.operators.predicates as _P
_P.is_unitary_matrix.__defaults__ = (1e-05, 1e-06)

def iso_count2(A):
    r, c = A.shape; m = max(1, int(math.ceil(math.log2(r)))); k = int(math.ceil(math.log2(c))) if c > 1 else 0
    V = np.zeros((2 ** m, 2 ** k)); V[:r, :c] = A
    if 2 ** k > c:
        Q, _ = np.linalg.qr(np.hstack([V[:, :c], np.random.default_rng(0).standard_normal((2 ** m, 2 ** k - c))]))
        V = np.hstack([V[:, :c], Q[:, c:2 ** k]])
    U_, _, Wt = np.linalg.svd(V, full_matrices=False); V = U_ @ Wt
    qc = Isometry(V, 0, 0).definition
    t = transpile(qc, basis_gates=BASIS, optimization_level=2, seed_transpiler=1)
    cf = int(t.count_ops().get("cx", 0)); cl = cf
    if m > 1:
        tl = transpile(t, basis_gates=BASIS, optimization_level=2, coupling_map=CouplingMap.from_line(m), seed_transpiler=1)
        cl = int(tl.count_ops().get("cx", 0))
    return cf, cl

if __name__ == "__main__":
    from exp38_p2 import Sys, geom
    fn = os.environ.get("OUT", "results_exp45b_mps.json")
    for key in sys.argv[1:]:
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        if key in out: continue
        if key.startswith("N2"):
            import types; sys.modules.setdefault("ffsim", types.ModuleType("ffsim"))   # stub: exp42 imports exp40 (ffsim), unused here
            import exp42_molecules as e42
            atoms, ne, nc = e42.MOLS[key]; S = e42.SysA(atoms, ne, nc)
        else:
            which = "".join(ch for ch in key.split("_")[0] if ch.isalpha()); N = int("".join(ch for ch in key.split("_")[0] if ch.isdigit()))
            R = float(key.split("_")[1]); kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
            S = Sys(geom(kind, N, R))
        assert "ffsim" not in sys.modules or not hasattr(sys.modules["ffsim"], "UCJOpSpinBalanced")
        T = jw_interleaved(S); res = {}
        for D in (8, 16, 32):
            t0 = time.time(); fid, As = mps_trunc(T, S.n, D); cs = [iso_count2(A) for A in As]
            res[D] = dict(ov=fid, cx_full=sum(c[0] for c in cs), cx_line=sum(c[1] for c in cs), bonds=[A.shape[1] for A in As])
            print(f"{key} MPS D{D}: ov {fid:.3f} CX full {res[D]['cx_full']} line {res[D]['cx_line']} ({time.time()-t0:.0f}s)", flush=True)
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        out[key] = res; json.dump(out, open(fn, "w"), indent=1); del S, T
    print("ALLDONE")
