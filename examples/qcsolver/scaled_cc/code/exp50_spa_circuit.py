"""P13: compiled CNOT count of the SPA-OO reference circuit (same SPA-OO as exp48: pycmf SPAOO, pairing 'pt', 12 starts).
Circuit on 2n Jordan-Wigner qubits, block ordering (alpha p -> p, beta p -> n + p, as ffsim and exp45):
pair part, per pair (i, a): RY(theta) on a_alpha, CX(a_alpha, i_alpha), X(i_alpha), CX(i_alpha, i_beta), CX(a_alpha, a_beta)
(3 CNOT per pair, the state cos(theta/2)|i i> + sin(theta/2)|a a>), followed by the orbital rotation from the SPA-OO
orbitals to the canonical MOs (ffsim OrbitalRotationJW, Givens network). Compiled as in exp45 (Qiskit, basis
{cx, rz, sx, x}, level 2, all-to-all and linear chain). Check for small systems: statevector of the circuit equals the
CI vector of exp48 (fidelity). Run with the pyCMF venv: python exp50_spa_circuit.py <keys...>"""
import sys, os, json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import ffsim
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
from qiskit.quantum_info import Statevector
from pyscf.fci import addons, cistring
from exp48_spa import load
BASIS = ["cx", "rz", "sx", "x"]

def spa_ci(S, sp):
    n, no = S.n, S.no; strs = cistring.make_strings(range(n), no); idx = {int(x): k for k, x in enumerate(strs)}
    V = np.zeros(S.shape)
    for m in range(2 ** len(sp.pairs)):
        amp = 1.0; occ = 0
        for k, (i, a) in enumerate(sp.pairs):
            if (m >> k) & 1: amp *= np.sin(sp.theta[k] / 2); occ |= 1 << a
            else: amp *= np.cos(sp.theta[k] / 2); occ |= 1 << i
        V[idx[occ], idx[occ]] = amp
    V = addons.transform_ci(V, S.nel, sp.u.T); return V / np.linalg.norm(V)

def spa_circuit(n, pairs, theta, U):
    qc = QuantumCircuit(2 * n)
    for (i, a), t in zip(pairs, theta):
        qc.ry(float(t), a); qc.cx(a, i); qc.x(i); qc.cx(i, n + i); qc.cx(a, n + a)
    qc.append(ffsim.qiskit.OrbitalRotationJW(n, U), range(2 * n))
    return ffsim.qiskit.PRE_INIT.run(qc)

def ci_to_sv(S, V):
    strs = cistring.make_strings(range(S.n), S.no); sv = np.zeros(2 ** (2 * S.n), complex)
    for ia, sa in enumerate(strs):
        for ib, sb in enumerate(strs): sv[int(sa) + (int(sb) << S.n)] = V[ia, ib]
    return sv

if __name__ == "__main__":
    from pycmf.qcsolver.spa import SPAOO
    fn = os.environ.get("OUT", "results_exp50_spa_circuit.json")
    for key in sys.argv[1:]:
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        if key in out: continue
        t0 = time.time(); S = load(key)
        sp = SPAOO(S.h1, S.eri, S.ec, S.ne); sp.n_starts = 12; sp.verbose = 0; sp.kernel()
        V = spa_ci(S, sp); assert abs(S.E(V) - sp.e_tot) < 1e-7
        ov = float(abs(np.vdot(S.c0.ravel(), V.ravel())) ** 2); n = S.n; r = dict(ov=ov, npair=len(sp.pairs))
        U = np.array(sp.u)
        if 2 * n <= 16:                           # which matrix convention reproduces the CI vector
            ref = ci_to_sv(S, V); best = None
            for lab, M in (("u", U), ("uT", U.T)):
                f = abs(np.vdot(ref, Statevector(spa_circuit(n, sp.pairs, sp.theta, M)).data)) ** 2
                print(f"{key}: fidelity with U = {lab}: {f:.12f}", flush=True)
                if best is None or f > best[1]: best = (lab, f)
            r["check"] = dict(conv=best[0], fidelity=best[1]); M = U if best[0] == "u" else U.T
        else:
            M = U if out.get("_conv", "u") == "u" else U.T; r["check"] = dict(conv=out.get("_conv", "u"), fidelity=None)
        qc = spa_circuit(n, sp.pairs, sp.theta, M)
        for line in (False, True):
            cm = CouplingMap.from_line(2 * n) if line else None
            t = transpile(qc, basis_gates=BASIS, optimization_level=2, coupling_map=cm, seed_transpiler=1)
            r["cx_line" if line else "cx_full"] = int(t.count_ops().get("cx", 0))
        r["sec"] = time.time() - t0
        print(f"{key}: SPA-OO overlap {ov:.3f}, pairs {r['npair']}, CX full {r['cx_full']} line {r['cx_line']} ({r['sec']:.0f}s)", flush=True)
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        if "check" in r and r["check"]["fidelity"] is not None and r["check"]["fidelity"] > 0.999999: out["_conv"] = r["check"]["conv"]
        out[key] = r; json.dump(out, open(fn, "w"), indent=1)
    print("ALLDONE")
