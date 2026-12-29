"""P14: compiled CNOT count of the AdaSPA circuits of exp49 (SPA-OO + k ADAPT operators), H8 ladder.
Circuit on 2n JW qubits, block ordering (alpha p -> p, beta p -> n + p), in the (label-exchanged) SPA-OO orbital basis:
closed-shell determinant -> pair part (3 CNOT per pair, angle 2*theta of the pre-loaded pair generator) -> the k ADAPT
generators in order, each as ONE PauliEvolutionGate of its Jordan-Wigner image (strings of different spin components
do not all commute, so this is a first-order product per generator, the convention of the AdaSPA-SQD paper) ->
orbital rotation to the canonical MOs (ffsim OrbitalRotationJW). Compiled as exp45c (Qiskit level 2, all-to-all and
linear chain). The final-angle circuit (k = 128) is compared with the exp49 CI state by statevector (fidelity, energy).
CX counts for k < 128 use the first k operators (angles do not change the count). Run with the pyCMF venv + numba path."""
import sys, os, json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import ffsim
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import CouplingMap
from openfermion import jordan_wigner, FermionOperator
from pycmf.qcsolver import adapt as sv
from pycmf.qcsolver import spa
from exp48_spa import load
from exp49_spa_adapt import pair_generator
from exp50_spa_circuit import ci_to_sv
BASIS = ["cx", "rz", "sx", "x"]

def to_block(fop, n):
    """relabel openfermion modes 2p+s (interleaved) -> p + s n (block), then JW -> SparsePauliOp (qubit q = mode q)"""
    out = FermionOperator()
    for term, c in fop.terms.items():
        out += FermionOperator(tuple(((q // 2) + (q % 2) * n, d) for q, d in term), c)
    qo = jordan_wigner(out); labels, coeffs = [], []
    for term, c in qo.terms.items():
        s = ["I"] * (2 * n)
        for q, p in term: s[q] = p
        labels.append("".join(reversed(s))); coeffs.append(c)
    return SparsePauliOp(labels, coeffs).simplify()

def circuit(n, no, pairs, th_pairs, gens, thetas, Urot):
    qc = QuantumCircuit(2 * n)
    # closed-shell determinant of the SPA basis is |i_k i_k> for every pair; pair part as in exp50
    for (i, a), t in zip(pairs, th_pairs):
        qc.ry(float(t), a); qc.cx(a, i); qc.x(i); qc.cx(i, n + i); qc.cx(a, n + a)
    for G, t in zip(gens, thetas):
        H = (1j * G).simplify()                         # exp(t G) = exp(-i t H), H = iG Hermitian
        qc.append(PauliEvolutionGate(SparsePauliOp(H.paulis, np.real(H.coeffs)), time=float(t)), range(2 * n))
    qc.append(ffsim.qiskit.OrbitalRotationJW(n, Urot), range(2 * n))
    return ffsim.qiskit.PRE_INIT.run(qc)

if __name__ == "__main__":
    key = sys.argv[1]; R = json.load(open(f"results_exp49_{key}.json")); S = load(key); n, no = S.n, S.no; K = no
    m = spa.SPAOO(S.h1, S.eri, S.ec, S.ne); m.n_starts = 12; m.verbose = 0; m.kernel()
    assert abs(m.e_tot - R["e_spa"]) < 1e-8 and [list(p) for p in m.pairs] == R["pairs"]
    th = np.array(m.theta, float); perm = np.arange(n)
    for kk, (i, a) in enumerate(m.pairs):
        if np.sin(th[kk] / 2) ** 2 > 0.5: perm[[i, a]] = perm[[a, i]]
    Urot = np.array(m.u)[:, perm]
    # pairs in the permuted basis: orbital j of the permuted basis is orbital perm[j]; the exchanged pairs keep (i, a) labels
    gsd = sv.singlet_gsd_pool(n); pool = gsd + [pair_generator(i, a) for i, a in m.pairs]
    ops, theta = R["ops"], np.array(R["theta"]); assert ops[:K] == list(range(len(gsd), len(gsd) + K))
    th_pairs = 2 * theta[:K]; gens = [to_block(pool[o], n) for o in ops[K:]]; thg = theta[K:]
    fids = {}
    # fidelity of the final circuit (first-order product per generator) with the simulated state
    kmax = max(int(x) for x in R["snaps"]); V = np.load(f"states_exp49_{key}.npz")[f"k{kmax}"]
    for lab, M in (("u", Urot), ("uT", Urot.T)):
        sv_ = Statevector(circuit(n, no, m.pairs, th_pairs, gens, thg, M)).data; ref = ci_to_sv(S, V)
        f = abs(np.vdot(ref, sv_)) ** 2; print(f"{key} k={kmax} circuit vs simulated state ({lab}): fidelity {f:.6f}", flush=True)
        fids[lab] = float(f)
    # also check the SPA part alone (k = 0) to validate conventions
    V0 = np.load(f"states_exp49_{key}.npz")["k0"]; sv0 = Statevector(circuit(n, no, m.pairs, th_pairs, [], [], Urot)).data
    f0 = float(abs(np.vdot(ci_to_sv(S, V0), sv0)) ** 2); print(f"{key} k=0 fidelity {f0:.10f}", flush=True)
    out = dict(key=key, rows={})
    for k in sorted(int(x) for x in R["snaps"]):
        qc = circuit(n, no, m.pairs, th_pairs, gens[:k], thg[:k], Urot)
        cf = int(transpile(qc, basis_gates=BASIS, optimization_level=2, seed_transpiler=1).count_ops().get("cx", 0))
        cl = int(transpile(qc, basis_gates=BASIS, optimization_level=2, coupling_map=CouplingMap.from_line(2 * n), seed_transpiler=1).count_ops().get("cx", 0))
        out["rows"][k] = dict(cx_full=cf, cx_line=cl, ov=R["snaps"][str(k)]["ov"], e_err_mHa=R["snaps"][str(k)]["e_err_mHa"])
        print(f"{key} AdaSPA k={k:3d}: overlap {out['rows'][k]['ov']:.4f}  CX full {cf} line {cl}", flush=True)
    out["fidelity"] = fids; out["fidelity_k0"] = f0
    json.dump(out, open(f"results_exp51_{key}.json", "w"), indent=1)
