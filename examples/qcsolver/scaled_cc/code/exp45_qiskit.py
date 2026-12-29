"""P8: compiled CNOT counts (Qiskit) for the references compared in the manuscript, replacing the CNOT model.

sCC-ref: one Trotter step (r = 1) of the singlet factors exp(theta_x K_x), each split into its spin-orbital
  components K_x = sum_c K_x^(c) (alpha-alpha, beta-beta, alpha-beta, beta-alpha parts of E_ai E_bj - h.c.; alpha
  and beta parts of E_ai - E_ia), applied in the order of exp39 (factors by |c_x|). Each component is mapped with
  Jordan-Wigner (block ordering: alpha p -> qubit p, beta p -> qubit n + p); its Pauli strings commute, so
  exp(theta K^(c)) = PauliEvolutionGate(i K^(c), theta) is exact. The whole step is ONE PauliEvolutionGate over the
  ordered list of Pauli terms (Lie-Trotter, 1 rep = the ordered product, exact), synthesized with Qiskit's default
  Pauli-network synthesis or with rustiq (preserve_order), then transpiled to {cx, rz, sx, x}.
  The prepared state is the split product; its ground-state overlap is computed exactly in the PySCF CI space
  (Fac with spin-resolved excitation operators) and checked against a statevector simulation of the compiled
  circuit for small systems.
LUCJ: ffsim UCJOpSpinBalancedJW (square layout, CCSD parameters, L = 1, 2, 4) + PrepareHartreeFockJW, decomposed
  with ffsim.qiskit.PRE_INIT and transpiled.
MPS(D): left-canonical MPS of the ground state in the Jordan-Wigner qubit basis with interleaved site ordering
  (site p = qubits alpha_p, beta_p), sequential SVD truncation to bond dimension D; each site tensor is an
  isometry from log2 D_l to log2 D_l + 2 qubits, synthesized with qiskit Isometry and transpiled.
Connectivity: all-to-all ("full") and a linear chain of 2n qubits ("line", SABRE routing).
Usage: nice python3 exp45_qiskit.py test | run <keys...>"""
import sys, os, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.synthesis import LieTrotter
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.passes.synthesis.high_level_synthesis import HLSConfig

BASIS = ["cx", "rz", "sx", "x"]

def ann(p, nq):
    return SparsePauliOp.from_sparse_list([("Z" * p + "X", list(range(p + 1)), 0.5), ("Z" * p + "Y", list(range(p + 1)), 0.5j)], nq)

class JW:
    def __init__(self, nq):
        self.nq = nq; self.a = [ann(p, nq) for p in range(nq)]; self.ad = [x.adjoint() for x in self.a]
    def E(self, p, q):                      # a^+_p a_q
        return self.ad[p].dot(self.a[q])

def components(lab, n):
    """spin components of a singlet factor: list of (spin tuple, generator pieces) in a fixed order"""
    if lab[0] == "S":
        _, a, i = lab; return [("a", a, i), ("b", a, i)]
    _, a, i, b, j = lab
    return [(s, t, a, i, b, j) for s, t in (("a", "a"), ("b", "b"), ("a", "b"), ("b", "a"))]

ORDER = "block"          # qubit ordering: "block" (alpha 0..n-1, beta n..2n-1) or "inter" (alpha_p -> 2p, beta_p -> 2p+1)
def qidx(p, s, n):
    if ORDER == "inter": return 2 * p + (1 if s == "b" else 0)
    return p + (n if s == "b" else 0)

def comp_pauli(c, n, jw):
    q = lambda p, s: qidx(p, s, n)
    if len(c) == 3:
        s, a, i = c; T = jw.E(q(a, s), q(i, s))
    else:
        s, t, a, i, b, j = c; T = jw.E(q(a, s), q(i, s)).dot(jw.E(q(b, t), q(j, t)))
    K = (T - T.adjoint()).simplify(atol=1e-12)
    if len(K) == 0 or np.allclose(K.coeffs, 0): return None
    return (1j * K).simplify(atol=1e-12)            # Hermitian G with exp(theta K) = exp(-i theta G)? see sign below

def scc_circuit(F, s, n, no, jw):
    """F: list of (c, label). Returns (circuit, list of (theta, component))."""
    terms, comps = [], []
    for c, lab in F:
        th = s * c
        for cp in components(lab, n):
            G = comp_pauli(cp, n, jw)
            if G is None: continue
            comps.append((th, cp))
            for P, w in zip(G.paulis, G.coeffs):
                terms.append((P, float(np.real(w)) * th))
    qc = QuantumCircuit(2 * n)
    for p in range(no): qc.x(qidx(p, "a", n)); qc.x(qidx(p, "b", n))
    # exp(theta K) = exp(-i theta' G) with G = iK  ->  K = -iG, exp(theta K) = exp(-i theta G): evolution time theta
    ops = [SparsePauliOp([P], [w]) for P, w in terms]          # list form: ordered product of exponentials
    qc.append(PauliEvolutionGate(ops, time=1.0, synthesis=LieTrotter(reps=1, preserve_order=True)), range(2 * n))
    return qc, comps

def scc_circuit_grouped(F, s, n, no, jw):
    """Same state as scc_circuit, but one PauliEvolutionGate per spin component (its Pauli strings commute, so the
    gate is exact) instead of one gate per Pauli string; for a diagonal double (ai) = (bj) the identical ab and ba
    components are merged into one rotation with twice the angle. Lets the Pauli-network synthesis share CNOTs
    between the strings of a component (exp45 per-string circuits overcounted, found in a cross-check by QM)."""
    qc = QuantumCircuit(2 * n); comps = []
    for p in range(no): qc.x(qidx(p, "a", n)); qc.x(qidx(p, "b", n))
    for c, lab in F:
        th = s * c; diag = lab[0] == "D" and (lab[1], lab[2]) == (lab[3], lab[4])
        for cp in components(lab, n):
            if diag and cp[:2] == ("b", "a"): continue
            G = comp_pauli(cp, n, jw)
            if G is None: continue
            t = 2 * th if (diag and cp[:2] == ("a", "b")) else th
            comps.append((t, cp))
            qc.append(PauliEvolutionGate(SparsePauliOp(G.paulis, np.real(G.coeffs)), time=t), range(2 * n))
    return qc, comps

def count(qc, how="default", line=False, opt=2):
    hls = HLSConfig(PauliEvolution=[("rustiq", {"preserve_order": True, "upto_phase": True})]) if how == "rustiq" else None
    cm = CouplingMap.from_line(qc.num_qubits) if line else None
    t = transpile(qc, basis_gates=BASIS, optimization_level=opt, coupling_map=cm, hls_config=hls, seed_transpiler=1)
    return int(t.count_ops().get("cx", 0)), t

# ---------- CI-space split product (exact overlap of the prepared state) ----------
def split_product(f, F, s):
    S = f.S; V = S.hf.copy()
    for c, lab in F:
        th = s * c
        for cp in components(lab, S.n):
            V = exp_comp(f, th, cp, V)
    return V / np.linalg.norm(V)

def Es(f, p, q, sp, V):
    return f.M[(p, q)] @ V if sp == "a" else V @ f.MT[(p, q)]

def Kc(f, cp, V):
    if len(cp) == 3:
        s, a, i = cp; return Es(f, a, i, s, V) - Es(f, i, a, s, V)
    s, t, a, i, b, j = cp
    return Es(f, a, i, s, Es(f, b, j, t, V)) - Es(f, j, b, t, Es(f, i, a, s, V))

def exp_comp(f, th, cp, V):
    term = V.copy(); acc = V.copy()
    for k in range(1, 40):
        term = th * Kc(f, cp, term) / k; acc = acc + term
        if np.abs(term).max() < 1e-15: break
    return acc

def ci_to_sv(S, V):
    from pyscf.fci import cistring
    strs = cistring.make_strings(range(S.n), S.no); sv = np.zeros(2 ** (2 * S.n), complex)
    for ia, sa in enumerate(strs):
        for ib, sb in enumerate(strs):
            sv[int(sa) + (int(sb) << S.n)] = V[ia, ib]
    return sv

# ---------- LUCJ (ffsim) ----------
def lucj_count(S, L, line):
    import ffsim
    n = S.n; sq = ([(p, p + 1) for p in range(n - 1)], [(p, p) for p in range(n)])
    op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(S.t2, t1=S.t1, n_reps=L, interaction_pairs=sq)
    qc = QuantumCircuit(2 * n)
    qc.append(ffsim.qiskit.PrepareHartreeFockJW(n, S.nel), range(2 * n))
    qc.append(ffsim.qiskit.UCJOpSpinBalancedJW(op), range(2 * n))
    qc = ffsim.qiskit.PRE_INIT.run(qc)
    cm = CouplingMap.from_line(2 * n) if line else None
    t = transpile(qc, basis_gates=BASIS, optimization_level=2, coupling_map=cm, seed_transpiler=1)
    return int(t.count_ops().get("cx", 0))

# ---------- MPS in the interleaved JW qubit basis ----------
def jw_interleaved(S):
    """ground state as tensor T[occ_0..occ_{n-1}], occ_p = alpha_p + 2 beta_p, with the JW sign of the interleaved
    ordering (alpha_0, beta_0, alpha_1, ...) relative to the PySCF alpha-then-beta string convention"""
    from pyscf.fci import cistring
    n, no = S.n, S.no; strs = cistring.make_strings(range(n), no)
    bits = np.array([[(int(x) >> p) & 1 for p in range(n)] for x in strs])          # (nstr, n)
    above = np.array([[bits[k, q + 1:].sum() for q in range(n)] for k in range(len(strs))])   # alpha bits above q
    cnt = above @ bits.T                                                               # [ia, ib] = sum_q B_q above_A[q]
    sign = np.where(cnt % 2 == 0, 1.0, -1.0)
    occ = bits[:, None, :] + 2 * bits[None, :, :]                                      # (na, nb, n)
    idx = (occ * (4 ** np.arange(n - 1, -1, -1))).sum(-1)
    T = np.zeros(4 ** n); T[idx.ravel()] = (S.c0 * sign).ravel()
    return T

def mps_trunc(T, n, D):
    """left-to-right SVD truncation; returns (fidelity, list of left-canonical tensors A_l (Dl-1*4, Dl))"""
    As = []; M = T.reshape(4, -1); Dl = 1
    for l in range(n - 1):
        M = M.reshape(Dl * 4, -1); U, sv, Vt = np.linalg.svd(M, full_matrices=False)
        k = min(D, len(sv)); As.append(U[:, :k]); M = sv[:k, None] * Vt[:k]; Dl = k
    As.append(M.reshape(Dl * 4, 1) / np.linalg.norm(M))
    v = As[0]
    for A in As[1:]: v = (v @ A.reshape(A.shape[0] // 4, 4 * A.shape[1])).reshape(-1, A.shape[1])
    v = v.ravel(); fid = float(np.dot(v, T) ** 2 / np.dot(v, v) / np.dot(T, T))
    return fid, As

def iso_count(A, line):
    """isometry with columns = right bond (dim Dl) into rows = left bond x physical (Dl-1 * 4), padded to powers of 2"""
    from qiskit.circuit.library import Isometry
    r, c = A.shape; m = max(1, int(math.ceil(math.log2(r)))); k = int(math.ceil(math.log2(c))) if c > 1 else 0
    V = np.zeros((2 ** m, 2 ** k)); V[:r, :c] = A
    if 2 ** k > c:
        Q, _ = np.linalg.qr(np.hstack([V[:, :c], np.random.default_rng(0).standard_normal((2 ** m, 2 ** k - c))]))
        V = np.hstack([V[:, :c], Q[:, c:2 ** k]])
    U_, _, Wt = np.linalg.svd(V, full_matrices=False); V = U_ @ Wt                    # exact isometry (polar factor)
    try:
        qc = QuantumCircuit(m); qc.append(Isometry(V, 0, 0), range(m))
        t = transpile(qc, basis_gates=BASIS, optimization_level=2, seed_transpiler=1)  # synthesize unconstrained,
    except Exception as e:                                                             # fallback: full unitary completion
        from qiskit.circuit.library import UnitaryGate
        Q, _ = np.linalg.qr(np.hstack([V, np.random.default_rng(1).standard_normal((2 ** m, 2 ** m - V.shape[1]))]))
        Q[:, :V.shape[1]] = V; print(f"   isometry {V.shape} failed ({e}); counted as unitary", flush=True)
        qc = QuantumCircuit(m); qc.append(UnitaryGate(Q, check_input=False), range(m))
        t = transpile(qc, basis_gates=BASIS, optimization_level=2, seed_transpiler=1)
    if line and m > 1:                                                                 # then route on a line
        t = transpile(t, basis_gates=BASIS, optimization_level=2, coupling_map=CouplingMap.from_line(m), seed_transpiler=1)
    return int(t.count_ops().get("cx", 0))

def run_sys(key, S, f, s_full, s_pruned, r_list=(1,), mps_D=(8, 16, 32)):
    from exp43_prune import bch4
    from costs import driver_cnots
    n = S.n; jw = JW(2 * n); Fall = list(f.F); res = dict(n=n, scc={}, lucj={}, mps={})
    for frac in (0.1, 0.2, 1.0):
        m = max(1, int(round(frac * len(Fall)))); F = Fall[:m]
        if frac == 1.0: s = s_full
        elif s_pruned and str(frac) in s_pruned: s = s_pruned[str(frac)]
        else: f.F = F; s = float(bch4(S, f.A)); f.F = Fall
        t0 = time.time(); qc, comps = scc_circuit(F, s, n, S.no, jw)
        cxf, _ = count(qc, "default", False); cxl, _ = count(qc, "default", True)
        e = dict(m=m, s=s, ncomp=len(comps), model=int(sum(driver_cnots(l, n) for c, l in F)), cx_full=cxf, cx_line=cxl, r={})
        for r in (r_list if frac == 1.0 else (1,)):
            V = split_product(f, F * r, s / r); e["r"][r] = dict(ov=S.ov(V), de=1e3 * (S.E(V) - S.e0))
        e["sec"] = time.time() - t0; res["scc"][frac] = e
        print(f"{key} sCC frac {frac}: m {m} s {s:.3f} model {e['model']} CX full {cxf} line {cxl} | " +
              " ".join(f"r{r} ov {x['ov']:.3f}" for r, x in e["r"].items()) + f" ({e['sec']:.0f}s)", flush=True)
    for L in (1, 2, 4):
        res["lucj"][L] = dict(cx_full=lucj_count(S, L, False), cx_line=lucj_count(S, L, True))
        print(f"{key} LUCJ L{L}: CX full {res['lucj'][L]['cx_full']} line {res['lucj'][L]['cx_line']}", flush=True)
    T = jw_interleaved(S)
    for D in mps_D:
        t0 = time.time(); fid, As = mps_trunc(T, n, D)
        cf = sum(iso_count(A, False) for A in As); cl = sum(iso_count(A, True) for A in As)
        res["mps"][D] = dict(ov=fid, cx_full=cf, cx_line=cl, bonds=[A.shape[1] for A in As])
        print(f"{key} MPS D{D}: ov {fid:.3f} CX full {cf} line {cl} ({time.time()-t0:.0f}s)", flush=True)
    del T
    return res

if __name__ == "__main__":
    from exp38_p2 import Sys, geom
    from exp39_cost import Fac
    from costs import driver_cnots
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    if mode == "test":
        import qiskit; print("qiskit", qiskit.__version__, flush=True)
        S = Sys(geom("chain", 6, 1.5)); f = Fac(S); n = S.n; jw = JW(2 * n); s = 0.874
        for frac in (0.1, 1.0):
            m = max(1, int(round(frac * len(f.F)))); F = f.F[:m]
            qc, comps = scc_circuit(F, s, n, S.no, jw); V = split_product(f, F, s); ref = ci_to_sv(S, V)
            cx, t = count(qc, "default", False)                        # the compiled circuit whose CX are reported
            sv = Statevector(t).data
            print(f"H6 chain 1.5, frac {frac}: factors {m} components {len(comps)} CX {cx} | fidelity(compiled circuit, CI split product) = {abs(np.vdot(ref, sv))**2:.15f} | ov(split) {S.ov(V):.6f}", flush=True)
        sys.exit()
    out = {}; fn = os.environ.get("OUT", "results_exp45_qiskit.json")
    try: out = json.load(open(fn))
    except Exception: pass
    import glob
    from exp42_molecules import SysA, MOLS
    pr = json.load(open("results_exp43_prune.json")); mol = json.load(open("results_exp42_molecules.json"))
    def sstar(key):
        for g in glob.glob("results_exp38_*.json"):
            d = json.load(open(g))
            if key in d: return d[key]["s_star"]
    for key in sys.argv[2:]:
        if key in out: continue
        if key in MOLS:
            atoms, ne, nc = MOLS[key]; S = SysA(atoms, ne, nc); f = Fac(S)
            res = run_sys(key, S, f, mol[key]["s_bch4"], None, r_list=(1, 2, 4, 8))
        else:
            which = "".join(ch for ch in key.split("_")[0] if ch.isalpha()); N = int("".join(ch for ch in key.split("_")[0] if ch.isdigit()))
            R = float(key.split("_")[1]); kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
            S = Sys(geom(kind, N, R)); f = Fac(S)
            res = run_sys(key, S, f, sstar(key), {k: v["s"] for k, v in pr[key]["prune"].items()} if key in pr else None)
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        out[key] = res; json.dump(out, open(fn, "w"), indent=1); del S, f
    print("ALLDONE")
