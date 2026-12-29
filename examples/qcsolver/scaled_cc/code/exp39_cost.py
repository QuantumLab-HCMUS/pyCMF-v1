"""P3: equal-cost comparison of ground-state references for the size-scaling systems of exp38 (H8-H12, STO-3G).

sCC-ref as it is actually prepared: the r-step Trotterized product of the singlet factors exp(theta_x K_x),
K_x = tau_x - tau_x^dag, tau = E_ai (singles) or E_ai E_bj (product doubles, unordered pairs, coefficient
t2_ijab, x 1/2 if (ai) = (bj)), theta_x = s* c_x / r, factors ordered by |c_x| (as exp26b). s* is taken from the
exp38 JSON (exact line-search minimizer of E(s) for the exponential-of-sum form).
Factors act directly on the PySCF CI matrix V[alpha string, beta string]: E_pq V = M_pq V + V M_pq^T with the
sparse single-spin string maps M_pq (beta operators move a pair, so no extra sign).
CNOT of one Trotter step N_prep: costs.driver_cnots summed over factors with |c| > 1e-6 (JW, block ordering, the
convention of the manuscript); circuit = r N_prep. r_acc = smallest r in (1,2,4,8) with |E_r - E_exact| < 1.6 mHa.
Baselines at estimated CNOT cost:
  MPS(D): sequential SVD truncation of the FCI vector (exp38 mps_fid, local dimension 4 = one spatial orbital),
    prepared with one unitary per site on k_l = ceil(log2 max(D_l, D_{l+1})) + 2 qubits (D_l = bond dims);
    CNOT per unitary: upper bound (23/48) 4^k - (3/2) 2^k + 4/3 (quantum Shannon decomposition) and lower bound
    ceil((4^k - 3k - 1)/4) (Shende et al.) -- the true cost of a good MPS circuit lies in between.
  DET(k): the k largest-weight determinants of the FCI vector (oracle); overlap = sum of their weights;
    CNOT estimate k * 2n (sparse-state preparation with O(k n) CNOTs). k_match = smallest k reaching the
    overlap of the prepared sCC-ref state.
Usage: nice python3 exp39_cost.py [test|run]"""
import sys, json, math, time, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np, scipy.sparse as sp
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from pyscf.fci import cistring
from exp38_p2 import Sys, geom, mps_fid
from costs import driver_cnots

class Fac:
    def __init__(self, S):
        self.S = S; n, no = S.n, S.no
        link = cistring.gen_linkstr_index(range(n), no); na = link.shape[0]
        rows = {};
        for s0 in range(na):
            for a, i, s1, sg in link[s0]:
                rows.setdefault((a, i), []).append((s1, s0, sg))
        self.M = {}
        for (a, i), L in rows.items():
            r, c, v = zip(*L); self.M[(a, i)] = sp.csr_matrix((np.array(v, float), (r, c)), shape=(na, na))
        self.MT = {k: m.T.tocsr() for k, m in self.M.items()}
        F = []
        for i in range(no):
            for a in range(no, n):
                c = S.t1[i, a - no]
                if abs(c) > 1e-10: F.append((c, ("S", a, i)))
        singles = [(a, i) for i in range(no) for a in range(no, n)]
        for x, (a, i) in enumerate(singles):
            for (b, j) in singles[x:]:
                c = S.t2[i, j, a - no, b - no] * (0.5 if (a, i) == (b, j) else 1.0)
                if abs(c) > 1e-10: F.append((c, ("D", a, i, b, j)))
        self.F = sorted(F, key=lambda x: -abs(x[0]))
        self.nprep = sum(driver_cnots(l, n) for c, l in self.F if abs(c) > 1e-6)
    def E(self, p, q, V): return self.M[(p, q)] @ V + V @ self.MT[(p, q)]
    def K(self, lab, V):
        if lab[0] == "S":
            _, a, i = lab; return self.E(a, i, V) - self.E(i, a, V)
        _, a, i, b, j = lab
        return self.E(a, i, self.E(b, j, V)) - self.E(j, b, self.E(i, a, V))
    def A(self, V): return sum(c * self.K(l, V) for c, l in self.F)
    def expK(self, th, lab, V):
        term = V.copy(); acc = V.copy()
        for k in range(1, 30):
            term = th * self.K(lab, term) / k; acc += term
            if np.abs(term).max() < 1e-15: break
        return acc
    def trotter(self, s, r):
        V = self.S.hf.copy()
        for _ in range(r):
            for c, l in self.F: V = self.expK(s * c / r, l, V)
        return V / np.linalg.norm(V)

def mps_cnot(n, D):
    bond = [min(D, 4 ** l, 4 ** (n - l)) for l in range(n + 1)]; up = lo = 0
    for l in range(n):
        k = int(math.ceil(math.log2(max(bond[l], bond[l + 1])))) + 2 if max(bond[l], bond[l + 1]) > 1 else 2
        k = min(k, 2 * n)
        up += (23 / 48) * 4 ** k - 1.5 * 2 ** k + 4 / 3; lo += math.ceil((4 ** k - 3 * k - 1) / 4)
    return int(round(up)), int(lo)

def run(label, coords, s_star):
    t0 = time.time(); S = Sys(coords); f = Fac(S); n = S.n
    w = np.sort(np.abs(S.c0.ravel()) ** 2)[::-1]; cw = np.cumsum(w)
    ex = S.expA(s_star, S.hf); e_ex = S.E(ex); ov_ex = S.ov(ex)
    res = dict(N=len(coords), n=n, s_star=s_star, nfac=len(f.F), nprep=f.nprep, ccsd_conv=bool(S.ccconv),
               e_exact=1e3 * (e_ex - S.e0), ov_exact=ov_ex, trot={})
    for r in (1, 2, 4, 8):
        v = f.trotter(s_star, r); res["trot"][r] = dict(e=1e3 * (S.E(v) - S.e0), ov=S.ov(v), cnot=r * f.nprep)
        if abs(S.E(v) - e_ex) < 1.6e-3: break
    racc = max(int(k) for k in res["trot"]); res["r_acc"] = racc; ovs = res["trot"][racc]["ov"]
    res["mps"] = {D: dict(ov=mps_fid(S, D), cnot_up=mps_cnot(n, D)[0], cnot_lo=mps_cnot(n, D)[1]) for D in (2, 4, 8, 16, 32, 64)}
    k_match = int(np.searchsorted(cw, ovs) + 1)
    res["det"] = dict(k_match=k_match, cnot_match=k_match * 2 * n, ov_N2=float(cw[len(coords) ** 2 - 1]), cnot_N2=len(coords) ** 2 * 2 * n)
    res["sec"] = time.time() - t0
    print(f"{label:16s} s* {s_star:.3f} factors {len(f.F)} Nprep {f.nprep} | exact ov {ov_ex:.3f} | " +
          " ".join(f"r{r}: ov {x['ov']:.3f} dE {x['e']:.1f} @{x['cnot']}" for r, x in res["trot"].items()) +
          " | MPS " + " ".join(f"D{D} {x['ov']:.3f}@{x['cnot_lo']}-{x['cnot_up']}" for D, x in res["mps"].items()) +
          f" | DET k_match {k_match} @{k_match*2*n} ({res['sec']:.0f}s)", flush=True)
    return res

def sstar(key):
    for fn in glob.glob("results_exp38_*.json"):
        d = json.load(open(fn))
        if key in d: return d[key]["s_star"]
    raise KeyError(key)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    if mode == "test":
        S = Sys(geom("chain", 6, 1.5)); f = Fac(S); rng = np.random.default_rng(0)
        V = rng.standard_normal(S.shape); print("A check (vs exp38 Av):", np.abs(f.A(V) - S.Av(V)).max() / np.abs(S.Av(V)).max())
        s = sstar("chain6_1.5") if False else 0.874
        ex = S.expA(s, S.hf); print("exact ov", S.ov(ex), "| r=64 product ov", S.ov(f.trotter(s, 64)), "overlap product/exact", float(np.vdot(ex, f.trotter(s, 64)) ** 2))
        print("Nprep", f.nprep, "factors", len(f.F)); sys.exit()
    out = {}; fn = "results_exp39_cost.json"
    try: out = json.load(open(fn))
    except Exception: pass
    for which, R, N in [("chain", 1.5, 8), ("ladder", 1.5, 8), ("chain", 1.5, 10), ("ladder", 1.5, 10),
                        ("chain", 1.5, 12), ("ladder", 1.5, 12), ("lattice", 1.5, 12)]:
        key = f"{which}{N}_{R}"
        if key in out: continue
        kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
        out[key] = run(f"H{N} {which} {R}", geom(kind, N, R), sstar(key)); json.dump(out, open(fn, "w"), indent=1)
    print("ALLDONE")
