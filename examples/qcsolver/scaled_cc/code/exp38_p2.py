"""P2: size scaling of the ground-state overlap gamma^2 for HF, sCC-ref (s*, s_BCH4), the best k = N^2 determinant
state (oracle, from FCI) and MPS (D = 4, 8; sequential SVD truncation of the FCI vector, interleaved alpha/beta
site ordering, canonical RHF orbital order).  Works in PySCF CI-string space (no dense Hamiltonian), so H10 and
H12 fit in memory.  psi_s = exp(s(T - T^dag))|HF>, T from RCCSD (spin-adapted, E_pq generators)."""
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from pyscf import gto, scf, cc, fci, ao2mo
from pyscf.fci import cistring, direct_nosym, direct_spin1
from scipy.optimize import minimize_scalar

def geom(kind, n, R):
    if kind == "chain": return [(0, 0, R * i) for i in range(n)]
    a, b = kind                          # ladder/lattice a x b; last atom shifted 0.02 A (as H4sq_1.5 in exp10_prep)
    xyz = [[R * i, R * j, 0.0] for i in range(a) for j in range(b)]
    xyz[-1][0] += 0.02                   # breaks the lattice point group so the RHF determinant overlaps the ground state
    return [tuple(x) for x in xyz]

class Sys:
    def __init__(self, coords):
        self.mol = gto.M(atom=[("H", c) for c in coords], basis="sto-3g", unit="Angstrom", verbose=0)
        self.mf = scf.RHF(self.mol).run(conv_tol=1e-10)
        if not self.mf.converged: self.mf = self.mf.newton().run()
        C = self.mf.mo_coeff; self.n = n = C.shape[1]; self.ne = self.mol.nelectron; self.no = self.ne // 2
        self.h1 = C.T @ self.mf.get_hcore() @ C
        self.eri = ao2mo.restore(1, ao2mo.kernel(self.mol, C), n); self.ec = self.mol.energy_nuc()
        self.nel = (self.no, self.no)
        self.h2 = direct_spin1.absorb_h1e(self.h1, self.eri, n, self.nel, 0.5)
        fs = fci.addons.fix_spin_(fci.direct_spin1.FCI(), ss=0); fs.conv_tol = 1e-10; fs.max_cycle = 300
        self.e0, self.c0 = fs.kernel(self.h1, self.eri, n, self.nel, ecore=self.ec)     # singlet ground state
        na = cistring.num_strings(n, self.no); self.shape = (na, na)
        self.hf = np.zeros(self.shape); self.hf[0, 0] = 1.0
        c = cc.RCCSD(self.mf); c.max_cycle = 300; c.verbose = 0; c.kernel()
        self.ccconv = c.converged; self.ecc = c.e_tot; self.t1, self.t2 = c.t1, c.t2
    def Hv(self, v):
        return direct_spin1.contract_2e(self.h2, v, self.n, self.nel) + self.ec * v
    def E(self, v): return float(np.vdot(v, self.Hv(v)) / np.vdot(v, v))
    def Av(self, v):
        """(T - T^dag) v with T = sum t1_ia E_ai + 1/2 sum t2_ijab E_ai E_bj (spin-free)."""
        n, no = self.n, self.no; nv = n - no
        h = np.zeros((n, n)); h[no:, :no] = self.t1.T                      # h[a,i] -> E_ai
        g = np.zeros((n, n, n, n)); g[no:, :no, no:, :no] = 0.5 * self.t2.transpose(2, 0, 3, 1)   # g[a,i,b,j] -> E_ai E_bj
        Tv = lambda x, hh, gg: (direct_nosym.contract_1e(hh, x, n, self.nel)
                                + direct_nosym.contract_2e(gg, x, n, self.nel, link_index=None) )
        T = Tv(v, h, g)
        Td = Tv(v, h.T.copy(), g.transpose(1, 0, 3, 2).copy())
        return T - Td
    def expA(self, s, v, dt=0.05):
        nst = max(1, int(math.ceil(abs(s) / dt))); h = s / nst; w = v.copy()
        for _ in range(nst):                                                # Taylor, order 12 per step
            term = w.copy(); acc = w.copy()
            for k in range(1, 13):
                term = h * self.Av(term) / k; acc += term
                if np.abs(term).max() < 1e-14: break
            w = acc
        return w / np.linalg.norm(w)
    def ov(self, v): return float(np.vdot(self.c0, v) ** 2 / np.vdot(v, v))

def mps_fid(S, D):
    """Fidelity of the D-truncated MPS (left-to-right SVD) of the FCI vector, interleaved a/b sites, Fock basis."""
    n = S.n; sa = cistring.make_strings(range(n), S.no); full = np.zeros(4 ** n)
    for ia, a in enumerate(sa):
        for ib, b in enumerate(sa):
            x = S.c0[ia, ib]
            if x == 0: continue
            # reorder a_{a1..}^ b_{..}^ |0> (all alpha then all beta) to interleaved (a0 b0 a1 b1 ...)
            sign = 1
            for p in range(n):
                if (b >> p) & 1:
                    sign *= (-1) ** bin(a >> (p + 1)).count("1")
            idx = 0
            for p in range(n): idx = idx * 4 + (((a >> p) & 1) << 1 | ((b >> p) & 1))
            full[idx] += sign * x
    psi = full.reshape(1, -1); out = []; L = 1
    for p in range(n - 1):
        M = psi.reshape(L * 4, -1); U, s, Vt = np.linalg.svd(M, full_matrices=False)
        k = min(D, len(s)); s = s[:k]; psi = (s[:, None] * Vt[:k]); L = k
        out.append(U[:, :k])
    # contract back and measure fidelity
    v = psi.reshape(L, 4)
    for U in reversed(out):
        v = (U.reshape(-1, U.shape[1]) @ v.reshape(U.shape[1], -1))
    v = v.ravel(); return float(np.dot(v, full) ** 2 / (np.dot(v, v) * np.dot(full, full)))

def run(label, coords, mps=(4, 8)):
    t0 = time.time(); S = Sys(coords); N = len(coords)
    w = np.sort(np.abs(S.c0.ravel()) ** 2)[::-1]
    E = lambda s: S.E(S.expA(s, S.hf))
    ss = minimize_scalar(E, bounds=(0.0, 1.5), method="bounded", options=dict(xatol=1e-3)).x
    r = dict(N=N, dim=int(S.c0.size), ccsd_conv=bool(S.ccconv), ccsd_err=1e3 * (S.ecc - S.e0), s_star=ss,
             ov_hf=S.ov(S.hf), ov_s1=S.ov(S.expA(1.0, S.hf)), ov_ss=S.ov(S.expA(ss, S.hf)),
             ov_kN2=float(w[:N * N].sum()), ndet90=int(np.searchsorted(np.cumsum(w), 0.9) + 1))
    for D in mps:
        if 4 ** S.n <= 2 ** 25: r[f"ov_mps{D}"] = mps_fid(S, D)
    r["sec"] = time.time() - t0
    print(f"{label:14s} N={N:2d} dim {r['dim']:7d} CC {'ok' if r['ccsd_conv'] else 'NO'} | s* {ss:.3f} | ov HF {r['ov_hf']:.3f} "
          f"s=1 {r['ov_s1']:.3f} s* {r['ov_ss']:.3f} kN2 {r['ov_kN2']:.3f} "
          + " ".join(f"MPS{D} {r[f'ov_mps{D}']:.3f}" for D in mps if f"ov_mps{D}" in r) + f" | {r['sec']:.0f}s", flush=True)
    return r

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "test"
    out = {}
    if which == "test":
        for R in (1.5, 2.0):
            out[f"chain6_{R}"] = run(f"H6 chain {R}", geom("chain", 6, R))
        out["sq_1.5"] = run("H4 2x2 1.5", geom((2, 2), 4, 1.5))
    else:
        R = float(sys.argv[2]); sizes = [int(x) for x in sys.argv[3].split(",")]
        for N in sizes:
            kind = "chain" if which == "chain" else (2, N // 2) if which == "ladder" else (3, N // 3)
            out[f"{which}{N}_{R}"] = run(f"H{N} {which} {R}", geom(kind, N, R))
            json.dump(out, open(f"results_exp38_{which}_{'_'.join(sys.argv[2:])}.json", "w"), indent=1)   # after every size
    json.dump(out, open(f"results_exp38_{which}_{'_'.join(sys.argv[2:])}.json", "w"), indent=1)
