"""P6: real molecules in 12-orbital active spaces (cc-pVDZ, RHF canonical orbitals, frozen core, CASCI Hamiltonian).
  N2 at R = 1.1, 1.6, 2.0, 2.4 A, CAS(10e,12o);  C2 at 1.25 A, CAS(8e,12o);  H2O with both O-H bonds at 1.92 A
  (2 x equilibrium, angle 104.5 deg), CAS(8e,12o).
CCSD is solved in the active space (exp22 ccsd_active). For every system: overlaps with the active-space FCI ground
state of HF, psi_{s=1}, psi_{s*} (exact minimizer), psi_{s_BCH4} (classical rule), the r-step Trotter product at
s_BCH4 with its CNOT count (exp39), LUCJ from CCSD (exp40: L = 1, 2, 4; unscaled and scaled), MPS(D) and DET(k)
baselines (exp39 conventions).
Usage: nice python3 exp42_molecules.py [name ...]"""
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize_scalar
from pyscf import gto, scf, mcscf, fci, ao2mo
from pyscf.fci import cistring, direct_spin1
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from exp38_p2 import Sys, mps_fid
from exp22_mrcc import ccsd_active
from exp39_cost import Fac, mps_cnot
from exp39b_bch import moments
from exp40_lucj import lucj_state, cnot_lucj, ovl

def h2o(R):
    a = math.radians(104.5) / 2; return [("O", (0, 0, 0)), ("H", (R * math.sin(a), 0, R * math.cos(a))), ("H", (-R * math.sin(a), 0, R * math.cos(a)))]
MOLS = {f"N2_{R}": ([("N", (0, 0, 0)), ("N", (0, 0, R))], 10, 12) for R in (1.1, 1.6, 2.0, 2.4)}
MOLS["C2_1.25"] = ([("C", (0, 0, 0)), ("C", (0, 0, 1.25))], 8, 12)
MOLS["H2O_1.92"] = (h2o(1.92), 8, 12)

class SysA(Sys):
    def __init__(self, atoms, nelecas, ncas):
        mol = gto.M(atom=atoms, basis="cc-pvdz", unit="Angstrom", verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-10)
        if not mf.converged: mf = mf.newton().run()
        cas = mcscf.CASCI(mf, ncas, nelecas); h1, ec = cas.get_h1eff(); eri = ao2mo.restore(1, cas.get_h2eff(), ncas)
        self.n = n = ncas; self.no = no = nelecas // 2; self.ne = nelecas; self.h1 = h1; self.eri = eri; self.ec = ec
        self.nel = (no, no); self.h2 = direct_spin1.absorb_h1e(h1, eri, n, self.nel, 0.5)
        fs = fci.addons.fix_spin_(fci.direct_spin1.FCI(), ss=0); fs.conv_tol = 1e-10; fs.max_cycle = 300
        self.e0, self.c0 = fs.kernel(h1, eri, n, self.nel, ecore=ec)
        na = cistring.num_strings(n, no); self.shape = (na, na); self.hf = np.zeros(self.shape); self.hf[0, 0] = 1.0
        self.t1, self.t2, self.ecc, self.ccconv = ccsd_active(h1, eri, ec, no, list(range(n)))

def run(name):
    t0 = time.time(); atoms, ne, nc = MOLS[name]; S = SysA(atoms, ne, nc); f = Fac(S); n = S.n
    w = np.sort(np.abs(S.c0.ravel()) ** 2)[::-1]; cw = np.cumsum(w)
    E = lambda s: S.E(S.expA(s, S.hf))
    ss = minimize_scalar(E, bounds=(0.0, 1.5), method="bounded", options=dict(xatol=1e-3)).x
    c = moments(S); s4 = minimize_scalar(lambda x: sum(c[k] * x ** k / math.factorial(k) for k in range(5)), bounds=(0, 1.5), method="bounded").x
    v4 = S.expA(s4, S.hf)
    r = dict(dim=int(S.c0.size), ccsd_conv=bool(S.ccconv), ccsd_err=1e3 * (S.ecc - S.e0), s_star=float(ss), s_bch4=float(s4),
             ov_hf=S.ov(S.hf), ov_s1=S.ov(S.expA(1.0, S.hf)), ov_ss=S.ov(S.expA(ss, S.hf)), ov_bch4=S.ov(v4),
             de_s1=1e3 * (E(1.0) - S.e0), de_bch4=1e3 * (S.E(v4) - S.e0), nprep=f.nprep, nfac=len(f.F), trot={})
    for rr in (1, 2, 4, 8):
        v = f.trotter(s4, rr); r["trot"][rr] = dict(ov=S.ov(v), de=1e3 * (S.E(v) - S.e0), cnot=rr * f.nprep)
        if abs(S.E(v) - S.E(v4)) < 1.6e-3: break
    sq = ([(p, p + 1) for p in range(n - 1)], [(p, p) for p in range(n)]); r["lucj"] = {}
    for L in (1, 2, 4):
        v1, _ = lucj_state(S, 1.0, L, sq)
        so = minimize_scalar(lambda x: S.E(lucj_state(S, x, L, sq)[0]), bounds=(0, 1.5), method="bounded", options=dict(xatol=2e-3)).x
        vs, _ = lucj_state(S, so, L, sq)
        r["lucj"][L] = dict(cnot=cnot_lucj(n, S.no, L), ov_s1=ovl(S, v1), s_opt=float(so), ov_sopt=ovl(S, vs))
    r["mps"] = {D: dict(ov=mps_fid(S, D), cnot_up=mps_cnot(n, D)[0], cnot_lo=mps_cnot(n, D)[1]) for D in (4, 8, 16, 32, 64)}
    racc = max(r["trot"]); k = int(np.searchsorted(cw, r["trot"][racc]["ov"]) + 1); r["det"] = dict(k_match=k, cnot_match=2 * n * k)
    r["sec"] = time.time() - t0
    print(f"{name:9s} dim {r['dim']} CC {'ok' if r['ccsd_conv'] else 'NO'} err {r['ccsd_err']:.0f} | s* {ss:.3f} sBCH4 {s4:.3f} | ov HF {r['ov_hf']:.3f} "
          f"s=1 {r['ov_s1']:.3f} s* {r['ov_ss']:.3f} BCH4 {r['ov_bch4']:.3f} | trot " + " ".join(f"r{q}:{x['ov']:.3f}@{x['cnot']}" for q, x in r["trot"].items()) +
          " | LUCJ " + " ".join(f"L{L}@{x['cnot']} {x['ov_s1']:.3f}/{x['ov_sopt']:.3f}(s={x['s_opt']:.2f})" for L, x in r["lucj"].items()) +
          " | MPS " + " ".join(f"D{D} {x['ov']:.3f}@{x['cnot_lo']}-{x['cnot_up']}" for D, x in r["mps"].items()) + f" | DET k {k}@{2*n*k} ({r['sec']:.0f}s)", flush=True)
    return r

if __name__ == "__main__":
    names = sys.argv[1:] or list(MOLS); out = {}; fn = "results_exp42_molecules.json"
    try: out = json.load(open(fn))
    except Exception: pass
    for nm in names:
        if nm in out: continue
        out[nm] = run(nm); json.dump(out, open(fn, "w"), indent=1)
    print("ALLDONE")
