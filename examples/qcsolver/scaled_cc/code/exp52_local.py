"""P15: sCC-ref in localized orbitals. The RCCSD amplitudes are rotated covariantly to Pipek-Mezey localized occupied
and virtual orbitals (separately, so |HF> and the full generator A are unchanged); the factors are then ranked by
|c| in the localized basis and pruned as in exp43/exp45 (largest fraction f, s from the BCH4 rule of the pruned
generator, one Trotter step of the spin-split product). Qubits are ordered by orbital centroid along the cluster
(occupied and virtual orbitals mixed), in block (alpha then beta) or interleaved (alpha_p, beta_p) layout.
Compiled CNOTs: exp45c conventions (one PauliEvolutionGate per spin component, Qiskit level 2, all-to-all and
linear chain). Checks: energy of the rotated FCI vector, invariance of the full exp(sA)|HF> overlap, statevector
fidelity of the compiled pruned circuit for H6.
Usage: nice python3 exp52_local.py test | run <keys...>   (system Python, as exp45c)"""
import sys, os, json, time, glob, copy, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from pyscf import lo
from pyscf.fci import addons, direct_spin1
import exp45_qiskit as E
from exp45c_recount import system
from exp43_prune import bch4
from exp39_cost import Fac

PERM = None
def qidx_perm(p, s, n):
    if E.ORDER == "inter": return 2 * PERM[p] + (1 if s == "b" else 0)
    return PERM[p] + (n if s == "b" else 0)
E.qidx = qidx_perm

def localize(S, key=""):
    if hasattr(S, "mol"): mol, C = S.mol, S.mf.mo_coeff
    else:                 # active space of exp42 (cc-pVDZ CASCI on RHF orbitals): rebuild its active MO coefficients
        from pyscf import gto, scf
        from exp42_molecules import MOLS
        atoms, ne, nc = MOLS[key]; mol = gto.M(atom=atoms, basis="cc-pvdz", unit="Angstrom", verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-10); ncore = (mol.nelectron - ne) // 2; C = mf.mo_coeff[:, ncore:ncore + nc]
    no, n = S.no, S.n
    Co = lo.PM(mol, C[:, :no]).kernel(); Cv = lo.PM(mol, C[:, no:]).kernel()
    Sao = mol.intor("int1e_ovlp"); U = np.zeros((n, n))
    U[:no, :no] = C[:, :no].T @ Sao @ Co; U[no:, no:] = C[:, no:].T @ Sao @ Cv
    assert np.allclose(U.T @ U, np.eye(n), atol=1e-8)
    # centroid of each localized orbital, projected on the longest axis of the cluster (then the second one)
    r = mol.intor("int1e_r"); Cl = C @ U; cen = np.einsum("xpq,pi,qi->ix", r, Cl, Cl)
    xyz = mol.atom_coords(); ax = np.argsort(-(xyz.max(0) - xyz.min(0)))
    order = np.lexsort((cen[:, ax[1]].round(3), cen[:, ax[0]].round(3)))    # primary: longest axis
    perm = np.empty(n, int); perm[order] = np.arange(n)                      # orbital p -> position perm[p]
    return U, perm

def rotate(S, U):
    """copy of S in the rotated orbitals |new_i> = sum_j |old_j> U_ji"""
    R = copy.copy(S); n, no = S.n, S.no
    R.h1 = U.T @ S.h1 @ U; R.eri = np.einsum("pqrs,pi,qj,rk,sl->ijkl", S.eri, U, U, U, U, optimize=True)
    R.h2 = direct_spin1.absorb_h1e(R.h1, R.eri, n, S.nel, 0.5)
    R.c0 = addons.transform_ci(S.c0, S.nel, U)
    Uo, Uv = U[:no, :no], U[no:, no:]
    R.t1 = Uo.T @ S.t1 @ Uv
    R.t2 = np.einsum("IJAB,Ii,Jj,Aa,Bb->ijab", S.t2, Uo, Uo, Uv, Uv, optimize=True)
    hf = addons.transform_ci(S.hf, S.nel, U); R.hf = S.hf.copy()
    assert abs(abs(hf[0, 0]) - 1) < 1e-8, hf[0, 0]
    return R

def ov_split(R, f, F, s):
    V = E.split_product(f, F, s); return R.ov(V), 1e3 * (R.E(V) - R.e0), V

if __name__ == "__main__":
    mode = sys.argv[1]
    keys = ["chain6_1.5"] if mode == "test" else sys.argv[2:]
    fn = os.environ.get("OUT", "results_exp52_local.json")
    FR = ("0.05", "0.1", "0.2", "0.4") if mode != "test" else tuple(os.environ.get("FR", "0.2").split(","))
    for key in keys:
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        if key in out and mode != "test": continue
        t0 = time.time(); S = system(key); n = S.n
        if os.environ.get("CANON"): U, perm = np.eye(n), np.arange(n)
        else: U, perm = localize(S, key)
        R = rotate(S, U)
        assert abs(R.E(R.c0) - S.e0) < 1e-8, (R.E(R.c0), S.e0)
        PERM = perm; globals()["PERM"] = perm
        f = Fac(R); Fall = list(f.F); res = dict(nfac=len(Fall), perm=[int(x) for x in perm], rows={})
        print(f"{key}: localized, {len(Fall)} factors (canonical {len(Fac(S).F)}), energy check ok ({time.time()-t0:.0f}s)", flush=True)
        if mode == "test":   # invariance of the full generator: exp(sA)|HF> overlap unchanged by the rotation
            sfull = 0.8; print(f"  full exp(sA) overlap canonical {S.ov(S.expA(sfull, S.hf)):.10f} localized {R.ov(R.expA(sfull, R.hf)):.10f}", flush=True)
        for frac in FR:
            m = max(1, int(round(float(frac) * len(Fall)))); f.F = Fall[:m]; s = float(bch4(R, f.A)); f.F = Fall
            ov, de, V = ov_split(R, f, Fall[:m], s); row = dict(m=m, s=s, ov=ov, de=de)
            for order in ("block", "inter"):
                E.ORDER = order; jw = E.JW(2 * n)
                qc, comps = E.scc_circuit_grouped(Fall[:m], s, n, S.no, jw)
                row[order] = dict(cx_full=E.count(qc, "default", False)[0], cx_line=E.count(qc, "default", True)[0])
                if mode == "test":
                    from qiskit.quantum_info import Statevector
                    sv = Statevector(E.count(qc, "default", False)[1]).data
                    # reference statevector: CI vector of the localized basis, qubit of orbital p at position perm[p]
                    from pyscf.fci import cistring
                    strs = cistring.make_strings(range(n), S.no); ref = np.zeros(2 ** (2 * n), complex)
                    for ia, sa in enumerate(strs):
                        for ib, sb in enumerate(strs):
                            oa = [p for p in range(n) if (int(sa) >> p) & 1]; ob = [p for p in range(n) if (int(sb) >> p) & 1]
                            modes = sorted([(E.qidx(p, "a", n), +1) for p in oa] + [(E.qidx(p, "b", n), +1) for p in ob])
                            # sign: reorder creation string (alpha p ascending, then beta p ascending) into qubit order
                            seq = [E.qidx(p, "a", n) for p in oa] + [E.qidx(p, "b", n) for p in ob]
                            sgn = 1
                            for x in range(len(seq)):
                                for y in range(x + 1, len(seq)):
                                    if seq[x] > seq[y]: sgn = -sgn
                            ref[sum(1 << q for q in seq)] = sgn * V[ia, ib]
                    print(f"  {order} frac {frac}: CX {row[order]['cx_full']} line {row[order]['cx_line']} fidelity {abs(np.vdot(ref, sv))**2:.10f}", flush=True)
            res["rows"][frac] = row
            print(f"{key} local frac {frac}: m {m} s {s:.3f} ov {ov:.3f} dE {de:.1f} | block CX {row['block']['cx_full']} line {row['block']['cx_line']} | inter CX {row['inter']['cx_full']} line {row['inter']['cx_line']} ({time.time()-t0:.0f}s)", flush=True)
        if mode == "test": sys.exit()
        res["sec"] = time.time() - t0
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        out[key] = res; json.dump(out, open(fn, "w"), indent=1)
    print("ALLDONE")
