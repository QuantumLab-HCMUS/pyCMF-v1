"""P12: SPA-OO + sparse ADAPT reference (pycmf.qcsolver.sparse_adapt, as in pyCMF-spa-spin
examples/qcsolver/spa_dressing/run_spa_sparse_adapt.py, commit 47c75b9) on the sCC-ref systems.

Same Hamiltonians as exp38/exp42 (STO-3G hydrogen clusters, all orbitals; N2 cc-pVDZ CAS(10e,12o)).
SPA-OO (pycmf.qcsolver.spa.SPAOO, pairing 'pt', 12 starts) gives the rotated integrals, pairs and angles; pairs whose
weight sits on the 'virtual' orbital get their labels exchanged (theta -> pi - theta). ADAPT starts from the SPA-OO
state (the K pair generators P+_a P_i - h.c. pre-loaded with angles theta_k/2) with the singlet GSD pool plus the pair
generators; all angles are re-optimized classically after each addition (BFGS); T2 operator screen (top 30% of the pool
by |<t|[H,A]|t>|, t = exp(T2)|Phi>, with fallback to the full pool), coefficient truncation 1e-8, gtol 1e-4.
After k = 0, 1, 2, 4, 8, 12, 16, 24, 32, ... added operators the state is converted to a CI vector in the canonical MO
basis (check: its energy equals the ADAPT energy) and its overlap with the FCI ground state is recorded; the CI vectors
are stored (npz) for the QKSD / phase-estimation step.
Usage (pyCMF venv + numba on PYTHONPATH): python exp49_spa_adapt.py run <key> [max_ops]"""
import sys, os, json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from pyscf.fci import cistring, addons, direct_spin1
from openfermion import FermionOperator
from pycmf.qcsolver import adapt as sv
from pycmf.qcsolver import spa
from pycmf.qcsolver.sparse_adapt.adapt import SparseADAPT, active_mp2_t2
from pycmf.qcsolver.sparse_adapt import core as sc
from exp48_spa import load
SAVE = {0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256}

def pair_generator(i, a):
    up = FermionOperator(((2 * a, 1), (2 * a + 1, 1), (2 * i + 1, 0), (2 * i, 0)))
    dn = FermionOperator(((2 * i, 1), (2 * i + 1, 1), (2 * a + 1, 0), (2 * a, 0)))
    return up - dn

def to_ci(k, c, n, no, sign_mode):
    """sparse keys (alpha bits | beta bits << 32) -> pyscf CI matrix [alpha string, beta string]"""
    strs = cistring.make_strings(range(n), no); idx = {int(x): j for j, x in enumerate(strs)}
    V = np.zeros((len(strs), len(strs))); mask = (1 << sc.SHIFT) - 1
    for key, cc in zip(k, c):
        a = int(key) & mask; b = int(key) >> sc.SHIFT; s = 1
        if sign_mode == "inter":            # interleaved (2p alpha, 2p+1 beta) -> alpha-before-beta reordering sign
            par = 0
            for q in range(n):
                if (b >> q) & 1: par += bin(a >> (q + 1)).count("1")
            s = -1 if par % 2 else 1
        V[idx[a], idx[b]] = s * cc
    return V

class Snap(SparseADAPT):
    def after_step(self, k, c):
        m = len(self.ops) - self.nop0
        if m in SAVE: self.snaps[m] = (k.copy(), c.copy(), self.energy_of(k, c))

if __name__ == "__main__":
    key = sys.argv[2]; max_ops = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    fn = os.environ.get("OUT", f"results_exp49_{key}.json"); t0 = time.time()
    S = load(key); n, no = S.n, S.no; K = no
    m = spa.SPAOO(S.h1, S.eri, S.ec, S.ne); m.n_starts = 12; m.verbose = 0; e_spa = m.kernel()
    assert all(i < K <= a for i, a in m.pairs), m.pairs
    hs1, hs2, th = np.array(m.h1), np.array(m.h2), np.array(m.theta, float); perm = np.arange(n); nswap = 0
    for kk, (i, a) in enumerate(m.pairs):
        if np.sin(th[kk] / 2) ** 2 > 0.5: perm[[i, a]] = perm[[a, i]]; th[kk] = np.pi - th[kk]; nswap += 1
    hs1, hs2 = hs1[np.ix_(perm, perm)], hs2[np.ix_(perm, perm, perm, perm)]
    Urot = np.array(m.u)[:, perm]                                       # MO -> (permuted) SPA orbitals
    print(f"{key}: SPA-OO E-E0 {1e3*(e_spa-S.e0):.1f} mHa, pairs {m.pairs}, labels exchanged {nswap} ({time.time()-t0:.0f}s)", flush=True)
    gsd = sv.singlet_gsd_pool(n); pool = gsd + [pair_generator(i, a) for i, a in m.pairs]
    ops0 = list(range(len(gsd), len(gsd) + K)); th0 = 0.5 * th
    A = Snap(hs1, hs2, m.e_core, n, (no, no), pool, trunc=1e-8); A.nop0 = K; A.snaps = {}
    A.set_t2_screen(sv.t2_operator(active_mp2_t2(hs1, hs2, K), K), frac=0.3)
    A.ops, A.theta = list(ops0), np.array(th0, float)
    k0, c0 = A.state(A.theta); A.snaps[0] = (k0, c0, A.energy_of(k0, c0))
    assert abs(A.snaps[0][2] - e_spa) < 1e-8, (A.snaps[0][2], e_spa)
    log = lambda s: print(s, flush=True)
    A.kernel(max_ops=max_ops, gtol=1e-4, verbose=True, log=log)
    # sign convention of the sparse determinants: decided by the energy of the converted vector
    res = dict(key=key, e0=S.e0, e_spa=e_spa, pairs=[list(map(int, p)) for p in m.pairs], pool=len(gsd),
               trace=[[int(r[0]), float(r[1]), int(r[2]), float(r[3]), int(r[4])] for r in A.trace],
               ops=[int(x) for x in A.ops], theta=[float(x) for x in A.theta], snaps={}, sec=0.0)
    vecs = {}; mode = None
    for mm in sorted(A.snaps):
        kk_, cc_, e_ad = A.snaps[mm]
        for sm in ([mode] if mode else ["block", "inter"]):
            Vr = to_ci(kk_, cc_, n, no, sm)
            V = addons.transform_ci(Vr, (no, no), Urot.T); V /= np.linalg.norm(V)
            if abs(S.E(V) - e_ad) < 1e-7: mode = sm; break
        else:
            raise RuntimeError(f"{key}: k={mm}: converted state energy {S.E(V)} != ADAPT energy {e_ad}")
        ov = float(abs(np.vdot(S.c0.ravel(), V.ravel())) ** 2); vecs[f"k{mm}"] = V
        res["snaps"][mm] = dict(e_err_mHa=1e3 * (e_ad - S.e0), ov=ov, ndet=int(len(kk_)))
        print(f"{key} SPA-OO+ADAPT k={mm:3d}: E-E0 {1e3*(e_ad-S.e0):8.2f} mHa  overlap {ov:.4f}  ndet {len(kk_)}  (sign {mode})", flush=True)
    res["sign_mode"] = mode; res["sec"] = time.time() - t0
    np.savez_compressed(f"states_exp49_{key}.npz", **vecs)
    json.dump(res, open(fn, "w"), indent=1)
    print(f"done {key} in {time.time()-t0:.0f}s")
