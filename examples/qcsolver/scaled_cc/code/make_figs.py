import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fbqk import *

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = {"lyapunov": "#1f77b4", "ite": "#d62728", "zero": "#555555", "ifalqon": "#2ca02c",
     "ite->krylov": "#9467bd", "fci": "#000000"}
LAB = {"lyapunov": "FB (Lyapunov)", "ite": "FB (ITE, Mệnh đề 2.2)", "zero": "β≡0 (Krylov thời gian thực)",
       "ifalqon": "iFALQON (mô phỏng)", "ite->krylov": "FB(ITE) → Krylov", "fci": "lấy mẫu từ Ψ₀ (lý tưởng)"}

# Fig 1: trajectories (energy error and overlap) for H6 and N2_2.0 ---------------------------
systems = {"H6_1.5": ("; ".join(f"H 0 0 {1.5*i}" for i in range(6)), {}),
           "LiH_1.6": ("Li 0 0 0; H 0 0 1.6", {})}
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0))
for j, (name, (atom, kw)) in enumerate(systems.items()):
    P = Problem(molecule(atom, **kw))
    for m, w, x in [("lyapunov", 1.0, {}), ("ite", 0.5, {}),
                    ("ifalqon", 1.0, dict(ite_every=5, tau=0.2)), ("zero", 0, {})]:
        mode = "lyapunov" if m == "ifalqon" else m
        T = P.trajectory(K=40, dt=0.5, w=w, mode=mode, lag=(m == "ifalqon"), **x)
        ax[0, j].semilogy(1e3 * (T["E"] - P.e0) + 1e-6, color=C[m], label=LAB[m])
        ax[1, j].plot(np.abs(T["states"] @ P.psi0) ** 2, color=C[m])
    ax[0, j].axhline(1.6, ls=":", color="k", lw=0.8)
    ax[0, j].set_title(name.replace("_", " R=") + " Å")
    ax[0, j].set_ylabel("E(φ_k) − E_FCI [mHa]"); ax[1, j].set_ylabel("|⟨Ψ₀|φ_k⟩|²")
    ax[1, j].set_xlabel("lớp k")
ax[0, 0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig("fig_trajectory.pdf")

# Fig 2: best-Delta Krylov from HF vs from FB(ITE)-prepared reference ------------------------
r6 = json.load(open("results_exp6.json"))
fig, ax = plt.subplots(1, len(r6), figsize=(1.6 * len(r6), 2.3))
sty = {"HF": ("#555555", "HF"), "ITE_K10": ("#f4a582", "FB(ITE) K=10"),
       "ITE_K20": ("#d6604d", "FB(ITE) K=20"), "ITE_K40": ("#b2182b", "FB(ITE) K=40"), "ITE_K40_lag": ("#2166ac", "K=40, có trễ")}
for a_, (n, R) in zip(ax, r6.items()):
    for lab, row in R.items():
        a_.semilogy([2, 3, 5, 7], np.maximum(row, 1e-5), "o-", ms=3, color=sty[lab][0], label=sty[lab][1])
    a_.axhline(1.6, ls=":", color="k", lw=0.8); a_.set_title(n.replace("_", " "), fontsize=8)
    a_.set_xlabel("số trạng thái n")
ax[0].set_ylabel("sai số [mHa]"); ax[-1].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig("fig_hybrid.pdf")

# Fig 3: SQD error vs |D| (exp4) ---------------------------------------------------------------
r4 = json.load(open("results_exp4.json"))
names = ["H4_1.5", "BeH2_1.33", "H2O_eq", "H6_1.5"]
fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.4))
for a_, n in zip(ax, names):
    for m, pts in r4[n]["sqd"].items():
        p = np.array(pts)
        a_.semilogy(p[:, 0], np.maximum(p[:, 1], 1e-3), ".", ms=4, alpha=0.7, color=C[m], label=LAB[m])
    a_.axhline(1.6, ls=":", color="k", lw=0.8); a_.set_title(n.replace("_", " "), fontsize=8)
    a_.set_xlabel("|D|")
ax[0].set_ylabel("sai số SQD [mHa]"); ax[-1].legend(fontsize=5.5, frameon=False)
fig.tight_layout(); fig.savefig("fig_sqd.pdf")
print("done")
