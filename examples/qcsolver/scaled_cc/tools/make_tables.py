"""Build the size-scaling, LUCJ/UCJ, cost, molecule and theory tables and the two figures of manuscript v1.0
directly from the JSON results in ../code (exp38, exp39, exp39b, exp40, exp41, exp42, exp43).  Run: python3 make_tables.py"""
import json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"); T = "tables"; F = "figs"
def J(fn): return json.load(open(os.path.join(C, fn)))
E38 = {}
for fn in glob.glob(os.path.join(C, "results_exp38_*.json")):
    if "test" not in fn: E38.update(json.load(open(fn)))
B = J("results_exp39b_bch.json"); K = J("results_exp39_cost.json"); L = J("results_exp40_lucj.json")
Q = {}
for fn in glob.glob(os.path.join(C, "results_exp45_*.json")): Q.update(json.load(open(fn)))
for fn in glob.glob(os.path.join(C, "results_exp45c_*.json")):          # sCC recount, one gate per spin component
    for k, v in json.load(open(fn)).items():
        for fr, r in v.items():
            Q[k]["scc"][fr]["cx_full"] = r["block"]["cx_full"]; Q[k]["scc"][fr]["cx_line"] = r["block"]["cx_line"]
R54 = {}
for fn in glob.glob(os.path.join(C, "results_exp54_[abc].json")): R54.update(json.load(open(fn)))
for k, v in R54.items():                                              # best of default and rustiq synthesis (exp54)
    for fr, r in v["canon"].items():
        Q[k]["scc"][fr]["cx_full"] = min(Q[k]["scc"][fr]["cx_full"], r["rustiq_full"]); Q[k]["scc"][fr]["cx_line"] = min(Q[k]["scc"][fr]["cx_line"], r["rustiq_line"])
LOC = {}                                                              # sCC-ref in Pipek-Mezey orbitals (exp52, exp54)
for fn in glob.glob(os.path.join(C, "results_exp52_local_*.json")):
    for k, v in json.load(open(fn)).items():
        if k in R54 and "local" in R54[k]:
            LOC[k] = {fr: dict(r, cx_full=min(r["block"]["cx_full"], R54[k]["local"][fr]["rustiq_full"]), cx_line=min(r["block"]["cx_line"], R54[k]["local"][fr]["rustiq_line"]))
                      for fr, r in v["rows"].items() if fr in R54[k]["local"]}
E53 = {}
for fn in glob.glob(os.path.join(C, "results_exp53_[ab].json")): E53.update(json.load(open(fn)))
for fn in glob.glob(os.path.join(C, "results_exp45b_*.json")):          # MPS recount without the unitary fallback
    for k, v in json.load(open(fn)).items(): Q[k]["mps"] = v
TG = J("results_exp41_tangent.json"); M = J("results_exp42_molecules.json"); P = J("results_exp43_prune.json")
def nm(key):
    w, R = key.split("_"); R = float(R)
    for kind in ("chain", "ladder", "lattice"):
        if w.startswith(kind): N = int(w[len(kind):]); break
    geo = {"chain": "chain", "ladder": f"$2\\times{N//2}$", "lattice": f"$3\\times{N//3}$"}[kind]
    return f"H$_{{{N}}}$ {geo} {R:g}"
def f3(x): return "--" if x is None else f"{x:.3f}"
def sci(x):
    e = int(np.floor(np.log10(x))); m = x / 10 ** e
    return f"{x/1e3:.1f}k" if x < 1e6 else f"{m:.1f}e{e}"
def kc(x): return f"{x/1000:.1f}k"

def tab_scaling():
    keys = [f"chain{N}_1.5" for N in (4, 6, 8, 10, 12)] + [f"ladder{N}_1.5" for N in (4, 6, 8, 10, 12)] + ["lattice12_1.5", "chain10_1.0", "chain12_1.0"]
    rows = []
    for k in keys:
        a = E38[k]; b = B[k]; err = f"{a['ccsd_err']:.0f}" + ("" if a["ccsd_conv"] else "$^\\dagger$")
        rows.append(f"{nm(k)} & {a['dim']} & {err} & {f3(a['ov_hf'])} & {f3(a['ov_s1'])} & {a['s_star']:.3f} & {f3(a['ov_ss'])} & "
                    f"{b['s_bch4']:.3f} & {f3(b['ov_bch4'])} & {b['s_bch6']:.3f} & {f3(b['ov_bch6'])} & {f3(a['ov_kN2'])} & {f3(a.get('ov_mps8'))}\\\\")
        if k in ("chain12_1.5", "lattice12_1.5"): rows.append("\\midrule")
    open(f"{T}/tab_scaling.tex", "w").write("\\begin{tabular}{lrrcccccccccc}\n\\toprule\n"
        "System & dim & CCSD err. & HF & $s{=}1$ & $s^*$ & $\\gamma^2(s^*)$ & $s_{\\rm BCH4}$ & $\\gamma^2$ & $s_{\\rm BCH6}$ & $\\gamma^2$ & DET$_{N^2}$ & MPS$_8$\\\\\n"
        " & & (mHa) & & & & & & & & & (oracle) & \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

STRONG = ["chain8_1.5", "ladder8_1.5", "chain10_1.5", "ladder10_1.5", "chain12_1.5", "ladder12_1.5", "lattice12_1.5"]
def tab_lucj():
    rows = []
    for k in STRONG + ["chain10_1.0", "chain12_1.0"]:
        a = E38[k]; l = L[k]["lucj"]; u = L[k]["ucj_full"]; pu = P.get(k, {}).get("ucj")
        sc = f"{f3(pu['ov_sopt'])} ({pu['s_opt']:.2f})" if pu else "--"
        rows.append(f"{nm(k)} & {f3(a['ov_hf'])} & {f3(l['1']['ov_s1'])} & {f3(l['2']['ov_s1'])} & {f3(l['4']['ov_s1'])} & "
                    f"{f3(l['4']['ov_sopt'])} ({l['4']['s_opt']:.2f}) & {f3(u['ov'])} & {sc} & {f3(a['ov_s1'])} & {f3(a['ov_ss'])}\\\\")
        if k == "lattice12_1.5": rows.append("\\midrule")
    open(f"{T}/tab_lucj.tex", "w").write("\\begin{tabular}{lccccccccc}\n\\toprule\n"
        " & & \\multicolumn{4}{c}{LUCJ from CCSD (square layout)} & \\multicolumn{2}{c}{UCJ from CCSD (all pairs)} & \\multicolumn{2}{c}{UCC $e^{sA}$}\\\\\n"
        "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
        "System & HF & $L{=}1$ & $L{=}2$ & $L{=}4$ & $L{=}4$, scaled ($s$) & $s{=}1$ & scaled ($s$) & $s{=}1$ & $s^*$\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

def tab_cost():
    """compiled CNOT counts (exp45): gamma^2 @ CX all-to-all (CX linear chain)"""
    rows = []
    lab = {"N2_2.0": "N$_2$ 2.0", "N2_2.4": "N$_2$ 2.4"}
    cell = lambda ov, a, b: f"\\makecell{{{f3(ov)} @ {kc(a)}\\\\({kc(b)})}}"
    for k in STRONG + ["N2_2.0", "N2_2.4"]:
        q = Q[k]; sc = q["scc"]; mp = q["mps"]
        if k in M: l4 = M[k]["lucj"]["4"]["ov_s1"]; det = M[k]["det"]
        else: l4 = L[k]["lucj"]["4"]["ov_s1"]; det = K[k]["det"]
        full = sc["1.0"]; rr = sorted(full["r"], key=int)
        fc = cell(full["r"]["1"]["ov"], full["cx_full"], full["cx_line"])
        if len(rr) > 1:
            fc = fc[:-1] + f"\\\\$r{{=}}4$: {f3(full['r']['4']['ov'])} @ {kc(4 * full['cx_full'])}}}"
        rows.append(f"\\makecell[l]{{{(lab.get(k) or nm(k)).rsplit(' ', 1)[0]}\\\\{(lab.get(k) or nm(k)).rsplit(' ', 1)[1]}{'' if k in M else ' Å'}}} & {cell(sc['0.1']['r']['1']['ov'], sc['0.1']['cx_full'], sc['0.1']['cx_line'])} & "
                    f"{cell(sc['0.2']['r']['1']['ov'], sc['0.2']['cx_full'], sc['0.2']['cx_line'])} & {fc} & "
                    f"{cell(mp['16']['ov'], mp['16']['cx_full'], mp['16']['cx_line'])} & {cell(mp['32']['ov'], mp['32']['cx_full'], mp['32']['cx_line'])} & "
                    f"{cell(l4, q['lucj']['4']['cx_full'], q['lucj']['4']['cx_line'])} & {det['k_match']} @ {kc(det['cnot_match'])}\\\\[2pt]")
        if k == STRONG[-1]: rows.append("\\midrule")
    open(f"{T}/tab_cost.tex", "w").write("\\begin{tabular}{lccccccc}\n\\toprule\n"
        " & \\multicolumn{3}{c}{sCC-ref, one Trotter step} & \\multicolumn{2}{c}{MPS} & LUCJ$_4$ & DET (oracle)\\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
        "System & largest 10\\% & largest 20\\% & all factors & $D{=}16$ & $D{=}32$ & (CCSD) & $k$ @ est.\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

def tab_mol():
    rows = []
    lab = {"N2_1.1": "N$_2$ 1.1", "N2_1.6": "N$_2$ 1.6", "N2_2.0": "N$_2$ 2.0", "N2_2.4": "N$_2$ 2.4", "C2_1.25": "C$_2$ 1.25", "H2O_1.92": "H$_2$O 1.92"}
    for k in ("N2_1.1", "N2_1.6", "N2_2.0", "N2_2.4", "C2_1.25", "H2O_1.92"):
        m = M[k]; r1 = m["trot"]["1"]; rl = max(m["trot"], key=int); tr = m["trot"][rl]; l4 = m["lucj"]["4"]
        rows.append(f"{lab[k]} & {m['ccsd_err']:.0f} & {f3(m['ov_hf'])} & {f3(m['ov_s1'])} & {m['s_star']:.2f} & {f3(m['ov_ss'])} & {m['s_bch4']:.2f} & {f3(m['ov_bch4'])} & "
                    f"{f3(r1['ov'])} & " + (f"{f3(tr['ov'])} ($r{{=}}{rl}$)" if rl != "1" else "--") +
                    f" & {f3(l4['ov_s1'])} & {f3(m['mps']['16']['ov'])} & {m['det']['k_match']} @ {kc(m['det']['cnot_match'])}\\\\")
    open(f"{T}/tab_mol.tex", "w").write("\\begin{tabular}{lrcccccccccccc}\n\\toprule\n"
        "System & CCSD err. & HF & $s{=}1$ & $s^*$ & $\\gamma^2$ & $s_{\\rm BCH4}$ & $\\gamma^2$ & Trotter $r{=}1$ & Trotter, converged & LUCJ$_4$ & MPS$_{16}$ & DET (oracle)\\\\\n"
        " & (mHa) & & & & & & & $\\gamma^2$ & $\\gamma^2$ & & & $k$ @ est.\\ CNOT\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

def tab_theory():
    rows = []
    for k in ["chain6_1.5", "chain10_1.5", "chain12_1.5", "ladder4_1.5", "ladder8_1.5", "ladder10_1.5", "ladder12_1.5", "lattice12_1.5", "chain10_1.0"]:
        t = TG[k]; c = B[k]["c"]
        rows.append(f"{nm(k)} & {t['s_star']:.3f} & {-c[1]/c[2]:.2f} & {t['s_tan']:.3f} & {t['umax']:.2f} & {f3(t['ov_s1'])} & {f3(t['ov_tan'])} & {f3(t['ov_ss'])} & "
                    f"{f3(t['ov_tan_s'])} ({t['sprime']:.2f})\\\\")
    open(f"{T}/tab_theory.tex", "w").write("\\begin{tabular}{lcccccccc}\n\\toprule\n"
        "System & $s^*$ & $-m_1/m_2$ & $s_{\\tan}$ & $\\max|u_\\mu|$ & $\\gamma^2(s{=}1)$ & $\\gamma^2$(tangent map) & $\\gamma^2(s^*)$ & $\\gamma^2$(tangent + $s'$)\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

def tab_rules():
    CT = {}
    for fn in glob.glob(os.path.join(C, "results_exp44_*.json")): CT.update(json.load(open(fn)))
    order = [f"chain{N}_1.5" for N in (4, 6, 8, 10, 12)] + [f"ladder{N}_1.5" for N in (4, 6, 8, 10, 12)] + ["lattice12_1.5"] + \
            [f"chain{N}_1.0" for N in (6, 10, 12)] + ["N2_1.1", "N2_1.6", "N2_2.0", "N2_2.4", "C2_1.25", "H2O_1.92"]
    lab = {"N2_1.1": "N$_2$ 1.1", "N2_1.6": "N$_2$ 1.6", "N2_2.0": "N$_2$ 2.0", "N2_2.4": "N$_2$ 2.4", "C2_1.25": "C$_2$ 1.25", "H2O_1.92": "H$_2$O 1.92"}
    rows = []
    for k in order:
        if k not in CT: rows.append(f"{lab.get(k) or nm(k)} & \\multicolumn{{7}}{{c}}{{not computed}}\\\\"); continue
        r = CT[k]
        rows.append(f"{lab.get(k) or nm(k)} & {r['Lambda']:.2f} & {r['s_ct']:.3f} & {f3(r['ov_ct'])} & {r['s_bch4']:.3f} & {f3(r['ov_bch4'])} & {r['s_star']:.3f} & {f3(r['ov_ss'])}\\\\")
        if k in ("lattice12_1.5", "chain12_1.0"): rows.append("\\midrule")
    open(f"{T}/tab_rules.tex", "w").write("\\begin{tabular}{lccccccc}\n\\toprule\n"
        "System & $\\Lambda=\\|T\\ket{\\Phi}\\|$ & $s_{\\rm ct}=\\arctan\\Lambda/\\Lambda$ & $\\gamma^2$ & $s_{\\rm BCH4}$ & $\\gamma^2$ & $s^*$ & $\\gamma^2$\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

def fig_size():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (fam, Ns, title) in zip(axs, [("chain", (4, 6, 8, 10, 12), "linear chains, $R=1.5$ Å"), ("ladder", (4, 6, 8, 10, 12), "$2\\times N/2$ ladders, $R=1.5$ Å")]):
        ks = [f"{fam}{N}_1.5" for N in Ns]
        ax.plot(Ns, [E38[k]["ov_hf"] for k in ks], "o-", color="0.55", label="HF")
        ax.plot(Ns, [E38[k]["ov_s1"] for k in ks], "s--", color="C3", label="UCC, $s=1$")
        ax.plot(Ns, [B[k]["ov_bch4"] for k in ks], "D-", color="C0", lw=2, label="sCC-ref ($s_{\\rm BCH4}$)")
        ax.plot(Ns, [E38[k]["ov_kN2"] for k in ks], "^:", color="C2", label="$N^2$ largest det. (oracle)")
        ax.plot(Ns, [E38[k].get("ov_mps8", np.nan) for k in ks], "v:", color="C4", label="MPS $D=8$")
        lN = [N for N in Ns if f"{fam}{N}_1.5" in L]
        ax.plot(lN, [L[f"{fam}{N}_1.5"]["lucj"]["4"]["ov_s1"] for N in lN], "x-.", color="C1", label="LUCJ $L=4$ (CCSD)")
        ax.set_title(title, fontsize=10); ax.set_xlabel("number of H atoms $N$"); ax.set_xticks(Ns); ax.grid(alpha=0.3)
    axs[0].set_ylabel("ground-state overlap $\\gamma^2$"); axs[0].set_ylim(-0.02, 1.02); axs[1].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{F}/fig_size.pdf")

def fig_rule():
    CT = {}
    for fn in glob.glob(os.path.join(C, "results_exp44_*.json")): CT.update(json.load(open(fn)))
    groups = [("chain", "_1.5", "o", "C0", "chains, 1.5 Å"), ("chain", "_1.0", "o", "C9", "chains, 1.0 Å"),
              ("ladder", "_1.5", "s", "C1", "ladders"), ("lattice", "_1.5", "^", "C2", "3×4 lattice"),
              (("N2", "C2_", "H2O"), "", "D", "C3", "molecules (CAS)")]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    x = np.linspace(0.01, 3.1, 300); axs[0].plot(x, np.arctan(x) / x, "k-", lw=1.5, label="$\\arctan\\Lambda/\\Lambda$")
    for pre, suf, mk, col, lab in groups:
        ks = [k for k in CT if (k.startswith(pre) if isinstance(pre, tuple) else (k.startswith(pre) and k[len(pre)].isdigit())) and k.endswith(suf)]
        if not ks: continue
        Lm = [CT[k]["Lambda"] for k in ks]
        axs[0].plot(Lm, [CT[k]["s_star"] for k in ks], mk, color=col, ms=6, mfc="none", mew=1.4, label=lab)
        axs[1].semilogy(Lm, [max(CT[k]["ov_ss"] - CT[k]["ov_ct"], 1e-5) for k in ks], mk, color=col, ms=6, mfc="none", mew=1.4)
        axs[1].semilogy(Lm, [max(CT[k]["ov_ss"] - CT[k]["ov_bch4"], 1e-5) for k in ks], mk, color=col, ms=4, alpha=0.6)
    axs[0].set_xlabel("$\\Lambda=\\|T\\,|\\Phi\\rangle\\|$"); axs[0].set_ylabel("energy-optimal scale $s^*$"); axs[0].grid(alpha=0.3)
    axs[0].legend(fontsize=7.5, loc="upper right"); axs[0].set_title("(a) collective tangent rule", fontsize=10)
    axs[1].set_xlabel("$\\Lambda$"); axs[1].set_ylabel("$\\gamma^2(s^*)-\\gamma^2(s_{\\rm rule})$"); axs[1].grid(alpha=0.3, which="both")
    axs[1].axhline(0.005, color="0.5", ls=":", lw=1); axs[1].set_ylim(5e-6, 0.2)
    axs[1].set_title("(b) overlap loss: open = $s_{\\rm ct}$, filled = $s_{\\rm BCH4}$", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{F}/fig_rule.pdf")

SPA = {}
if os.path.exists(os.path.join(C, "results_exp50_spa_circuit.json")):
    SPA = {k: v for k, v in J("results_exp50_spa_circuit.json").items() if not k.startswith("_")}
def fig_cost():
    cases = [("ladder12_1.5", "H$_{12}$ $2\\times6$ ladder"), ("lattice12_1.5", "H$_{12}$ $3\\times4$ lattice"), ("chain12_1.5", "H$_{12}$ chain"), ("N2_2.4", "N$_2$ 2.4 Å, CAS(10,12)")]
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.3), sharey=False)
    for ax, (k, title) in zip(axs, cases):
        q = Q[k]; sc = q["scc"]; mp = q["mps"]
        if k in M: lo = {L_: M[k]["lucj"][L_]["ov_s1"] for L_ in ("1", "2", "4")}; det = M[k]["det"]; hf = M[k]["ov_hf"]; ovd = M[k]["trot"][max(M[k]["trot"], key=int)]["ov"]
        else: lo = {L_: L[k]["lucj"][L_]["ov_s1"] for L_ in ("1", "2", "4")}; det = K[k]["det"]; hf = E38[k]["ov_hf"]; ovd = K[k]["trot"]["1"]["ov"]
        fr = ("0.1", "0.2", "1.0")
        ax.plot([sc[f]["cx_full"] for f in fr], [sc[f]["r"]["1"]["ov"] for f in fr], "D-", color="C0", lw=2, label="sCC-ref 10/20/100% ($r=1$)")
        ax.plot([sc[f]["cx_line"] for f in fr], [sc[f]["r"]["1"]["ov"] for f in fr], "D--", color="C0", mfc="none", lw=1, label="  same, linear chain")
        if len(sc["1.0"]["r"]) > 1:
            rr = sorted(sc["1.0"]["r"], key=int)
            ax.plot([int(r) * sc["1.0"]["cx_full"] for r in rr], [sc["1.0"]["r"][r]["ov"] for r in rr], "o-", color="C9", ms=4, label="sCC-ref all, $r=1,2,4,8$")
        Ds = sorted(mp, key=int)
        ax.plot([mp[D]["cx_full"] for D in Ds], [mp[D]["ov"] for D in Ds], "v-", color="C4", label="MPS $D=8,16,32$")
        ax.plot([mp[D]["cx_line"] for D in Ds], [mp[D]["ov"] for D in Ds], "v--", color="C4", mfc="none", lw=1, label="  same, linear chain")
        ax.plot([q["lucj"][L_]["cx_full"] for L_ in ("1", "2", "4")], [lo[L_] for L_ in ("1", "2", "4")], "x-.", color="C1", label="LUCJ $L=1,2,4$")
        ax.plot([det["cnot_match"]], [ovd], "*", ms=11, color="C2", label="largest det. (oracle, est.)")
        if k in LOC:
            fl = ("0.05", "0.1", "0.2")
            ax.plot([LOC[k][f]["cx_full"] for f in fl], [LOC[k][f]["ov"] for f in fl], "s-", color="C2", ms=5, label="sCC-ref PM orbitals 5/10/20%")
            ax.plot([LOC[k][f]["cx_line"] for f in fl], [LOC[k][f]["ov"] for f in fl], "s--", color="C2", mfc="none", ms=5, lw=1, label="  same, linear chain")
        if k in SPA:
            ax.plot([SPA[k]["cx_full"]], [SPA[k]["ov"]], "P", ms=8, color="C5", label="SPA-OO")
            ax.plot([SPA[k]["cx_line"]], [SPA[k]["ov"]], "P", ms=8, mfc="none", color="C5", label="  same, linear chain")
        ax.axhline(hf, color="0.55", ls="--", lw=1, label="HF")
        ax.set_xscale("log"); ax.set_title(title, fontsize=10); ax.set_xlabel("compiled CNOT count"); ax.grid(alpha=0.3)
    axs[0].set_ylabel("$\\gamma^2$"); axs[3].legend(fontsize=6.5, loc="lower right"); axs[2].legend(*zip(*[(h, l) for h, l in zip(*axs[2].get_legend_handles_labels()) if "PM" in l or l.startswith("  same, linear chain") and False]), fontsize=6.5, loc="lower right"); fig.tight_layout(); fig.savefig(f"{F}/fig_cost.pdf")

E46 = {}
for fn in glob.glob(os.path.join(C, "results_exp46_[abc].json")): E46.update(json.load(open(fn)))
E2E = ["chain10_1.5", "ladder10_1.5", "chain12_1.5", "ladder12_1.5", "lattice12_1.5", "N2_2.0", "N2_2.4"]
REFS = [("HF", "HF"), ("LUCJ L=4", "LUCJ$_4$"), ("UCC s=1", "UCC $s{=}1$"), ("sCC exact", "sCC-ref (exact exp.)"), ("sCC 10% r=1", "sCC-ref 10\\%, $r{=}1$")]
def best46(v, name):
    r = v["refs"][name]; b = r["best_shots"]
    if not b: return r["p0"], None, None
    f = r["best_dt_factor"]; rows = r["by_dt"][str(f)]["rows"]
    n = min(int(nn) for nn, x in rows.items() if x["shots"] and abs(x["shots"] - b) <= 1e-9 * b)
    return r["p0"], b, (n - 1) * f * v["dt"]
def tab_e2e():
    rt = lambda x: f"{x:.0f}" if x < 1000 else sci(x)
    """end-to-end QKSD measurement counts at 20-24 qubits (exp46)"""
    rows = []
    for k in E2E:
        if k not in E46: continue
        v = E46[k]; lab = {"N2_2.0": "N$_2$ 2.0", "N2_2.4": "N$_2$ 2.4"}.get(k) or nm(k)
        cells = []
        for name, _ in REFS:
            p0, b, _t = best46(v, name)
            pp = f"{p0:.3f}" if p0 >= 1e-3 else f"{p0:.0e}".replace("e-0", "e-")
            cells.append(f"\\makecell{{{pp}\\\\{'n.r.' if b is None else sci(b)}}}")
        _, bh, _ = best46(v, "HF"); _, bs, _ = best46(v, "sCC 10% r=1"); _, bl, _ = best46(v, "LUCJ L=4")
        rows.append(f"{lab} & " + " & ".join(cells) + f" & {rt(bh/bs)} & {rt(bl/bs)}\\\\[2pt]")
    open(f"{T}/tab_e2e.tex", "w").write("\\begin{tabular}{lccccccc}\n\\toprule\n"
        "System & " + " & ".join(l for _, l in REFS) + " & HF/10\\% & LUCJ/10\\%\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
def fig_e2e():
    ks = [k for k in E2E if k in E46]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    sty = {"HF": ("o", "0.55"), "LUCJ L=4": ("x", "C1"), "UCC s=1": ("s", "C3"), "sCC exact": ("D", "C0"), "sCC 10% r=1": ("D", "C9")}
    for j, (name, lab) in enumerate(REFS):
        mk, col = sty[name]; xs = np.arange(len(ks)) + (j - 2) * 0.12; ys = []
        for k in ks:
            p0, b, _t = best46(E46[k], name); ys.append(b if b else 3e15)
        ax.scatter(xs, ys, marker=mk, color=col, s=28, label=lab.replace("\\%", "%").replace("{=}", "="), facecolors=col if mk in "x" else ("none" if name == "sCC 10% r=1" else col), linewidths=1.3)
    ax.axhline(2e15, color="k", lw=0.6, ls=":"); ax.text(len(ks) - 0.6, 2.4e15, "not reached", fontsize=7, ha="right")
    labs = {"N2_2.0": "N$_2$ 2.0", "N2_2.4": "N$_2$ 2.4"}
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([labs.get(k) or nm(k).replace(" 1.5", "") for k in ks], fontsize=7.5)
    ax.set_yscale("log"); ax.set_ylim(5e7, 6e15); ax.set_ylabel("QKSD measurements to 1.6 mHa")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.17), frameon=False)
    fig.tight_layout(); fig.savefig(f"{F}/fig_e2e.pdf")


# QPE (QCELS) and SPA-OO Krylov at 20-24 qubits (exp48). CCSD-based references must come from the same
# environment as exp46 (system Python): for N2 the pruned sCC and LUCJ are taken from the *_cc*.json reruns,
# for the H12 ladder and lattice (RCCSD not converged) all CCSD-based references from results_exp48_b_cc.json.
Q48 = {}
for fn in ("results_exp48_a.json", "results_exp48_d.json", "results_exp48_b_cc.json", "results_exp48_d_cc20.json", "results_exp48_d_cc24.json"):
    if not os.path.exists(os.path.join(C, fn)): continue
    for k, v in J(fn).items(): Q48.setdefault(k, {}).update(v["refs"])
for k, v in Q48.items():          # every CCSD-based state must be the one of exp46
    for r, x in v.items():
        if r in E46.get(k, {}).get("refs", {}): assert abs(x["p0"] - E46[k]["refs"][r]["p0"]) < 1e-4, (k, r, x["p0"], E46[k]["refs"][r]["p0"])
REFS48 = REFS + [("SPA-OO", "SPA-OO")]
def tab_qpe():
    ft = lambda t: "n.r." if t is None else f"{t:.0f}"
    rows = []
    for k in E2E:
        if k not in Q48: continue
        lab = {"N2_2.0": "N$_2$ 2.0", "N2_2.4": "N$_2$ 2.4"}.get(k) or nm(k); cells = []
        for name, _ in REFS48:
            x = Q48[k].get(name)
            cells.append("--" if x is None else f"{ft(x['qcels']['0.0'])}\\,/\\,{ft(x['qcels']['0.05'])}")
        rows.append(f"{lab} & " + " & ".join(cells) + "\\\\")
    open(f"{T}/tab_qpe.tex", "w").write("\\begin{tabular}{lcccccc}\n\\toprule\nSystem & " + " & ".join(l for _, l in REFS48)
        + "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

def tab_local():
    """pruned sCC-ref in canonical and Pipek-Mezey orbitals for the chains (exp52-54), with MPS D=32 for reference"""
    rows = []
    for k in ("chain8_1.5", "chain10_1.5", "chain12_1.5"):
        sc = Q[k]["scc"]["0.1"]; lo = LOC[k]; mp = Q[k]["mps"]["32"]
        cell = lambda ov, a, b: f"{f3(ov)} @ {kc(a)} ({kc(b)})"
        kr = lambda name: (sci(E46[k]["refs"][name]["best_shots"]) if k in E46 else "--")
        e = E53.get(k, {}).get("refs", {})
        ke = lambda fr: sci(e[f"sCC-loc {fr}"]["best_shots"]) if f"sCC-loc {fr}" in e else "--"
        qe = lambda fr: (f"{e[f'sCC-loc {fr}']['qcels']['0.05']:.0f}" if f"sCC-loc {fr}" in e else "--")
        q48 = Q48.get(k, {}).get("sCC 10% r=1")
        mc = R54[k]["canon"]["0.1"]["m"]
        rows.append(f"{nm(k)} & canonical, 10\\% & {mc} & {cell(sc['r']['1']['ov'], sc['cx_full'], sc['cx_line'])} & " + (f"{kr('sCC 10% r=1')} & {q48['qcels']['0.05']:.0f}\\\\" if q48 else "-- & --\\\\"))
        for fr, lab in (("0.05", "PM, 5\\%"), ("0.1", "PM, 10\\%")):
            rows.append(f" & {lab} & {lo[fr]['m']} & {cell(lo[fr]['ov'], lo[fr]['cx_full'], lo[fr]['cx_line'])} & {ke(fr)} & {qe(fr)}\\\\")
        rows.append(f" & MPS $D{{=}}32$ & & {cell(mp['ov'], mp['cx_full'], mp['cx_line'])} & -- & --\\\\[2pt]")
    open(f"{T}/tab_local.tex", "w").write("\\begin{tabular}{llcccc}\n\\toprule\nSystem & circuit & $m$ & $\\gamma^2$ @ CX (line) & QKSD meas. & QCELS $T$\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
def tab_spa():
    """SPA-OO (exp48 states, exp50 compiled circuits) versus HF and pruned sCC-ref, 20-24 qubits"""
    rows = []
    for k in E2E:
        if k not in SPA: continue
        npz = os.path.join(C, f"spa_exp48_{k}.npz")      # SPA-OO state + info (exp48); the info alone is in results_spa_exp48_info.json
        info = json.loads(str(np.load(npz)["info"])) if os.path.exists(npz) else J("results_spa_exp48_info.json")[k]
        de = 1e3 * (info["e_spa"] - E46[k]["e0"]); sc = Q[k]["scc"]["0.1"]; sp = SPA[k]
        hf = E46[k]["refs"]["HF"]["p0"]; ucc = E46[k]["refs"]["sCC exact"]["p0"]
        lab = {"N2_2.0": "N$_2$ 2.0", "N2_2.4": "N$_2$ 2.4"}.get(k) or nm(k)
        rows.append(f"{lab} & {hf:.3f} & {sp['ov']:.3f} & {de:.0f} & {sp['cx_full']} ({sp['cx_line']}) & {sc['r']['1']['ov']:.3f} & {kc(sc['cx_full'])} ({kc(sc['cx_line'])}) & {ucc:.3f}\\\\")
    open(f"{T}/tab_spa.tex", "w").write("\\begin{tabular}{lccccccc}\n\\toprule\n"
        " & HF & \\multicolumn{3}{c}{SPA-OO} & \\multicolumn{2}{c}{sCC-ref 10\\%, $r{=}1$} & sCC-ref\\\\\n"
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\n"
        "System & $\\gamma^2$ & $\\gamma^2$ & $\\Delta E$ (mHa) & CX & $\\gamma^2$ & CX & $\\gamma^2$ (exact exp.)\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

def fig_rotation():
    """schematic: rotation in the plane of |Phi> and |chi>, for two values of Lambda from exp44 (H12 chain, 3x4 lattice)"""
    CT = J("results_exp44_h_a.json"); CT.update(J("results_exp44_h_b.json")); CT.update(J("results_exp44_h_c.json"))
    cases = [("chain12_1.5", "H$_{12}$ chain 1.5 Å"), ("lattice12_1.5", "H$_{12}$ $3\\times4$ 1.5 Å")]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9))
    for ax, (k, lab) in zip(axs, cases):
        Lm = CT[k]["Lambda"]; th = np.arctan(Lm); x = np.linspace(-np.pi / 2 - 0.3, np.pi + 0.2, 300)
        ax.plot(np.cos(x), np.sin(x), color="0.85", lw=1)
        ax.annotate("", xy=(1.18, 0), xytext=(-1.2, 0), arrowprops=dict(arrowstyle="->", color="0.4", lw=0.8))
        ax.annotate("", xy=(0, 1.18), xytext=(0, -0.4), arrowprops=dict(arrowstyle="->", color="0.4", lw=0.8))
        ax.text(1.2, -0.12, "$|\\Phi\\rangle$", fontsize=9); ax.text(0.04, 1.14, "$|\\chi\\rangle$", fontsize=9)
        from matplotlib.lines import Line2D
        for ang, col, ls, lw in ((th, "k", "--", 1.0), (Lm, "C3", "-", 1.8), (CT[k]["s_star"] * Lm, "C0", "-", 1.8)):
            ax.annotate("", xy=(np.cos(ang), np.sin(ang)), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls))
        if ax is axs[1]:
            hs = [Line2D([], [], color="k", ls="--", lw=1.0), Line2D([], [], color="C3", lw=1.8), Line2D([], [], color="C0", lw=1.8)]
            fig.legend(hs, ["linearized CC: angle $\\arctan\\Lambda$", "UCC $s=1$: angle $\\Lambda$", "energy-optimal $s^*$: angle $s^*\\Lambda$"],
                       loc="lower center", ncol=3, fontsize=7.5, frameon=False)
        ax.set_title(f"{lab}: $\\Lambda={Lm:.2f}$, over-rotation {Lm - th:.2f} rad", fontsize=8)
        ax.set_aspect("equal"); ax.set_xlim(-1.35, 1.45); ax.set_ylim(-0.25, 1.3); ax.axis("off")
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{F}/fig_rotation.pdf")

if __name__ == "__main__":
    os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
    tab_scaling(); tab_rules(); tab_lucj(); tab_cost(); tab_mol(); tab_theory(); fig_size(); fig_rule(); fig_cost(); tab_e2e(); fig_e2e(); fig_rotation(); tab_spa(); tab_qpe(); tab_local(); print("tables and figures written")
