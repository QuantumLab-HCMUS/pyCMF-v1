"""Validate every point on the (CNOT_total, total-shots) Pareto front of exp17 at its sigma*."""
import numpy as np, json, glob
from fbqk import *
from exp10_prep import systems
res={}
for f in sorted(glob.glob("results_exp17_*.json")):
    for name,d in json.load(open(f)).items():
        rows=d["all"]
        for r in rows: r["tot_shots"]=(r["eee"]+(1 if r["n"]==1 else 2*r["n"]))/r["sigstar"]**2
        rows.sort(key=lambda r:(r["cnot"],r["tot_shots"])); front=[]; b=np.inf
        for r in rows:
            if r["tot_shots"]<b: front.append(r); b=r["tot_shots"]
        atom,kw=systems[name]; P=Problem(molecule(atom,**kw)); e0=P.e0; D=np.pi/(P.evals[-1]-P.evals[0])
        H={v:P.adapt_vqe(L=max([1]+[r["L"] for r in front if r["var"]==v]),maxiter_opt=(500 if v=="full" else 2)) for v in ("full","it2")}
        print(f"== {name}")
        for r in front:
            psi=P.phi0 if r["L"]==0 else H[r["var"]][r["L"]-1]["state"]
            c=P.evecs.T@psi; st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(r["n"])])
            errs=np.array([1e3*(qkd(P,st,list(range(r["n"])),eps=10*r["sigstar"],noise=r["sigstar"],rng=np.random.default_rng(1000+s))[0][0]-e0) for s in range(200)])
            r["v_p90abs"]=float(np.percentile(np.abs(errs),90)); r["v_viol"]=float(np.mean(errs<-1.6)); r["v_over"]=float(np.mean(errs>1.6))
            print(f"   {r['var']:4s} L={r['L']:2d} n={r['n']} CNOT {r['cnot']:6d} shots_total {r['tot_shots']:.1e} | 200 seeds at sigma*: |err| p90 {r['v_p90abs']:.2f}  P(err>1.6) {r['v_over']:.2f}  P(err<-1.6) {r['v_viol']:.2f}",flush=True)
        res[name]=front
json.dump(res,open("results_exp17_front_validated.json","w"),indent=1,default=float)
