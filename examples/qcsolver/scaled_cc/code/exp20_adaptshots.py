"""Bracket ADAPT-loop shot cost (boss suggestion, milestone 3 recheck).
Pessimistic (as exp19): every ADAPT circuit at sigma*.
Realistic: step l (adds op l, state before = phi_{l-1}):
  gradient screening, 2M circuits at sigma_g = max((|g1|-|g2|)/(3 hn), sigma*)   [enough to rank top op]
  BFGS, nfev_l*(1+2l) circuits at sigma_E = max((E_{l-1}-E_l)/(3 hn), sigma*)     [tightens with step]
Final step: nel/sigma*^2 (Toeplitz nel = 4n-3). sigma* from exp19 at q=10%."""
import numpy as np, json
from fbqk import *
from exp10_prep import systems
out={}
for name in systems:
    d=json.load(open(f"results_exp19_{name}.json"))[name]; hn=d["hn"]; rows=d["all"]
    atom,kw=systems[name]; P=Problem(molecule(atom,**kw)); M=len(P.pool)
    steps={}
    for lab,mi in (("full",500),("it2",2)):
        h=P.adapt_vqe(L=40,maxiter_opt=mi); prev=P.phi0; Eprev=P.energy(P.phi0); st=[]
        for x in h:
            g=np.sort(np.abs(P.signals(prev)[0]))[::-1]
            st.append(dict(gap=g[0]-g[1],dE=Eprev-x["E"],nf=x["nfev_step"],l=x["L"]))
            prev=x["state"]; Eprev=x["E"]
        steps[lab]=st
    res=[]
    for r in rows:
        sg=r["sig_0.1"]
        if not sg: continue
        real=r["nel"]/sg**2
        for s in steps[r["var"]][:r["L"]]:
            sgg=max(s["gap"]/(3*hn),sg); sgE=max(s["dE"]/(3*hn),sg)
            real+=2*M/sgg**2+s["nf"]*(1+2*s["l"])/sgE**2
        res.append(dict(r,real=real,pess=r["total_0.1"],final=r["final_0.1"]))
    out[name]=res
    def best(f,key): 
        c=[x for x in res if f(x)]; return min(c,key=lambda x:x[key])
    print(f"== {name}")
    for key in ("final","real","pess"):
        a=best(lambda x:x["n"]==1,key); b=best(lambda x:x["n"]>=2,key)
        fmt=lambda x:f"{x['var']} L={x['L']} n={x['n']} CNOT {x['cnot']} final {x['final']:.1e} real {x['real']:.1e} pess {x['pess']:.1e}"
        print(f"  min {key:5s}: n=1 [{fmt(a)}]\n             n>=2 [{fmt(b)}]  -> n=1/n>=2 = {a[key]/b[key]:.2g}")
json.dump(out,open("results_exp20.json","w"),indent=1,default=float)
