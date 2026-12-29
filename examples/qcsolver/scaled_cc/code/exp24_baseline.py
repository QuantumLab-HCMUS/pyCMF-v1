"""ADAPT(+Krylov) baseline (exp19 Toeplitz sigma*, q=10%; exp20 realistic loop shots) for the exp22 system set."""
import sys, json, runpy, numpy as np
import exp10_prep, exp19_toeplitz as X
from exp22_mrcc import systems as S2
exp10_prep.systems.update(S2); X.QS=(0.10,)
names=sys.argv[1:]
sys.argv=["exp19_toeplitz.py"]+names
g=runpy.run_path("exp19_toeplitz.py",run_name="__main__")
from fbqk import *
for name in names:
    d=json.load(open(f"results_exp19_{name}.json"))[name]; hn=d["hn"]; rows=d["all"]
    atom,kw=S2[name]; P=Problem(molecule(atom,**kw)); M=len(P.pool); steps={}
    for lab,mi in (("full",500),("it2",2)):
        h=P.adapt_vqe(L=40,maxiter_opt=mi); prev=P.phi0; Eprev=P.energy(P.phi0); st=[]
        for x in h:
            gg=np.sort(np.abs(P.signals(prev)[0]))[::-1]
            st.append(dict(gap=gg[0]-gg[1],dE=Eprev-x["E"],nf=x["nfev_step"],l=x["L"])); prev=x["state"]; Eprev=x["E"]
        steps[lab]=st
    res=[]
    for r in rows:
        sg=r["sig_0.1"]
        if not sg: continue
        real=r["nel"]/sg**2
        for s in steps[r["var"]][:r["L"]]:
            real+=2*M/max(s["gap"]/(3*hn),sg)**2+s["nf"]*(1+2*s["l"])/max(s["dE"]/(3*hn),sg)**2
        res.append(dict(r,real=real))
    json.dump(res,open(f"results_exp24_{name}.json","w"),indent=1,default=float)
    print(f"## {name} realistic-best:")
    for f,lab in ((lambda x:x["n"]==1,"n=1"),(lambda x:x["n"]>=2,"Krylov")):
        c=[x for x in res if f(x)]
        if c: b=min(c,key=lambda x:x["real"]); print(f"   {lab:6s} {b['var']} L={b['L']} n={b['n']} CNOT {b['cnot']} real {b['real']:.1e}")
        else: print(f"   {lab:6s} none reaches target")
    sys.stdout.flush()
