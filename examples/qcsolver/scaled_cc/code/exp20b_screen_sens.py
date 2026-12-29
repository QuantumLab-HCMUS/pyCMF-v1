import numpy as np, json, sys
sys.path.insert(0,'.')
from fbqk import *
from exp10_prep import systems
for name in systems:
    d=json.load(open(f"results_exp19_{name}.json"))[name]; hn=d["hn"]; rows=d["all"]
    atom,kw=systems[name]; P=Problem(molecule(atom,**kw)); M=len(P.pool); nq=2*P.phi0.size and None
    steps={}
    for lab,mi in (("full",500),("it2",2)):
        h=P.adapt_vqe(L=40,maxiter_opt=mi); prev=P.phi0; Eprev=P.energy(P.phi0); st=[]
        for x in h:
            g=np.sort(np.abs(P.signals(prev)[0]))[::-1]
            st.append(dict(gap=g[0]-g[1],dE=Eprev-x["E"],nf=x["nfev_step"],l=x["L"]))
            prev=x["state"]; Eprev=x["E"]
        steps[lab]=st
    def cost(r,scr):  # scr: screening circuits per step
        sg=r["sig_0.1"]; fin=r["nel"]/sg**2; S=O=0
        for s in steps[r["var"]][:r["L"]]:
            sgg=max(s["gap"]/(3*hn),sg); sgE=max(s["dE"]/(3*hn),sg)
            S+=scr/sgg**2; O+=s["nf"]*(1+2*s["l"])/sgE**2
        return fin,S,O
    ok=[r for r in rows if r["sig_0.1"]]
    out=[]
    for scr_lab,scr in (("2M",2*M),("1 (gradients ~ 1 energy)",1),("0",0)):
        tot=lambda r: sum(cost(r,scr))
        a=min([r for r in ok if r["n"]==1],key=tot); b=min([r for r in ok if r["n"]>=2],key=tot)
        fa=cost(a,scr); fb=cost(b,scr)
        out.append(f"  screen={scr_lab:24s} ADAPT {a['var']} L={a['L']} [fin {fa[0]:.1e} scr {fa[1]:.1e} opt {fa[2]:.1e}] | Kry {b['var']} L={b['L']} n={b['n']} tot {sum(fb):.1e} | ratio {tot(a)/tot(b):.3g}")
    print("==",name,"M=",M); print("\n".join(out),flush=True)
