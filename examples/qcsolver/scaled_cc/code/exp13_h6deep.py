"""H6: deeper truncated-ADAPT prep + Krylov under noise (same rules as exp12)."""
import numpy as np, json
from fbqk import *
from costs import driver_cnots
from exp10_prep import systems
atom,kw=systems["H6_1.5"]; P=Problem(molecule(atom,**kw)); e0=P.e0
cost=np.array([driver_cnots(l,P.sp.n) for l in P.labels])
D=np.pi/(P.evals[-1]-P.evals[0]); out={}
h=P.adapt_vqe(L=30,maxiter_opt=2)
for L in (12,16,20,24,30):
    x=h[L-1]; phi=x["state"]; row=[]
    for nk in (3,5,7):
        c=P.evecs.T@phi; st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(nk)])
        idx=list(range(nk)); ex=1e3*(qkd(P,st,idx,eps=1e-10)[0][0]-e0); cell=[ex]
        for sig in (1e-4,1e-3):
            errs=np.array([1e3*(qkd(P,st,idx,eps=10*sig,noise=sig,rng=np.random.default_rng(s))[0][0]-e0) for s in range(30)])
            cell+=[float(np.median(errs)),float(np.mean(errs<-1.6))]
        row.append(cell)
    out[L]=dict(cnot=int(cost[x["ops"]].sum()),Eprep=1e3*(x["E"]-e0),ovl=float(abs(np.vdot(P.psi0,phi))**2),res=row)
    print(f"L={L:2d} CNOT {out[L]['cnot']:5d} E_prep {out[L]['Eprep']:7.2f} ovl {out[L]['ovl']:.3f} | "+
          " | ".join(f"n={nk}: ex {c[0]:6.3f} s1e-4 {c[1]:6.3f}({c[2]:.2f}) s1e-3 {c[3]:6.3f}({c[4]:.2f})" for nk,c in zip((3,5,7),row)),flush=True)
json.dump(out,open("results_exp13.json","w"),indent=1,default=float)
