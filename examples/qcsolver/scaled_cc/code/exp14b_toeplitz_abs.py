import sys, numpy as np, json
sys.path.insert(0,'.')

from fbqk import *
from costs import driver_cnots
from exp10_prep import systems
from exp19_toeplitz import moments, errors
NK=5; out={}
Lsel={"H4_1.5":8,"H4sq_1.5":4,"LiH_1.6":12,"BeH2_1.33":12,"H2O_eq":12,"H6_1.5":30}
for name,L in Lsel.items():
    atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); e0=P.e0
    cost=np.array([driver_cnots(l,P.sp.n) for l in P.labels])
    D=np.pi/(P.evals[-1]-P.evals[0]); eref=P.energy(P.phi0); hn=max(abs(P.evals[0]-eref),abs(P.evals[-1]-eref))
    h_=P.adapt_vqe(L=L,maxiter_opt=2); x=h_[min(L,len(h_))-1]
    for lab,phi,cn in (("HF",P.phi0,0),(f"it2 L={L}",x["state"],int(cost[x["ops"]].sum()))):
        h,s=moments(P,phi,NK,D,eref); line=f"{name:10s} {lab:10s} prep {cn:5d}"
        for sig in (1e-4,1e-3):
            e=np.abs(errors(h,s,eref,hn,sig,e0))
            line+=f" | s{sig:g}: med|e| {np.median(e):8.3f} p90 {np.percentile(e,90):8.3f} P>1.6 {np.mean(e>1.6):.2f}"
        print(line,flush=True)
# backtracking energy evaluations
P=Problem(molecule(*systems["LiH_1.6"][:1],**systems["LiH_1.6"][1]))
for lag in (True,False):
    r=P.trajectory(K=40,dt=0.5,mode="lyapunov",w=1.0,lag=lag) if hasattr(P,'trajectory') else None
    if r: print("LiH lyap dt0.5 lag",lag,"err",1e3*(r['E'][-1]-P.e0),"attempts",r['attempts'])
