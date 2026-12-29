"""Noise distribution (10/50/90 percentiles, violation rate E < E0 - 1.6 mHa) for HF vs
truncated-ADAPT prep, Krylov n=5, Delta = pi/spread, eps = 10 sigma, 100 seeds.
Also Krylov cost: total evolution time (n-1)*Delta and a lower-bound CNOT estimate
(1 first-order Trotter step per Delta, x2 for control) -- prep-only CNOTs are reported separately."""
import numpy as np, json
from fbqk import *
from costs import driver_cnots
from exp10_prep import systems
from exp12_noise import trotter_cnots
NK=5; out={}
Lsel={"H4_1.5":8,"H4sq_1.5":4,"LiH_1.6":12,"BeH2_1.33":12,"H2O_eq":12,"H6_1.5":30}
for name,L in Lsel.items():
    atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); e0=P.e0
    cost=np.array([driver_cnots(l,P.sp.n) for l in P.labels])
    D=np.pi/(P.evals[-1]-P.evals[0]); tc=trotter_cnots(m)
    h=P.adapt_vqe(L=L,maxiter_opt=2); x=h[min(L,len(h))-1]
    preps={"HF":(P.phi0,0),f"ADAPT-it2 L={L}":(x["state"],int(cost[x["ops"]].sum()))}
    R={}
    for lab,(phi,cn) in preps.items():
        c=P.evecs.T@phi; st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(NK)])
        idx=list(range(NK)); r=dict(prep_cnot=cn, exact=1e3*(qkd(P,st,idx,eps=1e-10)[0][0]-e0))
        for sig in (1e-4,1e-3):
            errs=np.array([1e3*(qkd(P,st,idx,eps=10*sig,noise=sig,rng=np.random.default_rng(s))[0][0]-e0) for s in range(100)])
            r[str(sig)]=dict(p10=float(np.percentile(errs,10)),p50=float(np.median(errs)),p90=float(np.percentile(errs,90)),
                             viol=float(np.mean(errs<-1.6)))
        R[lab]=r
    krylov=dict(Tmax=(NK-1)*D, trotter_step_cnot=tc, krylov_cnot_lb=2*tc*(NK-1))
    out[name]=dict(Delta=D,krylov=krylov,res=R)
    print(f"== {name}: Delta {D:.3f}, Krylov n={NK}: T_max {(NK-1)*D:.2f}, controlled-Trotter CNOT lower bound ~{2*tc*(NK-1)} (1 step/Delta)")
    for lab,r in R.items():
        print(f"   {lab:16s} prep CNOT {r['prep_cnot']:5d} | exact {r['exact']:7.3f} | "+
              " | ".join(f"s{s}: p10 {r[s]['p10']:7.3f} p50 {r[s]['p50']:7.3f} p90 {r[s]['p90']:7.3f} viol {r[s]['viol']:.2f}" for s in ("0.0001","0.001")),flush=True)
json.dump(out,open("results_exp14.json","w"),indent=1,default=float)
