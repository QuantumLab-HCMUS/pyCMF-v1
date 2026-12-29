"""Pareto study: minimal prep CNOTs and measurement cost (EEE) to reach a target accuracy,
for prep alone and for prep + best-Delta real-time Krylov (n=3, n=5; exact matrices).
Adds ADAPT with truncated re-optimization (BFGS maxiter = 2, 5)."""
import numpy as np, json, sys, time
from fbqk import *
from costs import driver_cnots
from exp10_prep import systems, krylov, fb_points
out={}
TARGETS=[1.6,0.16]
for name in (sys.argv[1:] or list(systems)):
    atom,kw=systems[name]; t0=time.time()
    P=Problem(molecule(atom,**kw)); e0=P.e0; n=P.sp.n; M=len(P.pool)
    cost=np.array([driver_cnots(l,n) for l in P.labels]); C={}
    for lab,mi in [("ADAPT-BFGS",500),("ADAPT-BFGS-it5",5),("ADAPT-BFGS-it2",2)]:
        h=P.adapt_vqe(L=40,maxiter_opt=mi); pts=[(0,0,0,P.energy(P.phi0),P.phi0)]; eee=0
        for x in h:
            eee+=2*M+x["nfev_step"]*(1+2*x["L"])
            pts.append((int(cost[x["ops"]].sum()),eee,0,x["E"],x["state"]))
        C[lab]=pts
    g=P.adapt_greedy(L=80); pts=[(0,0,0,P.energy(P.phi0),P.phi0)]; cn=eee=0; prev=None
    for x in g:
        if x["op"]!=prev: cn+=int(cost[x["op"]])
        prev=x["op"]; eee+=2*M+5; pts.append((cn,eee,0,x["E"],x["state"]))
    C["ADAPT-greedy"]=pts
    for lab,kw_ in {"FB-Lyap-top1":dict(K=120,dt=0.5,w=1.0,mode="lyapunov",lag=False,hstep=False,topk=1,theta_max=1.0),
                    "FB-Lyap-top3":dict(K=80,dt=0.5,w=1.0,mode="lyapunov",lag=False,hstep=False,topk=3,theta_max=1.0),
                    "FB-Lyap-top1+H":dict(K=120,dt=0.5,w=1.0,mode="lyapunov",lag=False,topk=1,theta_max=1.0)}.items():
        C[lab]=fb_points(P,P.trajectory(**kw_),cost,M,False)
    R={}
    for lab,pts in C.items():
        rows=[]
        for p in pts:
            rows.append((p[0],p[1],p[2],1e3*(p[3]-e0),krylov(P,p[4],3),krylov(P,p[4],5)))
        R[lab]=rows
    out[name]=R
    print(f"== {name} ({time.time()-t0:.0f}s)  HF: E {1e3*(P.energy(P.phi0)-e0):.2f}, Kry3 {krylov(P,P.phi0,3):.3f}, Kry5 {krylov(P,P.phi0,5):.3f} mHa")
    for tgt in TARGETS:
        print(f"   target {tgt} mHa: method | (CNOT, EEE, Hsteps) to reach  E_prep / Kry3 / Kry5")
        for lab,rows in R.items():
            s=""
            for col in (3,4,5):
                hit=[r for r in rows if r[col]<=tgt]
                s+= f"  ({hit[0][0]:5d},{hit[0][1]:8.0f},{hit[0][2]:3d})" if hit else "  (   --   )            "
            print(f"   {lab:16s}{s}",flush=True)
    json.dump(out,open(f"results_exp11_{name}.json","w"),indent=1,default=float)
