"""Replace real-time Krylov by QSE on the ADAPT-it2 state (no time evolution, prep CNOT only).
QSE bases: singles (tau, tau^T), all pool ops (tau, tau^T), top-q by |A| ; compare to Krylov n=5.
Exact and noisy (same matrix-element noise model, eps=10 sigma, 50 seeds)."""
import numpy as np, json, sys
from fbqk import *
from costs import driver_cnots
from exp10_prep import systems
out={}
for name in (sys.argv[1:] or list(systems)):
    atom,kw=systems[name]; P=Problem(molecule(atom,**kw)); e0=P.e0
    cost=np.array([driver_cnots(l,P.sp.n) for l in P.labels]); D=np.pi/(P.evals[-1]-P.evals[0])
    h=P.adapt_vqe(L=16,maxiter_opt=2)
    sing=[i for i,l in enumerate(P.labels) if l[0]=="S"]
    print(f"== {name} dim {P.sp.dim} M {len(P.pool)} singles {len(sing)}",flush=True)
    R={}
    for L in [0,2,4,8,12,16]:
        if L>len(h): continue
        psi=P.phi0 if L==0 else h[L-1]["state"]; cn=0 if L==0 else int(cost[h[L-1]["ops"]].sum())
        A,_=P.signals(psi); order=np.argsort(-np.abs(A))
        def ops_of(idx): return [P.taus[i] for i in idx]+[P.taus[i].T.tocsr() for i in idx]
        bases={"QSE-S":ops_of(sing),"QSE-top5":ops_of(order[:5]),"QSE-top10":ops_of(order[:10]),
               "QSE-SD":ops_of(range(len(P.pool)))}
        row={"cnot":cn,"E":1e3*(P.energy(psi)-e0)}
        c=P.evecs.T@psi; st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(5)])
        def krylov_fn(eps,noise,rng): return qkd(P,st,list(range(5)),eps=eps,noise=noise,rng=rng)[0][0]
        fns={"Krylov5":(krylov_fn,5)}
        for b,ops in bases.items():
            fns[b]=((lambda ops: lambda eps,noise,rng: qse(P,psi,ops,eps=eps,noise=noise,rng=rng)[0][0])(ops), 1+len(ops))
        for b,(fn,k) in fns.items():
            ex=1e3*(fn(1e-10,0.0,None)-e0)
            nz={}
            for sig in (1e-4,1e-3):
                errs=np.array([1e3*(fn(10*sig,sig,np.random.default_rng(s))-e0) for s in range(50)])
                nz[sig]=(float(np.percentile(errs,10)),float(np.median(errs)),float(np.percentile(errs,90)),float(np.mean(errs<-1.6)))
            row[b]=dict(k=k,exact=ex,noisy=nz)
        R[L]=row
        print(f"  L={L:2d} CNOT {cn:5d} E_prep {row['E']:8.2f} | "+" | ".join(
            f"{b}(k={row[b]['k']}): ex {row[b]['exact']:7.3f}, 1e-3 med {row[b]['noisy'][1e-3][1]:7.2f} p90 {row[b]['noisy'][1e-3][2]:6.2f} v {row[b]['noisy'][1e-3][3]:.2f}"
            for b in fns),flush=True)
    out[name]=R
    json.dump(out,open(f"results_exp15_{name}.json","w"),indent=1,default=float)
