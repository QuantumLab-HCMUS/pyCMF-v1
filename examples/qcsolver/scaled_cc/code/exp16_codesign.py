"""Solver co-design: choose ADAPT depth L (full BFGS or it2) and Krylov size n (n=1 = plain VQE
energy) to minimise TOTAL CNOT under matrix-element noise.
Accept (L,n) if, over 50 seeds: p90 error <= 1.6 mHa AND violation rate (err < -1.6) <= 5%.
Total CNOT = prep*(3 if n>=2 else 1)   [controlled prep in Hadamard test, conservative x3]
           + 2*Trotter*(n-1)            [1 first-order Trotter step per Delta, x2 control]
Delta = pi/spread, eps = 10 sigma.  Also EEE of the ADAPT part."""
import numpy as np, json, sys, time
from fbqk import *
from costs import driver_cnots
from exp10_prep import systems
from exp12_noise import trotter_cnots
SIG=float(sys.argv[1]); names=sys.argv[2:] or list(systems)
out={}
for name in names:
    t0=time.time(); atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); e0=P.e0; M=len(P.pool)
    cost=np.array([driver_cnots(l,P.sp.n) for l in P.labels]); tc=trotter_cnots(m)
    D=np.pi/(P.evals[-1]-P.evals[0])
    R={}
    for lab,mi in (("full",500),("it2",2)):
        h=P.adapt_vqe(L=40,maxiter_opt=mi); eee=0; cands=[(0,0,P.phi0,0)]
        for x in h:
            eee+=2*M+x["nfev_step"]*(1+2*x["L"])
            cands.append((x["L"],int(cost[x["ops"]].sum()),x["state"],eee))
        best=None; table=[]
        for (L,cn,psi,ee) in cands:
            c=P.evecs.T@psi
            for n in (1,2,3,5,7):
                st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(n)])
                errs=np.array([1e3*(qkd(P,st,list(range(n)),eps=10*SIG,noise=SIG,rng=np.random.default_rng(s))[0][0]-e0) for s in range(50)])
                p90=float(np.percentile(errs,90)); viol=float(np.mean(errs<-1.6))
                tot=cn*(3 if n>=2 else 1)+2*tc*(n-1)
                ok=p90<=1.6 and viol<=0.05
                table.append((L,n,cn,tot,ee,float(np.median(errs)),p90,viol,ok))
                if ok and (best is None or tot<best[3]): best=(L,n,cn,tot,ee,float(np.median(errs)),p90,viol)
        R[lab]=dict(best=best,table=table)
    hf_only=[r for r in R["full"]["table"] if r[0]==0]
    out[name]=R
    print(f"== {name} sigma={SIG} Trotter/step {tc} ({time.time()-t0:.0f}s)")
    for lab in ("full","it2"):
        b=R[lab]["best"]
        print(f"   ADAPT-{lab:4s} best: " + ("none reaches target" if b is None else
              f"L={b[0]} n={b[1]} prepCNOT {b[2]} TOTAL {b[3]} EEE {b[4]} | med {b[5]:.2f} p90 {b[6]:.2f} viol {b[7]:.2f}"),flush=True)
    print("   HF + Krylov only: "+"; ".join(f"n={r[1]} p90 {r[6]:.2f} v {r[7]:.2f} tot {r[3]}" for r in hf_only),flush=True)
    json.dump(out,open(f"results_exp16_{SIG}_{'_'.join(names)}.json","w"),indent=1,default=float)
