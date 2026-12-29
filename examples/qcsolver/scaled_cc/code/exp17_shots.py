"""Careful solver co-design without fixed-sigma artefacts.
For each (ADAPT variant, L, n):  e_ex = exact-matrix error;  delta = RMS(E_noisy - E_exact) at
sigma0=1e-4 (eps=10 sigma, 60 seeds; RMS includes the noise-induced downward bias).
Assuming linear scaling, required noise level sigma* solves  |e_ex| + 2 delta(sigma*) = 1.6 mHa.
Relative shot cost  ~ (#measured elements) / sigma*^2,  #elements = 1 (n=1) or 2n (Toeplitz H,S).
Validation: rerun at sigma*, report p90 and violation rate.
CNOT_total = prep*(3 if n>=2 else 1) + 2*Trotter*(n-1)."""
import numpy as np, json, sys, time
from fbqk import *
from costs import driver_cnots
from exp10_prep import systems
from exp12_noise import trotter_cnots
TGT=1.6; S0=1e-4
names=sys.argv[1:] or list(systems); out={}
def est(P,st,n,sig,seeds,e0):
    return np.array([1e3*(qkd(P,st,list(range(n)),eps=10*sig,noise=sig,rng=np.random.default_rng(s))[0][0]-e0) for s in range(seeds)])
for name in names:
    t0=time.time(); atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); e0=P.e0; M=len(P.pool)
    cost=np.array([driver_cnots(l,P.sp.n) for l in P.labels]); tc=trotter_cnots(m)
    D=np.pi/(P.evals[-1]-P.evals[0]); rows=[]
    for lab,mi in (("full",500),("it2",2)):
        h=P.adapt_vqe(L=40,maxiter_opt=mi); eee=0; cands=[(0,0,P.phi0,0)]
        for x in h:
            eee+=2*M+x["nfev_step"]*(1+2*x["L"]); cands.append((x["L"],int(cost[x["ops"]].sum()),x["state"],eee))
        for (L,cn,psi,ee) in cands:
            c=P.evecs.T@psi
            for n in (1,2,3,5,7):
                st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(n)])
                eex=1e3*(qkd(P,st,list(range(n)),eps=10*S0)[0][0]-e0)
                if eex>=TGT: continue
                dev=est(P,st,n,S0,60,e0)-eex; delta=float(np.sqrt(np.mean(dev**2)))
                sig=S0*(TGT-max(eex,0))/(2*delta) if delta>0 else 1.0
                nel=1 if n==1 else 2*n
                rows.append(dict(var=lab,L=L,n=n,prep=cn,cnot=cn*(3 if n>=2 else 1)+2*tc*(n-1),
                                 eee=ee,eex=eex,delta0=delta,sigstar=sig,shots=nel/sig**2))
    # Pareto front (cnot, shots)
    rows.sort(key=lambda r:(r["cnot"],r["shots"])); front=[]; bestshots=np.inf
    for r in rows:
        if r["shots"]<bestshots: front.append(r); bestshots=r["shots"]
    # validate front points at sigma*
    for r in front:
        st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*(P.evecs.T@(P.phi0 if r["L"]==0 else None)))] ) if False else None
    print(f"== {name} ({time.time()-t0:.0f}s) Trotter/step {tc}; Pareto front (CNOT_total vs relative shots):")
    hcache={}
    for r in front:
        key=r["var"]
        if key not in hcache: hcache[key]=P.adapt_vqe(L=max(1,max(q["L"] for q in front if q["var"]==key)),maxiter_opt=(500 if key=="full" else 2))
        psi=P.phi0 if r["L"]==0 else hcache[key][r["L"]-1]["state"]
        c=P.evecs.T@psi; st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(r["n"])])
        errs=est(P,st,r["n"],r["sigstar"],100,e0)
        r["val_p90"]=float(np.percentile(errs,90)); r["val_viol"]=float(np.mean(errs<-TGT)); r["val_absp90"]=float(np.percentile(np.abs(errs),90))
        print(f"   {r['var']:4s} L={r['L']:2d} n={r['n']} prep {r['prep']:5d} CNOT_tot {r['cnot']:6d} | e_ex {r['eex']:6.3f} sigma* {r['sigstar']:.1e} shots_rel {r['shots']:.2e} EEE_adapt {r['eee']:.1e} | check at sigma*: p90 {r['val_p90']:.2f} |err|p90 {r['val_absp90']:.2f} viol {r['val_viol']:.2f}",flush=True)
    out[name]=dict(front=front,all=rows)
    json.dump(out,open(f"results_exp17_{'_'.join(names)}.json","w"),indent=1,default=float)
