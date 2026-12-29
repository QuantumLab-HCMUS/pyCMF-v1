"""Direct (no extrapolation) required noise level sigma* per (variant, L, n):
largest sigma with P(|err| > 1.6 mHa) <= 10% over 100 seeds, eps = 10 sigma, found by bisection
in log10(sigma) over [1e-7, 1e-2] (8 steps).  Then total shots ~ (EEE_adapt + #elements)/sigma*^2,
CNOT_total = prep*(3 if n>=2 else 1) + 2*Trotter*(n-1).  Pareto front over (CNOT, shots)."""
import numpy as np, json, sys, time
from fbqk import *
from costs import driver_cnots
from exp10_prep import systems
from exp12_noise import trotter_cnots
TGT=1.6; SEEDS=100
def make_mats(P,psi,n,D):
    c=P.evecs.T@psi; V=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(n)]).T
    eref=P.energy(P.phi0); Hs=V.conj().T@P.H@V-eref*(V.conj().T@V); Ss=V.conj().T@V
    hn=max(abs(P.evals[0]-eref),abs(P.evals[-1]-eref)); return Hs,Ss,eref,hn
def fail_rate(Hs,Ss,eref,hn,sig,e0,rng):
    k=Hs.shape[0]; bad=0
    for s in range(SEEDS):
        X=rng.standard_normal((k,k))+1j*rng.standard_normal((k,k)); Y=rng.standard_normal((k,k))+1j*rng.standard_normal((k,k))
        e=gevp(Hs+sig*hn*(X+X.conj().T)/2, Ss+sig*(Y+Y.conj().T)/2, 10*sig,1)[0][0]+eref
        bad+= abs(1e3*(e-e0))>TGT
    return bad/SEEDS
names=sys.argv[1:] or list(systems); out={}
for name in names:
    t0=time.time(); atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); e0=P.e0; M=len(P.pool)
    cost=np.array([driver_cnots(l,P.sp.n) for l in P.labels]); tc=trotter_cnots(m); D=np.pi/(P.evals[-1]-P.evals[0])
    rows=[]
    for lab,mi in (("full",500),("it2",2)):
        h=P.adapt_vqe(L=40,maxiter_opt=mi); eee=0; cands=[(0,0,P.phi0,0)]
        for x in h:
            eee+=2*M+x["nfev_step"]*(1+2*x["L"]); cands.append((x["L"],int(cost[x["ops"]].sum()),x["state"],eee))
        for (L,cn,psi,ee) in cands:
            for n in (1,2,3,5,7):
                Hs,Ss,eref,hn=make_mats(P,psi,n,D)
                lo,hi=-7.0,-2.0
                if fail_rate(Hs,Ss,eref,hn,10**lo,e0,np.random.default_rng(1))>0.10: continue
                for _ in range(8):
                    mid=(lo+hi)/2
                    if fail_rate(Hs,Ss,eref,hn,10**mid,e0,np.random.default_rng(1))<=0.10: lo=mid
                    else: hi=mid
                sig=10**lo; nel=1 if n==1 else 2*n
                rows.append(dict(var=lab,L=L,n=n,prep=cn,cnot=cn*(3 if n>=2 else 1)+2*tc*(n-1),eee=ee,
                                 sigstar=sig,shots_final=nel/sig**2,shots_total=(ee+nel)/sig**2))
    rows.sort(key=lambda r:(r["cnot"],r["shots_total"])); front=[]; b=np.inf
    for r in rows:
        if r["shots_total"]<b: front.append(r); b=r["shots_total"]
    out[name]=dict(front=front,all=rows,trotter=tc)
    print(f"== {name} ({time.time()-t0:.0f}s) Trotter/step {tc}")
    for r in front:
        print(f"   {r['var']:4s} L={r['L']:2d} n={r['n']} prep {r['prep']:5d} CNOT_tot {r['cnot']:6d} sigma* {r['sigstar']:.1e} shots_final {r['shots_final']:.1e} shots_total {r['shots_total']:.1e}",flush=True)
    json.dump(out,open(f"results_exp18_{name}.json","w"),indent=1,default=float)
