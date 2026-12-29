"""exp18 redone with hardware-consistent Krylov noise (boss review, milestone 3).
Real-time Krylov from |psi>: H'_jk = h_{k-j}, S_jk = s_{k-j}, h_{-m} = conj(h_m), s_0 = 1.
Each Hadamard-test estimate is one random variable reused along its diagonal:
  h_0 real: N(0, (sigma*hn)^2);  h_m (m>=1): Re, Im each N(0,(sigma*hn)^2);  s_m (m>=1): Re, Im each N(0, sigma^2); s_0 exact.
Circuits per point: n=1 -> 1 ; n>=2 -> 1 + 2(n-1) + 2(n-1) = 4n-3.
sigma*: largest sigma with P(|err|>1.6 mHa) <= q over 100 seeds (q in 5%,10%,20%), eps = 10 sigma, bisection in log10 sigma."""
import numpy as np, json, sys, time
from fbqk import *
from costs import driver_cnots
from exp10_prep import systems
from exp12_noise import trotter_cnots
TGT=1.6; SEEDS=100; QS=(0.05,0.10,0.20)
def toeplitz(v):
    n=len(v); M=np.empty((n,n),complex)
    for j in range(n):
        for k in range(n): M[j,k]=v[k-j] if k>=j else np.conj(v[j-k])
    return M
def moments(P,psi,n,D,eref):
    w=np.abs(P.evecs.T@psi)**2; m=np.arange(n)
    ph=np.exp(-1j*np.outer(m,P.evals)*D)
    return ph@(w*(P.evals-eref)), ph@w          # h'_m, s_m
def noisy(h,s,sig,hn,rng):
    n=len(h); gh=rng.standard_normal(2*n-1); gs=rng.standard_normal(2*n-2)
    dh=np.zeros(n,complex); ds=np.zeros(n,complex)
    dh[0]=gh[0]; dh[1:]=gh[1:n]+1j*gh[n:]
    ds[1:]=gs[:n-1]+1j*gs[n-1:]
    return toeplitz(h+sig*hn*dh), toeplitz(s+sig*ds), dh*hn, ds
def errors(h,s,eref,hn,sig,e0,seed=1,ret_noise=False):
    rng=np.random.default_rng(seed); out=[]; nz=[]
    for _ in range(SEEDS):
        Hn,Sn,dh,ds=noisy(h,s,sig,hn,rng)
        out.append(1e3*(gevp(Hn,Sn,10*sig,1)[0][0]+eref-e0)); nz.append((dh,ds))
    return (np.array(out),nz) if ret_noise else np.array(out)
def sigstar(h,s,eref,hn,e0,q):
    fr=lambda ls: np.mean(np.abs(errors(h,s,eref,hn,10**ls,e0))>TGT)
    lo,hi=-7.0,-2.0
    if fr(lo)>q: return None
    for _ in range(8):
        mid=(lo+hi)/2
        if fr(mid)<=q: lo=mid
        else: hi=mid
    return 10**lo
if __name__=="__main__":
    names=sys.argv[1:] or list(systems); out={}
    for name in names:
        t0=time.time(); atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); e0=P.e0; M=len(P.pool)
        cost=np.array([driver_cnots(l,P.sp.n) for l in P.labels]); tc=trotter_cnots(m)
        D=np.pi/(P.evals[-1]-P.evals[0]); eref=P.energy(P.phi0); hn=max(abs(P.evals[0]-eref),abs(P.evals[-1]-eref))
        rows=[]
        for lab,mi in (("full",500),("it2",2)):
            hist=P.adapt_vqe(L=40,maxiter_opt=mi); eee=0; cands=[(0,0,P.phi0,0)]
            for x in hist:
                eee+=2*M+x["nfev_step"]*(1+2*x["L"]); cands.append((x["L"],int(cost[x["ops"]].sum()),x["state"],eee))
            for (L,cn,psi,ee) in cands:
                for n in (1,2,3,5,7):
                    h,s=moments(P,psi,n,D,eref); nel=1 if n==1 else 4*n-3
                    r=dict(var=lab,L=L,n=n,prep=cn,cnot=cn*(3 if n>=2 else 1)+2*tc*(n-1),eee=ee,nel=nel)
                    for q in QS:
                        sg=sigstar(h,s,eref,hn,e0,q)
                        r[f"sig_{q}"]=sg
                        r[f"final_{q}"]=None if sg is None else nel/sg**2
                        r[f"total_{q}"]=None if sg is None else (ee+nel)/sg**2
                    rows.append(r)
        out[name]=dict(all=rows,trotter=tc,hn=hn)
        print(f"== {name} ({time.time()-t0:.0f}s) Trotter/step {tc}")
        for q in QS:
            rr=sorted([r for r in rows if r[f"total_{q}"]],key=lambda r:(r["cnot"],r[f"total_{q}"])); b=np.inf
            print(f"  q={q:.2f} front:")
            for r in rr:
                if r[f"total_{q}"]<b:
                    b=r[f"total_{q}"]
                    print(f"    {r['var']:4s} L={r['L']:2d} n={r['n']} CNOT {r['cnot']:6d} sigma* {r[f'sig_{q}']:.1e} final {r[f'final_{q}']:.1e} total {r[f'total_{q}']:.1e}",flush=True)
        json.dump(out,open(f"results_exp19_{name}.json","w"),indent=1,default=float)
