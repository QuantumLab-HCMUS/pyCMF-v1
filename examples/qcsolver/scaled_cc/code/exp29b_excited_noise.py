"""Shot cost (Toeplitz noise, q=10%, 1.6 mHa) for ground root and first excited singlet root (same block): HF vs psi_s."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, json, sys
from scipy.sparse.linalg import expm_multiply
from fbqk import *
import exp19_toeplitz as X
from exp22_mrcc import systems, ccsd_active
from ucc_factors import factors
d=json.load(open('results_exp26.json')); out={}
def sig_root(h,s,eref,hn,etgt,root,q=0.10):
    def fr(ls):
        rng=np.random.default_rng(1); bad=0
        for _ in range(X.SEEDS):
            Hn,Sn,_,_=X.noisy(h,s,10**ls,hn,rng); e,_,_=gevp(Hn,Sn,10*10**ls,root+1)
            bad+= (len(e)<=root) or abs(1e3*(e[root]+eref-etgt))>X.TGT
        return bad/X.SEEDS
    lo,hi=-8.0,-2.0
    if fr(lo)>q: return None
    for _ in range(8):
        mid=(lo+hi)/2
        if fr(mid)<=q: lo=mid
        else: hi=mid
    return 10**lo
for name in sys.argv[1:]:
    atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); idp=list(range(P.sp.n)); hf=np.real(P.phi0)
    t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],P.sp.na,idp); F=factors(P,t1,t2)
    s=d[name]["s"]; r=d[name]["r"]; v=hf.copy()
    for _ in range(r):
        for _,c,K in F: v=expm_multiply(s*c*K/r,v)
    ev,V=P.evals,P.evecs; s2=np.real(np.einsum('ik,ik->k',V.conj(),P.S2@V))
    D=np.pi/(ev[-1]-ev[0]); eref=P.energy(P.phi0); hn=max(abs(ev[0]-eref),abs(ev[-1]-eref)); res={}
    for lab,psi in (("hf",hf),("s",v.astype(complex))):
        w=np.abs(V.T@psi)**2; tgt=[k for k in range(len(ev)) if w[k]>1e-8 and abs(s2[k])<1e-6]
        for n in (7,10,14):
            h,sv=X.moments(P,psi,n,D,eref); nel=4*n-3
            g=[sig_root(h,sv,eref,hn,ev[tgt[i]],i) for i in (0,1)]
            sh=[None if x is None else nel/x**2 for x in g]
            res[f"{lab}_n{n}"]=sh
            fm=lambda x:'--' if x is None else format(x,'.1e'); print(f"{name:9s} {lab:2s} n={n:2d} shots GS {fm(sh[0]):>8} | ES1 {fm(sh[1]):>8}",flush=True)
    out[name]=res
json.dump(out,open("results_exp29b.json","w"),indent=1,default=float)
