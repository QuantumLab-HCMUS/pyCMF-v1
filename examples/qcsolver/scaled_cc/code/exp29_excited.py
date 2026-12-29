"""Excited states from scaled-CC Krylov (noise-free first): which singlet roots does the Krylov space from psi_s reach,
and how accurately, vs Krylov from HF. Target = excited singlets in the same symmetry block (weight > 1e-8 in psi)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, json, sys
from scipy.sparse.linalg import expm_multiply
from fbqk import *
from exp22_mrcc import systems, ccsd_active
from ucc_factors import factors
d=json.load(open('results_exp26.json')); out={}
for name in sys.argv[1:]:
    atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); idp=list(range(P.sp.n)); hf=np.real(P.phi0)
    t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],P.sp.na,idp); F=factors(P,t1,t2)
    s=d[name]["s"]; r=d[name]["r"]; v=hf.copy()
    for _ in range(r):
        for _,c,K in F: v=expm_multiply(s*c*K/r,v)
    ev,V=P.evals,P.evecs; s2=np.real(np.einsum('ik,ik->k',V.conj(),P.S2@V))
    D=np.pi/(ev[-1]-ev[0])
    res={}
    for lab,psi in (("hf",hf),("s",v)):
        w=np.abs(V.T@psi)**2; tgt=[k for k in range(len(ev)) if w[k]>1e-8 and abs(s2[k])<1e-6][:4]
        rows=[]
        for n in (3,5,7,10,14):
            c=V.T@psi; St=np.array([[np.sum(np.abs(c)**2*np.exp(-1j*ev*D*(j-i))) for j in range(n)] for i in range(n)])
            Ht=np.array([[np.sum(np.abs(c)**2*ev*np.exp(-1j*ev*D*(j-i))) for j in range(n)] for i in range(n)])
            e_,_,_=gevp(Ht,St,1e-10,4)
            rows.append(dict(n=n,err=[1e3*(e_[i]-ev[tgt[i]]) for i in range(min(len(e_),len(tgt)))]))
        res[lab]=dict(tgt_gap=[1e3*(ev[k]-ev[0]) for k in tgt],tgt_w=[w[k] for k in tgt],rows=rows)
        print(f"{name:9s} {lab:2s} gaps(mHa) "+" ".join(f"{1e3*(ev[k]-ev[0]):.0f}(w={w[k]:.0e})" for k in tgt[1:]),flush=True)
        for rw in rows: print("      n=%2d "%rw["n"]+" ".join(f"{x:9.2f}" for x in rw["err"]),flush=True)
    out[name]=res
json.dump(out,open("results_exp29.json","w"),indent=1,default=float)
