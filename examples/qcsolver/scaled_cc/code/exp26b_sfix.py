"""Scaled-CC Krylov, honest prep: s from classical BCH-4 (exp-of-sum model); the device prepares the
r-step Trotterized product (factors ordered by |amplitude|), r = smallest with |E_r - E_sum| < 1.6 mHa (r<=8).
Krylov from the actual product state; CNOT = r*prep*(3 if n>=2) + 2*Trotter*(n-1). Toeplitz noise, q=10%."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, json, sys, math
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import minimize_scalar
from fbqk import *
from exp22_mrcc import systems, ccsd_active, prep_cnot
from ucc_factors import factors
from exp19_toeplitz import moments, sigstar
from exp12_noise import trotter_cnots
import os; SFIX=os.environ.get("SFIX"); out={}
for name in sys.argv[1:]:
    atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); idp=list(range(P.sp.n)); hf=np.real(P.phi0)
    t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],P.sp.na,idp); F=factors(P,t1,t2); A=sum(c*K for _,c,K in F)
    Ad=A.toarray(); X=P.H.copy(); c=[]
    for k in range(5): c.append(hf@X@hf); X=X@Ad-Ad@X
    s=float(SFIX) if SFIX else minimize_scalar(lambda x:sum(c[k]*x**k/math.factorial(k) for k in range(5)),bounds=(0,1.5),method="bounded").x
    esum=P.energy(expm_multiply(s*A,hf))
    for r in range(1,9):
        v=hf.copy()
        for _ in range(r):
            for _,cc_,K in F: v=expm_multiply(s*cc_*K/r,v)
        if abs(P.energy(v)-esum)<1.6e-3: break
    psi=v.astype(complex); prep=prep_cnot(P,t1,t2,idp)
    eref=P.energy(P.phi0); hn=max(abs(P.evals[0]-eref),abs(P.evals[-1]-eref)); D=np.pi/(P.evals[-1]-P.evals[0]); tc=trotter_cnots(m)
    rows=[]
    for k in (1,2,3,5,7):
        h,sv=moments(P,psi,k,D,eref); sg=sigstar(h,sv,eref,hn,P.e0,0.10); nel=1 if k==1 else 4*k-3
        rows.append(dict(n=k,cnot=r*prep*(3 if k>=2 else 1)+2*tc*(k-1),shots=None if sg is None else nel/sg**2))
    out[name]=dict(s=s,r=r,prep=prep,e_sum=esum-P.e0,e_r=P.energy(v)-P.e0,ov=abs(P.psi0@v)**2,ccsd=e-P.e0,rows=rows)
    print(f"{name:9s} s={s:.2f} r={r} prep {r*prep}  E_r-E0 {1e3*(P.energy(v)-P.e0):6.1f} (sum {1e3*(esum-P.e0):6.1f}) | "+" ".join(f"n={x['n']}:{'--' if x['shots'] is None else format(x['shots'],'.1e')}@{x['cnot']}" for x in rows),flush=True)
json.dump(out,open(f"results_exp26_s{SFIX or 'bch'}.json","w"),indent=1,default=float)
