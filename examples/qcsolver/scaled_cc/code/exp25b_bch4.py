"""Scaled-CC Krylov: psi(s) = exp(s(T-T^dag))|HF>, T = classical RCCSD amplitudes; s chosen by 1-D energy
minimization on the device (cost: NLS evaluations at precision dE_ls), then real-time Krylov (exp19 Toeplitz noise, q=10%)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, json, sys, math
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import minimize_scalar
from fbqk import *
from exp22_mrcc import systems, ccsd_active, T_op, prep_cnot
from exp19_toeplitz import moments, sigstar
from exp12_noise import trotter_cnots
NLS=10; DE_LS=0.5e-3; MODE='bch4'
out={}
for name in sys.argv[1:]:
    atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); n=P.sp.n; idp=list(range(n)); hf=np.real(P.phi0)
    t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],P.sp.na,idp); A=(lambda T:(T-T.T).tocsr())(T_op(P,t1,t2,idp))
    eref=P.energy(P.phi0); hn=max(abs(P.evals[0]-eref),abs(P.evals[-1]-eref)); D=np.pi/(P.evals[-1]-P.evals[0]); tc=trotter_cnots(m)
    prep=prep_cnot(P,t1,t2,idp); ls=NLS*(hn/DE_LS)**2
    Ad=A.toarray(); X=P.H.copy(); c=[]
    for k in range(5): c.append(hf@X@hf); X=X@Ad-Ad@X      # classical BCH moments <HF|ad_A^k H|HF>, k<=4
    r=minimize_scalar(lambda s:sum(c[k]*s**k/math.factorial(k) for k in range(5)),bounds=(0,1.5),method="bounded"); rows=[]
    if MODE=="bch4": ls=0.0
    print(f"== {name} s*={r.x:.2f} prep {prep} Trotter {tc} line-search shots {ls:.1e}")
    for lab,s in (("s=1",1.0),("s*",r.x)):
        psi=expm_multiply(s*A,hf).astype(complex)
        for k in (1,2,3,5,7):
            h,sv=moments(P,psi,k,D,eref); sg=sigstar(h,sv,eref,hn,P.e0,0.10); nel=1 if k==1 else 4*k-3
            fin=None if sg is None else nel/sg**2; tot=None if sg is None else fin+(ls if lab=="s*" else 0)
            cn=prep*(3 if k>=2 else 1)+2*tc*(k-1); rows.append(dict(lab=lab,s=s,n=k,cnot=cn,final=fin,total=tot))
            print(f"  {lab:4s} n={k} CNOT {cn:6d} total {'--' if tot is None else f'{tot:.1e}'}",flush=True)
    out[name]=dict(s=r.x,rows=rows,ls=ls)
    json.dump(out,open(f"results_exp25b_{'_'.join(sys.argv[1:])}.json","w"),indent=1,default=float)
