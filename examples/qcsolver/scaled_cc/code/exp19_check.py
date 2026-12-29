"""Boss check #4: H6, ADAPT-it2 L=24, n=7: empirical error spread vs first-order c^H(dH' - E' dS)c,
under Toeplitz noise (new) and independent-entry noise (old exp18 model)."""
import numpy as np
from fbqk import *
from exp10_prep import systems
from exp19_toeplitz import moments, toeplitz, noisy, sigstar
atom,kw=systems["H6_1.5"]; P=Problem(molecule(atom,**kw)); e0=P.e0
D=np.pi/(P.evals[-1]-P.evals[0]); eref=P.energy(P.phi0); hn=max(abs(P.evals[0]-eref),abs(P.evals[-1]-eref))
psi=P.adapt_vqe(L=24,maxiter_opt=2)[23]["state"]; n=7
h,s=moments(P,psi,n,D,eref); H0,S0=toeplitz(h),toeplitz(s)
for sig in (2e-4,1.4e-3):
    E,C,k=gevp(H0,S0,10*sig,1); c=C[:,0]; Ep=E[0]
    print(f"sigma {sig:.1e}: noiseless E-E0 {1e3*(Ep+eref-e0):.3f} mHa, kept {k}, ||c||_1/||c||_2 {np.abs(c).sum()/np.linalg.norm(c):.2f}")
    for model in ("toeplitz","independent"):
        rng=np.random.default_rng(7); emp=[]; fo=[]
        for _ in range(400):
            if model=="toeplitz":
                Hn,Sn,_,_=noisy(h,s,sig,hn,rng); dH,dS=Hn-H0,Sn-S0
            else:
                X=rng.standard_normal((n,n))+1j*rng.standard_normal((n,n)); Y=rng.standard_normal((n,n))+1j*rng.standard_normal((n,n))
                dH=sig*hn*(X+X.conj().T)/2; dS=sig*(Y+Y.conj().T)/2; Hn,Sn=H0+dH,S0+dS
            emp.append(1e3*(gevp(Hn,Sn,10*sig,1)[0][0]-Ep)); fo.append(1e3*np.real(c.conj()@(dH-Ep*dS)@c))
        emp,fo=np.array(emp),np.array(fo)
        print(f"   {model:11s}: std empirical {emp.std():.3f}  std 1st-order {fo.std():.3f}  corr {np.corrcoef(emp,fo)[0,1]:.3f}  mean shift {emp.mean():+.3f} mHa")
