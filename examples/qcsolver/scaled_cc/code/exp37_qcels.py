"""QCELS-type single-ancilla phase estimation (dim<=400): fit Z(t_n)=g(t_n)=<phi|e^{-iHt_n}|phi> with r e^{-i theta t},
t_n = n T/N. Minimal max evolution time T for |theta-E0| < 1.6 mHa, noise-free and with Gaussian sample noise.
References: HF, psi_{s=1}, psi_{s*} (RCCSD amplitudes). Prior: theta in [E_ref-1.5, E_ref]."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, json
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import minimize_scalar
from fbqk import *
from exp22_mrcc import ccsd_active, T_op
def qcels(w,E,T,N,sig,rng):
    t=np.arange(1,N+1)*T/N; Z=(w[None,:]*np.exp(-1j*np.outer(t,E))).sum(1)
    if sig>0: Z=Z+sig*(rng.standard_normal(N)+1j*rng.standard_normal(N))
    Eref=float(w@E); L=lambda th:-abs(np.mean(Z*np.exp(1j*th*t)))
    grid=np.arange(Eref-1.5,Eref+1e-9,min(2e-3,0.25/T)); v=[L(g) for g in grid]; g0=grid[int(np.argmin(v))]
    return minimize_scalar(L,bounds=(g0-0.5/T-2e-3,g0+0.5/T+2e-3),method="bounded").x
cases=[("H4sq 1.5","H 0 0 0; H 1.5 0 0; H 1.5 1.5 0; H 0.02 1.5 0",{}),("H6 1.5","; ".join(f"H 0 0 {1.5*i}" for i in range(6)),{}),
       ("H6 2.0","; ".join(f"H 0 0 {2.0*i}" for i in range(6)),{}),("H6 2.5","; ".join(f"H 0 0 {2.5*i}" for i in range(6)),{}),
       ("N2 2.0","N 0 0 0; N 0 0 2.0",dict(ncore=4,nact=6)),("N2 2.5","N 0 0 0; N 0 0 2.5",dict(ncore=4,nact=6)),
       ("H2O 2x","O 0 0 0.2346; H 0 1.5144 -0.9384; H 0 -1.5144 -0.9384",dict(ncore=1))]
Ts=np.round(np.geomspace(2,3000,40),2); N=200; out={}
for lab,atom,kw in cases:
    m=molecule(atom,**kw); P=Problem(m); hf=np.real(P.phi0); n=P.sp.n
    ovs=np.abs(P.evecs.T@hf)**2; j=int(np.argmax(ovs>1e-8)); e0=P.evals[j]
    t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],P.sp.na,list(range(n))); A=(lambda T_:(T_-T_.T).tocsr())(T_op(P,t1,t2,list(range(n))))
    ss=minimize_scalar(lambda s:P.energy(expm_multiply(s*A,hf)),bounds=(0,1.5),method="bounded").x
    refs={"HF":hf,"s=1":expm_multiply(A,hf),"sCC":expm_multiply(ss*A,hf)}; row={}
    for name,phi in refs.items():
        w=np.abs(P.evecs.T@phi)**2; p0=w[j]; res={"p0":p0}
        for sig in (0.0,0.05):
            Tneed=None
            for T in Ts:
                errs=[abs(qcels(w,P.evals,T,N,sig,np.random.default_rng(k))-e0) for k in range(5 if sig else 1)]
                if max(errs)<1.6e-3: Tneed=float(T); break
            res[f"T_{sig}"]=Tneed
        row[name]=res
    out[lab]=row
    f=lambda r: f"p0 {r['p0']:.3f} T(noise-free) {r['T_0.0'] if r['T_0.0'] else '>3000'} T(sig=0.05) {r['T_0.05'] if r['T_0.05'] else '>3000'}"
    print(f"{lab:9s} | HF: {f(row['HF'])} | s=1: {f(row['s=1'])} | sCC: {f(row['sCC'])}",flush=True)
json.dump(out,open("results_exp37_qcels.json","w"),indent=1,default=float)
