"""S3 stage A: exact CT-Krylov == real-time Krylov on H from |Phi_A> = e^{A}|HF>, A = T - T^dag
with classical amplitudes (MP2 or CCSD, frozen core = CASCI core). No optimizer, no ADAPT loop."""
import numpy as np, json, sys, time
from scipy.sparse.linalg import expm_multiply
from pyscf import mp, cc
from fbqk import *
from exp10_prep import systems
from exp19_toeplitz import moments, sigstar
def T_op(P,m,t1,t2):
    """T = sum t1[i,a] E_ai + 1/2 sum t2[i,j,a,b] E_ai E_bj (pyscf RCCSD convention)."""
    E=P.sp._E; no=P.sp.na; n=P.sp.n; T=0*E[0][0]
    for i in range(no):
        for a in range(no,n):
            if t1 is not None and abs(t1[i,a-no])>1e-12: T=T+t1[i,a-no]*E[a][i]
            for j in range(no):
                for b in range(no,n):
                    c=t2[i,j,a-no,b-no]
                    if abs(c)>1e-12: T=T+0.5*c*(E[a][i]@E[b][j])
    return T.tocsr()
def amps(m,kind,ncore):
    mf=m["mf"]; fz=ncore or None
    if kind=="mp2": x=mp.MP2(mf,frozen=fz).run(verbose=0); return None,x.t2,x.e_tot
    x=cc.CCSD(mf,frozen=fz).run(verbose=0); return x.t1,x.t2,x.e_tot
if __name__=="__main__":
    names=sys.argv[1:] or list(systems); out={}; q=0.10
    for name in names:
        t0=time.time(); atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m)
        hf=np.real(P.phi0); e0=P.e0; D=np.pi/(P.evals[-1]-P.evals[0]); eref=P.energy(P.phi0)
        hn=max(abs(P.evals[0]-eref),abs(P.evals[-1]-eref)); res={}
        for kind in ("mp2","ccsd"):
            t1,t2,ecl=amps(m,kind,kw.get("ncore",0)); T=T_op(P,m,t1,t2)
            if kind=="ccsd":   # convention check: <HF|H e^T|HF> = E_CCSD
                eproj=hf@(P.H@expm_multiply(T,hf)); assert abs(eproj-ecl)<1e-6,(eproj,ecl)
            psi=expm_multiply((T-T.T).tocsr(),hf).astype(complex)
            ov=abs(P.psi0@psi)**2; e=P.energy(psi)
            rows=[]
            for n in (1,2,3,5,7):
                h,s=moments(P,psi,n,D,eref); nel=1 if n==1 else 4*n-3; sg=sigstar(h,s,eref,hn,e0,q)
                rows.append(dict(n=n,sig=sg,shots=None if sg is None else nel/sg**2))
            res[kind]=dict(e_cl=ecl,e_ucc=e,ov=ov,rows=rows,namp=int(np.sum(np.abs(t2)>1e-8)))
        ovhf=abs(P.psi0@hf)**2
        out[name]=dict(e0=e0,ehf=eref,ovhf=ovhf,**res)
        print(f"== {name} ({time.time()-t0:.0f}s) |<psi0|HF>|^2={ovhf:.4f}  E_HF-E0={1e3*(eref-e0):.1f} mHa")
        for k,r in res.items():
            print(f"  {k:4s} |<psi0|e^A HF>|^2={r['ov']:.4f}  E(e^A HF)-E0={1e3*(r['e_ucc']-e0):.2f} mHa  E_{k}-E0={1e3*(r['e_cl']-e0):.2f}")
            print("       "+"  ".join(f"n={x['n']}:"+("--" if x['shots'] is None else f"{x['shots']:.1e}") for x in r["rows"]),flush=True)
    json.dump(out,open(f"results_exp21_{'_'.join(names)}.json","w"),indent=1,default=float)
