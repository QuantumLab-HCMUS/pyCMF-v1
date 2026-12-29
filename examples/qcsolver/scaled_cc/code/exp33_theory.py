"""Theory checks for the s-direction (all dims <= 400):
(1) two-level formula s_2lv = arctan(t)/t, t=||T|HF>||, vs exact s*, s_BCH2=-m1/m2, s_BCH4;
(2) size-intensivity: M far-separated identical fragments (H2) -> s* intensive, s_2lv not, overlaps multiplicative;
(3) heterogeneous fragments (H2 0.74 + H2 2.0, far apart): loss of a single global s."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, math, json
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import minimize_scalar
from fbqk import *
from exp22_mrcc import systems, ccsd_active, T_op
def setup(atom,kw={}):
    m=molecule(atom,**kw); P=Problem(m); n=P.sp.n; idp=list(range(n)); hf=np.real(P.phi0)
    t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],P.sp.na,idp); T=T_op(P,t1,t2,idp); A=(T-T.T).tocsr()
    return P,hf,A,T
def analyse(P,hf,A,T):
    t=np.linalg.norm(T@hf); s2l=math.atan(t)/t
    Ad=A.toarray(); X=P.H.toarray() if hasattr(P.H,"toarray") else P.H.copy(); m=[]
    for k in range(5): m.append(hf@X@hf); X=X@Ad-Ad@X
    E=lambda s:P.energy(expm_multiply(s*A,hf))
    ss=minimize_scalar(E,bounds=(0,1.5),method="bounded").x
    s4=minimize_scalar(lambda s:sum(m[k]*s**k/math.factorial(k) for k in range(5)),bounds=(0,1.5),method="bounded").x
    s2=-m[1]/m[2]
    g0=P.evecs[:,0]; ov=lambda s:abs(g0@expm_multiply(s*A,hf))**2
    return dict(t=t,s2lv=s2l,sBCH2=s2,sBCH4=s4,sstar=ss,ov_hf=ov(0),ov_s1=ov(1.0),ov_sstar=ov(ss),
                err_s1=1e3*(E(1.0)-P.e0),err_sstar=1e3*(E(ss)-P.e0),err_s2lv=1e3*(E(s2l)-P.e0))
out={}
print("(1) molecules")
for name in ["H4_1.5","H6_1.5","H4_2.0","H2O_2x","H4sq_1.5","N2_2.0","H6_2.0"]:
    atom,kw=systems[name]; r=analyse(*setup(atom,kw)); out[name]=r
    print(f"  {name:9s} t={r['t']:.3f} s2lv={r['s2lv']:.3f} sBCH2={r['sBCH2']:.3f} sBCH4={r['sBCH4']:.3f} s*={r['sstar']:.3f} | "
          f"err s=1 {r['err_s1']:.1f} s* {r['err_sstar']:.1f} s2lv {r['err_s2lv']:.1f} mHa | ov HF {r['ov_hf']:.3f} s=1 {r['ov_s1']:.3f} s* {r['ov_sstar']:.3f}",flush=True)
print("(2) M separated H2 (R=1.5 A, 30 A apart)")
for M in (1,2,3):
    atom="; ".join(f"H 0 0 {30*k}; H 0 0 {30*k+1.5}" for k in range(M)); r=analyse(*setup(atom)); out[f"H2x{M}"]=r
    print(f"  M={M} t={r['t']:.3f} s2lv={r['s2lv']:.3f} sBCH4={r['sBCH4']:.3f} s*={r['sstar']:.3f} | ov HF {r['ov_hf']:.4f} s* {r['ov_sstar']:.4f} | err s* {r['err_sstar']:.3f} s2lv {r['err_s2lv']:.2f}",flush=True)
print("(3) heterogeneous: H2(0.74) + H2(2.0), 30 A apart")
P,hf,A,T=setup("H 0 0 0; H 0 0 0.74; H 0 0 30; H 0 0 32.0"); r=analyse(P,hf,A,T); out["het"]=r
ra=analyse(*setup("H 0 0 0; H 0 0 0.74")); rb=analyse(*setup("H 0 0 0; H 0 0 2.0"))
print(f"  fragment s*: {ra['sstar']:.3f} , {rb['sstar']:.3f} ; global s*={r['sstar']:.3f} err {r['err_sstar']:.2f} mHa ov {r['ov_sstar']:.4f} (per-fragment s would be exact)")
out["het_frag"]=dict(a=ra,b=rb)
json.dump(out,open("results_exp33_theory.json","w"),indent=1,default=float)
