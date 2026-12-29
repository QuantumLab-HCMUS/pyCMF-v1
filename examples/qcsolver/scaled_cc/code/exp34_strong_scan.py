"""Dissociation scans (dim<=400): how sCC-ref degrades with strong correlation. Overlap of HF, s=1, s*, s_BCH4."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, json, math
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import minimize_scalar
from fbqk import *
from exp22_mrcc import ccsd_active, T_op
out={}
def run(lab,atom,kw={}):
    m=molecule(atom,**kw); P=Problem(m); n=P.sp.n; idp=list(range(n)); hf=np.real(P.phi0)
    t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],P.sp.na,idp); T=T_op(P,t1,t2,idp); A=(T-T.T).tocsr()
    Ad=A.toarray(); X=P.H.toarray() if hasattr(P.H,"toarray") else P.H.copy(); mk=[]
    for k in range(5): mk.append(hf@X@hf); X=X@Ad-Ad@X
    E=lambda s:P.energy(expm_multiply(s*A,hf)); g0=P.evecs[:,0]; ov=lambda s:abs(g0@expm_multiply(s*A,hf))**2
    ss=minimize_scalar(E,bounds=(0,1.5),method="bounded").x
    s4=minimize_scalar(lambda s:sum(mk[k]*s**k/math.factorial(k) for k in range(5)),bounds=(0,1.5),method="bounded").x
    w=np.sort(np.abs(g0)**2)[::-1]
    r=dict(conv=bool(cv),ccsd=1e3*(e-P.e0),s4=s4,ss=ss,ov_hf=ov(0),ov_s1=ov(1),ov_s4=ov(s4),ov_ss=ov(ss),
           top1=w[0],ndet90=int(np.searchsorted(np.cumsum(w),0.9)+1),gap=1e3*(P.evals[1]-P.evals[0]))
    out[lab]=r
    print(f"{lab:12s} CCSDconv={r['conv']!s:5s} CCSDerr {r['ccsd']:8.1f} | s4 {s4:.3f} s* {ss:.3f} | ov HF {r['ov_hf']:.3f} s=1 {r['ov_s1']:.3f} sBCH4 {r['ov_s4']:.3f} s* {r['ov_ss']:.3f} | maxw {w[0]:.3f} ndet90 {r['ndet90']}",flush=True)
for R in (1.0,1.5,2.0,2.5,3.0):
    run(f"H6 {R}","; ".join(f"H 0 0 {R*i}" for i in range(6)))
for R in (1.1,1.6,2.0,2.5,3.0):
    run(f"N2 {R}",f"N 0 0 0; N 0 0 {R}",dict(ncore=4,nact=6))
json.dump(out,open("results_exp34_strong_scan.json","w"),indent=1,default=float)
