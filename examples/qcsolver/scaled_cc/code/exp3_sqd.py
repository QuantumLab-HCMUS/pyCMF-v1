"""FB-SQD vs SKQD-like sampling, compared at equal subspace size |D|."""
import numpy as np, json, sys
from fbqk import *
systems = {
 "N2_1.1": ("N 0 0 0; N 0 0 1.10", dict(ncore=2)),
 "N2_2.0": ("N 0 0 0; N 0 0 2.00", dict(ncore=2)),
 "H8_1.5": ("; ".join(f"H 0 0 {1.5*i}" for i in range(8)), {}),
}
sel=sys.argv[1:] or list(systems); out={}
for name in sel:
    atom,kw=systems[name]; P=Problem(molecule(atom,**kw)); e0=P.e0
    print(f"== {name} dim {P.sp.dim}",flush=True)
    T={m:P.trajectory(K=40,dt=0.5,w=w,mode=m,**x) for m,w,x in
       [("lyapunov",1.0,{}),("ite",0.5,{}),("zero",0,{})]}
    T["ifalqon"]=P.trajectory(K=40,dt=0.5,w=1.0,mode="lyapunov",ite_every=5,tau=0.2)
    idx=list(range(0,41,4))
    # hybrid: real-time Krylov (Delta=2.0) started from the ITE-feedback final state
    st=[T["ite"]["states"][-1]]
    for _ in range(10): st.append(P.U_H(st[-1],2.0))
    T["ite->krylov"]=dict(states=np.array(st)); hyb_idx=list(range(11))
    T["fci"]=dict(states=np.array([P.psi0.astype(complex)]*11))
    R={}
    for m,tr in T.items():
        ii = idx if m in ("lyapunov","ite","zero","ifalqon") else hyb_idx
        pts=[]
        for shots in (2,5,10,20,50,100,200):
            for s in range(3):
                e,d,w=sqd(P,*sample_dets(P,tr["states"],ii,shots,np.random.default_rng(100*s+shots)))
                pts.append((shots,d,1e3*(e-e0),w))
        R[m]=pts
        agg={}
        for sh,d,e,w in pts: agg.setdefault(sh,[]).append((d,e,w))
        print(f" {m:12s}"+"  ".join(f"[{np.mean([a[0] for a in v]):5.0f} {np.mean([a[1] for a in v]):7.2f} {np.mean([a[2] for a in v]):.3f}]" for v in agg.values()),flush=True)
    out[name]=R
    json.dump(out,open(f"results_exp3_{'_'.join(sel)}.json","w"),indent=1,default=float)
