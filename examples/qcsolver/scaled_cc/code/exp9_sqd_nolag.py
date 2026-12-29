"""FB-SQD with the no-lag trajectories, equal-|D| comparison (same sampling grid as exp4)."""
import numpy as np, json
from fbqk import *
systems = {
 "H4_1.5":  ("H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5", {}),
 "LiH_1.6": ("Li 0 0 0; H 0 0 1.6", {}),
 "BeH2_1.33": ("Be 0 0 0; H 0 0 1.33; H 0 0 -1.33", dict(ncore=1)),
 "H2O_eq":  ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", dict(ncore=1)),
 "H6_1.5":  ("; ".join(f"H 0 0 {1.5*i}" for i in range(6)), {}),
}
idx=list(range(0,41,4)); out={}
for name,(atom,kw) in systems.items():
    P=Problem(molecule(atom,**kw)); e0=P.e0
    T={"zero":P.trajectory(K=40,dt=0.5,mode="zero"),
       "lyapunov":P.trajectory(K=40,dt=0.5,w=1.0,mode="lyapunov",lag=False),
       "ite":P.trajectory(K=40,dt=0.5,w=0.5,mode="ite",lag=False)}
    srcs={m:(t["states"],idx) for m,t in T.items()}
    srcs["fci"]=(np.array([P.psi0.astype(complex)]*11),range(11))
    R={}
    for m,(S_,ii) in srcs.items():
        pts=[]
        for shots in (1,2,3,5,8,12,20):
            for s in range(4):
                e,d,w=sqd(P,*sample_dets(P,S_,ii,shots,np.random.default_rng(1000*s+shots)))
                pts.append((d,1e3*(e-e0),w))
        R[m]=pts
    out[name]=R; dim=P.sp.dim
    line=f"{name:10s} dim {dim:4d} |"
    for frac in (0.08,0.15,0.3,0.5):
        tgt=frac*dim; line+=f" |D|={tgt:4.0f}:"
        for m,pts in R.items():
            p=np.array(pts); d,e=p[:,0],np.maximum(p[:,1],1e-6)
            ud=np.unique(d); le=np.array([np.mean(np.log(e[d==u])) for u in ud])
            val=np.exp(np.interp(tgt,ud,le)) if ud.min()<=tgt<=ud.max() else np.nan
            line+=f" {m[:4]}={val:6.2f}"
        line+=" |"
    print(line,flush=True)
json.dump(out,open("results_exp9.json","w"),indent=1,default=float)
