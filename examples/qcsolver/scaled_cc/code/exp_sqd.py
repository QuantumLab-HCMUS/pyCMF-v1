import numpy as np, time, json
from fbqk import *
systems = {
 "LiH_1.6": ("Li 0 0 0; H 0 0 1.6", dict(ncore=0)),
 "H6_1.5":  ("; ".join(f"H 0 0 {1.5*i}" for i in range(6)), {}),
 "N2_1.1":  ("N 0 0 0; N 0 0 1.10", dict(ncore=2)),
 "N2_2.0":  ("N 0 0 0; N 0 0 2.00", dict(ncore=2)),
 "H8_1.5":  ("; ".join(f"H 0 0 {1.5*i}" for i in range(8)), {}),
}
out={}
for name,(atom,kw) in systems.items():
    t=time.time(); P=Problem(molecule(atom,**kw)); e0=P.e0
    print(f"== {name} dim {P.sp.dim} strings {P.sp.astr.size} pool {len(P.pool)} Ecorr={1e3*(P.energy(P.phi0)-e0):.1f} mHa ({time.time()-t:.0f}s)",flush=True)
    runs={m:P.trajectory(K=40,dt=0.5,w=w,mode=m) for m,w in [("lyapunov",1.0),("ite",0.5),("zero",0),("random",1.0)]}
    idx=list(range(0,41,4))   # 11 stored states
    res={}
    for m,T in runs.items():
        r=dict(E_K=1e3*(T["E"][-1]-e0), qkd=1e3*(qkd(P,T["states"],idx)[0][0]-e0))
        nz=[]
        for noise in (1e-5,1e-3):
            errs=[1e3*(qkd(P,T["states"],idx,eps=max(10*noise,1e-10),noise=noise,rng=np.random.default_rng(s))[0][0]-e0) for s in range(10)]
            nz.append((np.mean(errs),np.min(errs)))
        r["qkd_noise"]=nz
        sq=[]
        for shots in (10,30,100,1000):
            vals=[sqd(P,*sample_dets(P,T["states"],idx,shots,np.random.default_rng(s))) for s in range(5)]
            sq.append((shots,np.mean([1e3*(v[0]-e0) for v in vals]),np.mean([v[1] for v in vals]),np.mean([v[2] for v in vals])))
        r["sqd"]=sq; res[m]=r
        print(f" {m:8s} E_K {r['E_K']:8.2f} | QKD exact {r['qkd']:8.4f}  noisy1e-5 {nz[0][0]:8.3f}  noisy1e-3 {nz[1][0]:8.3f} | SQD(shots/state: err mHa, |D|, W_FCI) "+
              "  ".join(f"{s}:{e:.2f},{d:.0f},{w:.3f}" for s,e,d,w in sq),flush=True)
    # reference: sampling the exact ground state itself, same total shots
    ref=[]
    for shots in (10,30,100,1000):
        st=np.array([P.psi0.astype(complex)]*len(idx))
        vals=[sqd(P,*sample_dets(P,st,range(len(idx)),shots,np.random.default_rng(s))) for s in range(5)]
        ref.append((shots,np.mean([1e3*(v[0]-e0) for v in vals]),np.mean([v[1] for v in vals]),np.mean([v[2] for v in vals])))
    res["fci_sampling"]=dict(sqd=ref)
    print(" FCI-samp "+" "*80+"  ".join(f"{s}:{e:.2f},{d:.0f},{w:.3f}" for s,e,d,w in ref),flush=True)
    out[name]=res
json.dump(out,open("results_sqd.json","w"),indent=1,default=float)
