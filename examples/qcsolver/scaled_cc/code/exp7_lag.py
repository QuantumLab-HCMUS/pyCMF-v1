"""Effect of the one-step lag in discrete FALQON: A(phi_k) vs A(exp(-iH dt) phi_k)."""
import numpy as np, json
from fbqk import *
systems = {
 "H4_1.5":  ("H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5", {}),
 "LiH_1.6": ("Li 0 0 0; H 0 0 1.6", {}),
 "BeH2_1.33": ("Be 0 0 0; H 0 0 1.33; H 0 0 -1.33", dict(ncore=1)),
 "H2O_eq":  ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", dict(ncore=1)),
 "H6_1.5":  ("; ".join(f"H 0 0 {1.5*i}" for i in range(6)), {}),
}
out={}
print("E(phi_K)-E_FCI [mHa], K=40   (lag = original FALQON scheme; nolag = A measured after exp(-iH dt))")
for name,(atom,kw) in systems.items():
    P=Problem(molecule(atom,**kw)); e0=P.e0; r={}
    for m,w in [("lyapunov",1.0),("ite",0.5)]:
        for dt in (0.2,0.5,1.0):
            for lag in (True,False):
                T=P.trajectory(K=40,dt=dt,w=w,mode=m,lag=lag)
                r[f"{m}_dt{dt}_{'lag' if lag else 'nolag'}"]=(1e3*(T["E"][-1]-e0),T["attempts"],1e3*(T["E"]-e0))
    out[name]={k:dict(err=v[0],attempts=v[1],E=v[2].tolist()) for k,v in r.items()}
    print(f"{name:10s} "+"  ".join(f"{m}/dt{dt}: {r[f'{m}_dt{dt}_lag'][0]:7.2f}->{r[f'{m}_dt{dt}_nolag'][0]:7.3f}" for m in ("lyapunov","ite") for dt in (0.2,0.5,1.0)),flush=True)
json.dump(out,open("results_exp7.json","w"),indent=1,default=float)
