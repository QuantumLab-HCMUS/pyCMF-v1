"""Hybrid (FB-prepared reference -> real-time Krylov) vs HF Krylov, each at its best Delta."""
import numpy as np, json
from fbqk import *
systems = {
 "H4_1.5":  ("H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5", {}),
 "LiH_1.6": ("Li 0 0 0; H 0 0 1.6", {}),
 "BeH2_1.33": ("Be 0 0 0; H 0 0 1.33; H 0 0 -1.33", dict(ncore=1)),
 "H2O_eq":  ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", dict(ncore=1)),
 "H6_1.5":  ("; ".join(f"H 0 0 {1.5*i}" for i in range(6)), {}),
}

Ds=[0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0]; ns=(2,3,5,7)
out={}
for name,(atom,kw) in systems.items():
    P=Problem(molecule(atom,**kw)); e0=P.e0
    def kry(phi,n,D):
        c=P.evecs.T@phi; st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(n)])
        return 1e3*(gevp(st.conj()@P.H@st.T, st.conj()@st.T,1e-10)[0][0]-e0)
    refs={"HF":P.phi0}
    for K in (10,20,40):
        refs[f"ITE_K{K}"]=P.trajectory(K=K,dt=0.5,w=0.5,mode="ite",lag=False)["states"][-1]
    refs["ITE_K40_lag"]=P.trajectory(K=40,dt=0.5,w=0.5,mode="ite")["states"][-1]
    r={}
    for lab,phi in refs.items():
        r[lab]=[min(kry(phi,n,D) for D in Ds) for n in ns]
    out[name]=r
    print(f"{name:10s} best-Delta Krylov error [mHa] for n={ns}")
    for lab,v in r.items(): print(f"   {lab:8s}"+" ".join(f"{x:10.4f}" for x in v))
json.dump(out,open("results_exp6.json","w"),indent=1,default=float)
