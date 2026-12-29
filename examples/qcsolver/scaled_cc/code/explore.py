import numpy as np, sys
from fbqk import *
systems = {
 "H4": ("H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5", {}),
 "LiH": ("Li 0 0 0; H 0 0 1.6", {}),
 "H6": ("; ".join(f"H 0 0 {1.5*i}" for i in range(6)), {}),
}
for name,(atom,kw) in systems.items():
    P=Problem(molecule(atom,**kw)); e0=P.e0
    print(f"== {name} dim {P.sp.dim} pool {len(P.pool)}  Ehf-Efci={1e3*(P.energy(P.phi0)-e0):.2f} mHa")
    for dt in [0.2,0.5,1.0]:
      for mode,w in [("lyapunov",1.0),("lyapunov",5.0),("ite",0.5),("zero",0),("random",1.0)]:
        T=P.trajectory(K=40,dt=dt,w=w,mode=mode)
        E=T["E"]; idx=list(range(0,41,2))
        q=[1e3*(qkd(P,T["states"],idx[:n])[0][0]-e0) for n in (3,6,11,21)]
        print(f" dt={dt} {mode:8s} w={w:<4} E_K err {1e3*(E[-1]-e0):8.3f} mHa | QKD(3,6,11,21 st) err",
              " ".join(f"{x:9.4f}" for x in q))
