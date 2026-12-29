"""Best state-preparation search: FB variants vs ADAPT (BFGS) vs greedy ADAPT at equal CNOT
budget of the preparation circuit, then best-Delta real-time Krylov (exact matrices).
Cost conventions: see costs.py.  H-steps (exp(-iH dt)) are reported separately, not in CNOTs."""
import numpy as np, json, sys, time
from fbqk import *
from costs import driver_cnots
systems = {
 "H4_1.5":  ("H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5", {}),
 "LiH_1.6": ("Li 0 0 0; H 0 0 1.6", {}),
 "H6_1.5":  ("; ".join(f"H 0 0 {1.5*i}" for i in range(6)), {}),
 "BeH2_1.33": ("Be 0 0 0; H 0 0 1.33; H 0 0 -1.33", dict(ncore=1)),
 "H2O_eq":  ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", dict(ncore=1)),
 "H4sq_1.5": ("H 0 0 0; H 1.5 0 0; H 1.5 1.5 0; H 0.02 1.5 0", {}),   # D4h broken by 0.02 A
}
Ds=[0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0]
BUDGETS=[50,100,200,400,800,1600,3200,6400]

def krylov(P,phi,n):
    c=P.evecs.T@phi; best=np.inf
    for D in Ds:
        st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(n)])
        best=min(best,gevp(st.conj()@P.H@st.T, st.conj()@st.T,1e-10)[0][0])
    return 1e3*(best-P.e0)

def fb_points(P,T,cost,M,ite):
    """cumulative (cnot, eee, hsteps, E, state) per layer; merges consecutive identical single ops."""
    pts=[(0,0,0,P.energy(P.phi0),P.phi0)]; cn=eee=hs=0; prev=None
    for k,b in enumerate(T["beta"]):
        nz=tuple(np.nonzero(b)[0])
        hs+= 1 if T["htime"]>0 else 0
        if not (T["htime"]==0 and len(nz)==1 and nz==prev):
            cn+=int(cost[list(nz)].sum())
        prev=nz
        eee+=2*M+T["att_layer"][k]+(M*(M+1)//2 if ite else 0)
        pts.append((cn,eee,hs,T["E"][k+1],T["states"][k+1]))
    return pts

if __name__ == "__main__":
    out={}
    for name in (sys.argv[1:] or list(systems)):
        atom,kw=systems[name]; t0=time.time()
        P=Problem(molecule(atom,**kw)); e0=P.e0; n=P.sp.n; M=len(P.pool)
        cost=np.array([driver_cnots(l,n) for l in P.labels])
        C={}
        h=P.adapt_vqe(L=40); pts=[(0,0,0,P.energy(P.phi0),P.phi0)]; eee=0
        for x in h:
            L=x["L"]; eee+=2*M+x["nfev_step"]*(1+2*L)
            pts.append((int(cost[x["ops"]].sum()),eee,0,x["E"],x["state"]))
        C["ADAPT-BFGS"]=pts
        out.setdefault(name,{})["adapt_ops"]=[P.labels[o] for o in h[-1]["ops"]]
        out[name]["adapt_E"]=[x["E"] for x in h]
        g=P.adapt_greedy(L=80); pts=[(0,0,0,P.energy(P.phi0),P.phi0)]; cn=eee=0; prev=None
        for x in g:
            if x["op"]!=prev: cn+=int(cost[x["op"]])
            prev=x["op"]; eee+=2*M+5
            pts.append((cn,eee,0,x["E"],x["state"]))
        C["ADAPT-greedy"]=pts
        runs={"FB-ITE-all+H":dict(K=40,dt=0.5,w=0.5,mode="ite",lag=False),
              "FB-ITE-all":dict(K=40,dt=0.5,w=0.5,mode="ite",lag=False,hstep=False),
              "FB-Lyap-top1":dict(K=120,dt=0.5,w=1.0,mode="lyapunov",lag=False,hstep=False,topk=1,theta_max=1.0),
              "FB-Lyap-top1+H":dict(K=120,dt=0.5,w=1.0,mode="lyapunov",lag=False,topk=1,theta_max=1.0),
              "FB-Lyap-top3":dict(K=80,dt=0.5,w=1.0,mode="lyapunov",lag=False,hstep=False,topk=3,theta_max=1.0)}
        mono={}
        for lab,kw_ in runs.items():
            T=P.trajectory(**kw_); C[lab]=fb_points(P,T,cost,M,kw_["mode"]=="ite")
            mono[lab]=bool(np.all(np.diff(T["E"])<=1e-10))
        print(f"== {name} dim {P.sp.dim} M {M} |<Psi0|HF>|^2 {abs(P.psi0[P.sp.hf])**2:.3f}  ({time.time()-t0:.0f}s)  monotonic: {mono}",flush=True)
        print(f"   ADAPT-BFGS E err by L: "+" ".join(f"{1e3*(e-e0):.3g}" for e in out[name]["adapt_E"][:12]),flush=True)
        res={}
        print(f"   {'method':15s} | per CNOT budget: E_err[mHa] / Krylov n=3 err [mHa] / EEE / Hsteps")
        for lab,pts in C.items():
            row=[]
            for B in BUDGETS:
                ok=[p for p in pts if p[0]<=B]; p=ok[-1]
                row.append(dict(B=B,cn=p[0],eee=p[1],hs=p[2],E=1e3*(p[3]-e0),kry3=krylov(P,p[4],3),
                                ovl=float(abs(np.vdot(P.psi0,p[4]))**2)))
            res[lab]=row
            print(f"   {lab:15s} |"+" ".join(f"{r['E']:7.2f}/{r['kry3']:6.3f}/{r['eee']:.0e}/{r['hs']}" for r in row),flush=True)
        out[name]["res"]=res; out[name]["mono"]=mono
        json.dump(out,open(f"results_exp10_{name}.json","w"),indent=1,default=lambda o: o.tolist() if hasattr(o,"tolist") else str(o))
