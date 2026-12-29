"""(a) noise robustness of the GEVP, (b) prepare-then-Krylov hybrid, overlaps."""
import numpy as np, time, json, sys
from fbqk import *
systems = {
 "LiH_1.6": ("Li 0 0 0; H 0 0 1.6", {}),
 "H6_1.5":  ("; ".join(f"H 0 0 {1.5*i}" for i in range(6)), {}),
 "N2_1.1":  ("N 0 0 0; N 0 0 1.10", dict(ncore=2)),
 "N2_2.0":  ("N 0 0 0; N 0 0 2.00", dict(ncore=2)),
}
sel = sys.argv[1:] or list(systems)
out = {}
def krylov_states(P, phi, n, Delta):
    st=[phi]
    for _ in range(n-1): st.append(P.U_H(st[-1],Delta))
    return np.array(st)
for name in sel:
    atom,kw = systems[name]
    P=Problem(molecule(atom,**kw)); e0=P.e0; R={}
    print(f"== {name} dim {P.sp.dim}",flush=True)
    runs={m:P.trajectory(K=40,dt=0.5,w=w,mode=m,**x) for m,w,x in
          [("lyapunov",1.0,{}),("ite",0.5,{}),("zero",0,{})]}
    runs["ifalqon"]=P.trajectory(K=40,dt=0.5,w=1.0,mode="lyapunov",ite_every=5,tau=0.2)
    idx=list(range(0,41,4))
    # overlaps
    for m,T in runs.items():
        ov=np.abs(T["states"]@P.psi0)**2
        R.setdefault("overlap",{})[m]=ov[idx].tolist()
        print(f" overlap {m:9s}", " ".join(f"{x:.3f}" for x in ov[idx]))
    # (a) noise robustness
    print(" (a) noise: median err [mHa] (frac below E0-1.6mHa), cond(S) exact")
    for dtz in (1.0,2.0):
        runs[f"zero_dt{dtz}"]=P.trajectory(K=40,dt=dtz,mode="zero")
    for m in ("lyapunov","ite","zero","zero_dt1.0","zero_dt2.0"):
        st=runs[m]["states"][idx]; S=st.conj()@st.T
        line=f"  {m:9s} cond(S)={np.linalg.cond(S):.1e} |"
        R.setdefault("noise",{})[m]={}
        for sig in (1e-4,1e-3,1e-2):
            errs0=None
            for epsf in (1,10,100):
                errs=np.array([1e3*(qkd(P,runs[m]["states"],idx,eps=epsf*sig,noise=sig,rng=np.random.default_rng(s))[0][0]-e0) for s in range(30)])
                R["noise"][m][f"{sig}_{epsf}"]=errs.tolist()
                line+=f" s{sig:g}/e{epsf}: {np.median(errs):7.2f}({np.mean(errs<-1.6):.2f})"
        line+=f" | exact {1e3*(qkd(P,runs[m]['states'],idx)[0][0]-e0):.3f}"
        print(line,flush=True)
    # (b) hybrid: prepare with feedback, then real-time Krylov (Delta = 4 dt = 2.0, 11 states)
    print(" (b) Krylov error [mHa] vs #states n=3,5,7,11 (exact, eps=1e-10)")
    for lab,phis in [("HF",[P.phi0]),("FB_K",[runs["lyapunov"]["states"][-1]]),
                     ("ITE_K",[runs["ite"]["states"][-1]]),("iFALQON_K",[runs["ifalqon"]["states"][-1]]),
                     ("HF+ITE_K",[P.phi0,runs["ite"]["states"][-1]])]:
        row=[]
        for n in (3,5,7,11):
            per=[n//len(phis)+(1 if i < n%len(phis) else 0) for i in range(len(phis))]
            st=np.concatenate([krylov_states(P,ph,c,2.0) for ph,c in zip(phis,per)])
            Hs=st.conj()@P.H@st.T; Ss=st.conj()@st.T
            row.append(1e3*(gevp(Hs,Ss,1e-10)[0][0]-e0))
        R.setdefault("hybrid",{})[lab]=row
        print(f"  {lab:10s}"+" ".join(f"{x:9.4f}" for x in row),flush=True)
    out[name]=R
    json.dump(out,open(f"results_exp2_{'_'.join(sel)}.json","w"),indent=1,default=float)
