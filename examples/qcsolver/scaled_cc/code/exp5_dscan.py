"""Fair baselines: (i) real-time Krylov from HF with the best Delta (scanned) at n=11, 21;
(ii) FB-QKD with the same 11-state budget; (iii) equal-|D| SQD by interpolation (from exp4)."""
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
if __name__!="__main__": raise SystemExit
for name,(atom,kw) in systems.items():
    P=Problem(molecule(atom,**kw)); e0=P.e0
    spread=P.evals[-1]-P.evals[0]
    def kry(phi,n,D):
        c=P.evecs.T@phi; st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(n)])
        return 1e3*(gevp(st.conj()@P.H@st.T, st.conj()@st.T,1e-10)[0][0]-e0)
    Ds=[0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0]
    r={"spread":spread}
    for n in (11,21):
        errs=[kry(P.phi0,n,D) for D in Ds]; b=int(np.argmin(errs))
        r[f"HF_best_n{n}"]=(errs[b],Ds[b]); r[f"HF_D2_n{n}"]=errs[Ds.index(2.0)]
    # FB-QKD: best over (dt, stride) with 11 states, ITE and Lyapunov
    best={}
    for m,w in [("lyapunov",1.0),("ite",0.5)]:
        res=[]
        for dt in (0.2,0.5,1.0):
            tr=P.trajectory(K=40,dt=dt,w=w,mode=m)
            for s in (1,2,4):
                res.append((1e3*(qkd(P,tr["states"],list(range(0,10*s+1,s)))[0][0]-e0),dt,s))
        best[m]=min(res)
    r["FB"]=best
    out[name]=r
    print(f"{name:10s} spread {spread:6.2f} Ha | HF Krylov n=11 best {r['HF_best_n11'][0]:8.4f} (D={r['HF_best_n11'][1]}), D=2: {r['HF_D2_n11']:8.4f} | n=21 best {r['HF_best_n21'][0]:8.4f} (D={r['HF_best_n21'][1]}) | FB-QKD n=11 best: Lyap {best['lyapunov'][0]:8.4f} (dt={best['lyapunov'][1]},s={best['lyapunov'][2]})  ITE {best['ite'][0]:8.4f} (dt={best['ite'][1]},s={best['ite'][2]})",flush=True)
json.dump(out,open("results_exp5.json","w"),indent=1,default=float)

# equal-|D| SQD from exp4
r4=json.load(open("results_exp4.json"))
print("\nSQD error [mHa] interpolated at equal |D| (fraction of dim):")
for name,R in r4.items():
    dim=R["dim"]; line=f"{name:10s} dim {dim:4d} |"
    for frac in (0.15,0.3,0.5):
        tgt=frac*dim; line+=f" |D|={tgt:5.0f}:"
        for m,pts in R["sqd"].items():
            p=np.array(pts); d,e=p[:,0],np.maximum(p[:,1],1e-6)
            # bin by unique |D|, interpolate log(err) vs |D|
            ud=np.unique(d); le=np.array([np.mean(np.log(e[d==u])) for u in ud])
            val=np.exp(np.interp(tgt,ud,le)) if ud.min()<=tgt<=ud.max() else np.nan
            line+=f" {m[:5]}={val:6.2f}"
        line+=" |"
    print(line)
