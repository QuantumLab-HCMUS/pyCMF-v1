"""Final small-system study (dim <= 400): trajectories, FB-QKD (exact/noisy),
reference-state Krylov with depth matching, MP2 natural orbitals, SQD at equal |D|."""
import numpy as np, json, sys
from pyscf import mp
from fbqk import *
systems = {
 "H4_1.5":  ("H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5", {}),
 "LiH_1.6": ("Li 0 0 0; H 0 0 1.6", {}),
 "BeH2_1.33": ("Be 0 0 0; H 0 0 1.33; H 0 0 -1.33", dict(ncore=1)),
 "H2O_eq":  ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", dict(ncore=1)),
 "H6_1.5":  ("; ".join(f"H 0 0 {1.5*i}" for i in range(6)), {}),
}
K, DT, DELTA = 40, 0.5, 2.0
sel = sys.argv[1:] or list(systems); out = {}

def krylov_err(P, phi, n):
    st=[phi]
    for _ in range(n-1): st.append(P.U_H(st[-1],DELTA))
    st=np.array(st); return 1e3*(gevp(st.conj()@P.H@st.T, st.conj()@st.T, 1e-10)[0][0]-P.e0)

def mp2_no(atom, kw):
    m = molecule(atom, **kw); mf = m["mf"]
    pt = mp.MP2(mf).run(verbose=0); dm = pt.make_rdm1()
    occ, U = np.linalg.eigh(dm); U = U[:, ::-1]; occ = occ[::-1]
    return molecule(atom, mo=mf.mo_coeff @ U, **kw)

for name in sel:
    atom, kw = systems[name]; P = Problem(molecule(atom, **kw)); e0 = P.e0; R = {}
    R["dim"]=P.sp.dim; R["pool"]=len(P.pool); R["ecorr"]=1e3*(P.energy(P.phi0)-e0)
    R["ovl_hf"]=float(abs(P.psi0[P.sp.hf])**2)
    print(f"== {name} dim {P.sp.dim} pool {len(P.pool)} Ecorr {R['ecorr']:.1f} mHa |<Psi0|HF>|^2 {R['ovl_hf']:.3f}", flush=True)
    T = {m: P.trajectory(K=K, dt=DT, w=w, mode=m) for m, w in [("lyapunov",1.0),("ite",0.5),("zero",0)]}
    T["ifalqon"] = P.trajectory(K=K, dt=DT, w=1.0, mode="lyapunov", ite_every=5, tau=0.2)
    idx = list(range(0, K+1, 4))
    R["traj"]={}
    for m, tr in T.items():
        ov = float(abs(np.vdot(P.psi0, tr["states"][-1]))**2)
        ex = 1e3*(qkd(P, tr["states"], idx)[0][0]-e0)
        noisy = {}
        for sig in (1e-4, 1e-3):
            for ef in (1, 10):
                errs=[1e3*(qkd(P,tr["states"],idx,eps=ef*sig,noise=sig,rng=np.random.default_rng(s))[0][0]-e0) for s in range(20)]
                noisy[f"{sig:g}_{ef}"]=(float(np.median(errs)), float(np.mean(np.array(errs)<-1.6)))
        st=tr["states"][idx]; cond=float(np.linalg.cond(st.conj()@st.T))
        R["traj"][m]=dict(EK=1e3*(tr["E"][-1]-e0), ovK=ov, qkd=ex, cond=cond, noisy=noisy,
                          E=(1e3*(tr["E"]-e0)).tolist(), attempts=tr["attempts"])
        print(f"  {m:9s} E_K {R['traj'][m]['EK']:8.3f}  ovl_K {ov:.3f}  FB-QKD(11) exact {ex:8.4f}  cond {cond:.1e}  "+
              " ".join(f"s{k}:{v[0]:.2f}({v[1]:.2f})" for k,v in noisy.items()), flush=True)
    # reference-state Krylov, n = 3,5,7,11  (+ depth-matched HF: n + K*DT/DELTA)
    Pno = Problem(mp2_no(atom, kw)); R["ovl_mp2no"]=float(abs(Pno.psi0[Pno.sp.hf])**2)
    extra = int(round(K*DT/DELTA)); ns=(3,5,7,11); R["kry"]={}
    rows = {"HF": [krylov_err(P,P.phi0,n) for n in ns],
            "HF_depth": [krylov_err(P,P.phi0,n+extra) for n in ns],
            "MP2NO": [krylov_err(Pno,Pno.phi0,n) for n in ns],
            "FB_K": [krylov_err(P,T["lyapunov"]["states"][-1],n) for n in ns],
            "ITE_K": [krylov_err(P,T["ite"]["states"][-1],n) for n in ns],
            "iFALQON_K": [krylov_err(P,T["ifalqon"]["states"][-1],n) for n in ns]}
    R["kry"]=rows
    print(f"  Krylov err n=3,5,7,11 (HF_depth uses n+{extra}); |<Psi0|MP2NO det>|^2 {R['ovl_mp2no']:.3f}")
    for k,v in rows.items(): print(f"   {k:10s}"+" ".join(f"{x:10.4f}" for x in v), flush=True)
    # SQD at equal |D|
    st=[T["ite"]["states"][-1]]
    for _ in range(10): st.append(P.U_H(st[-1],DELTA))
    srcs = {"zero":(T["zero"]["states"],idx), "lyapunov":(T["lyapunov"]["states"],idx),
            "ite":(T["ite"]["states"],idx), "ite->krylov":(np.array(st),range(11)),
            "fci":(np.array([P.psi0.astype(complex)]*11),range(11))}
    R["sqd"]={}
    for m,(S_,ii) in srcs.items():
        pts=[]
        for shots in (1,2,3,5,8,12,20):
            for s in range(4):
                e,d,w=sqd(P,*sample_dets(P,S_,ii,shots,np.random.default_rng(1000*s+shots)))
                pts.append((d,1e3*(e-e0),w))
        R["sqd"][m]=pts
        pts=np.array(pts)
        def at(f):
            tgt=f*P.sp.dim; near=pts[np.argsort(abs(pts[:,0]-tgt))[:4]]
            return np.median(near[:,1]), np.median(near[:,2]), np.median(near[:,0])
        a,b=at(0.25),at(0.5)
        print(f"   SQD {m:11s} |D|~{a[2]:.0f}: err {a[0]:7.2f} W {a[1]:.3f}   |D|~{b[2]:.0f}: err {b[0]:7.2f} W {b[1]:.3f}", flush=True)
    out[name]=R
    json.dump(out, open("results_exp4.json","w"), indent=1, default=float)
