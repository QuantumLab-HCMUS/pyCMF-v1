"""Multi-reference CC-dressed non-orthogonal subspace (MR-UCC-NOCI), optimizer-free.
States psi_k = exp(T_k - T_k^dag)|Phi_k>, T_k = RCCSD amplitudes on closed-shell reference Phi_k
(classical). Quantum: <psi_k|H|psi_l>, <psi_k|psi_l> (Hadamard tests). Classical: GEVP.
References: HF + paired doubles (ii->aa) ranked by |t2_HF[i,i,a,a]|."""
import numpy as np, json, sys, time
from scipy.sparse.linalg import expm_multiply
from pyscf import gto, scf, cc, ao2mo
from fbqk import *
from costs import driver_cnots
TGT=1.6; SEEDS=100
def ccsd_active(h1,eri,ecore,no,perm):
    n=h1.shape[0]; h=h1[np.ix_(perm,perm)]; g=eri[np.ix_(perm,perm,perm,perm)]
    mol=gto.M(verbose=0); mol.nelectron=2*no; mol.incore_anyway=True
    mf=scf.RHF(mol); mf.get_hcore=lambda *a: h; mf.get_ovlp=lambda *a: np.eye(n)
    mf._eri=ao2mo.restore(8,g,n); mf.energy_nuc=lambda *a: ecore
    occ=np.zeros(n); occ[:no]=2; mf.mo_coeff=np.eye(n); mf.mo_occ=occ
    dm=np.diag(occ); f=h+mf.get_veff(mol,dm); mf.mo_energy=np.diag(f).copy()
    mf.e_tot=mf.energy_tot(dm); mf.converged=True
    for diis in (True,False):
        c=cc.RCCSD(mf); c.max_cycle=300; c.verbose=0
        if not diis: c.diis=False; c.iterative_damping=0.5
        try:
            c.kernel()
            if c.converged: break
        except np.linalg.LinAlgError: pass
    return c.t1,c.t2,c.e_tot,c.converged
def T_op(P,t1,t2,perm):
    E=P.sp._E; no=P.sp.na; n=P.sp.n; T=0*E[0][0]
    for i in range(no):
        for a in range(no,n):
            if abs(t1[i,a-no])>1e-12: T=T+t1[i,a-no]*E[perm[a]][perm[i]]
            for j in range(no):
                for b in range(no,n):
                    c=t2[i,j,a-no,b-no]
                    if abs(c)>1e-12: T=T+0.5*c*(E[perm[a]][perm[i]]@E[perm[b]][perm[j]])
    return T.tocsr()
def det_vec(P,occ):
    n=P.sp.n; d=sum(1<<p for p in occ)|(sum(1<<p for p in occ)<<n)
    v=np.zeros(P.sp.dim); v[P.sp.index(np.array([d]))[0]]=1; return v
def prep_cnot(P,t1,t2,perm):
    no=P.sp.na; c=0; inv=np.argsort(perm)
    for lab in P.labels:   # singlet pool labels in original orbital indices; map through perm
        if lab[0]=="S": a,i=inv[lab[1]],inv[lab[2]]; ok=i<no<=a and abs(t1[i,a-no])>1e-6
        else:
            a,i,b,j=(inv[x] for x in lab[1:]); ok=i<no<=a and j<no<=b and abs(t2[i,j,a-no,b-no])>1e-6
        if ok: c+=driver_cnots(lab,n=P.sp.n)
    return c
def build_states(P,m,K):
    no=P.sp.na; n=P.sp.n; hf=list(range(n))
    t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],no,hf)
    pairs=sorted(((abs(t2[i,i,a,a]),i,a+no) for i in range(no) for a in range(n-no)),reverse=True)
    refs=[hf]
    for _,i,a in pairs[:K-1]:
        p=hf.copy(); p[i],p[a]=p[a],p[i]; refs.append(p)
    out=[]
    for perm in refs:
        t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],no,perm)
        T=T_op(P,t1,t2,perm); phi=det_vec(P,perm[:no])
        ep=phi@(P.H@expm_multiply(T,phi))
        out.append(dict(perm=perm,e_cc=e,conv=bool(cv),check=abs(ep-e),
                        psi=expm_multiply((T-T.T).tocsr(),phi),prep=prep_cnot(P,t1,t2,perm)))
    return out
def gevp_err(Hm,Sm,eref,e0,sig,hn,rng=None):
    Hs=Hm-eref*Sm
    if rng is not None:
        M=len(Hm); a=rng.standard_normal((4,M,M))
        dH=(a[0]+1j*a[1]); dH=np.triu(dH,1); dH=dH+dH.conj().T+np.diag(a[0].diagonal())
        dS=(a[2]+1j*a[3]); dS=np.triu(dS,1); dS=dS+dS.conj().T
        Hs=Hs+sig*hn*dH; Sm=Sm+sig*dS
    return 1e3*(gevp(Hs,Sm,10*sig if sig>0 else 1e-10,1)[0][0]+eref-e0)
def sigstar(Hm,Sm,eref,e0,hn,q=0.10):
    def fr(ls):
        rng=np.random.default_rng(1); s=10**ls
        return np.mean([abs(gevp_err(Hm,Sm,eref,e0,s,hn,rng))>TGT for _ in range(SEEDS)])
    lo,hi=-7.0,-2.0
    if fr(lo)>q: return None
    for _ in range(8):
        mid=(lo+hi)/2
        if fr(mid)<=q: lo=mid
        else: hi=mid
    return 10**lo
systems={
 "H4sq_1.5":("H 0 0 0; H 1.5 0 0; H 1.5 1.5 0; H 0.02 1.5 0",{}),
 "H6_1.5":("; ".join(f"H 0 0 {1.5*i}" for i in range(6)),{}),
 "H6_2.0":("; ".join(f"H 0 0 {2.0*i}" for i in range(6)),{}),
 "H4_2.0":("H 0 0 0; H 0 0 2.0; H 0 0 4.0; H 0 0 6.0",{}),
 "H2O_2x":("O 0 0 0.2346; H 0 1.5144 -0.9384; H 0 -1.5144 -0.9384",dict(ncore=1)),
 "N2_2.0":("N 0 0 0; N 0 0 2.0",dict(ncore=4,nact=6)),
 "N2_1.1":("N 0 0 0; N 0 0 1.1",dict(ncore=4,nact=6)),
 "H4_1.5":("H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5",{}),
 "LiH_1.6":("Li 0 0 0; H 0 0 1.6",{}),
}
if __name__=="__main__":
    names=sys.argv[1:] or list(systems); allres={}
    for name in names:
        t0=time.time(); atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); e0=P.e0
        eref=P.energy(P.phi0); hn=max(abs(P.evals[0]-eref),abs(P.evals[-1]-eref))
        st=build_states(P,m,4); res=dict(dim=P.sp.dim,ehf=eref-e0,refs=[])
        print(f"== {name} dim {P.sp.dim}  E_HF-E0 {1e3*(eref-e0):.1f} mHa  |<psi0|HF>|^2 {abs(P.psi0@np.real(P.phi0))**2:.3f}")
        for k,s in enumerate(st):
            print(f"  ref{k} occ {s['perm'][:P.sp.na]} CCSD conv {s['conv']} check {s['check']:.1e}  E_CC-E0 {1e3*(s['e_cc']-e0):8.2f}  E(psi)-E0 {1e3*(P.energy(s['psi'])-e0):8.2f}  |<psi0|psi>|^2 {abs(P.psi0@s['psi'])**2:.3f}  prep {s['prep']}")
            res["refs"].append(dict(conv=s["conv"],check=s["check"],e_cc=s["e_cc"]-e0,e_psi=P.energy(s["psi"])-e0,ov=abs(P.psi0@s["psi"])**2,prep=s["prep"]))
        res["noci"]=[]
        for K in (1,2,3,4):
            V=np.array([s["psi"] for s in st[:K]]).T.astype(complex); Hm=V.conj().T@P.H@V; Sm=V.conj().T@V
            ex=gevp_err(Hm,Sm,eref,e0,0,hn); sg=sigstar(Hm,Sm,eref,e0,hn); nel=K+2*K*(K-1)
            preps=[s["prep"] for s in st[:K]]; cn=max(preps) if K==1 else 3*max(a+b for a in preps for b in preps)
            shots=None if sg is None else nel/sg**2
            print(f"  NOCI K={K}: exact err {ex:7.2f} mHa  sigma* {sg if sg is None else f'{sg:.1e}'}  shots {shots if shots is None else f'{shots:.1e}'}  CNOT {cn}",flush=True)
            res["noci"].append(dict(K=K,err=ex,sig=sg,shots=shots,cnot=cn))
        allres[name]=res
        json.dump(allres,open(f"results_exp22_{'_'.join(names)}.json","w"),indent=1,default=float)
