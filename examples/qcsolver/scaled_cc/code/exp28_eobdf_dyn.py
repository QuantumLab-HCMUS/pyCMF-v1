"""Prototype A with eOBDF (ensemble one-body downfolding, pyCMF examples/experimental/eobdf, build_exact drop3).
Ensemble gamma: 'gs' = CASCI ground state; 'sa' = average of CASCI GS and brightest singlet ES (one shot).
Same orbitals everywhere (HF orbitals, active block rotated to the ensemble natural orbitals).
Compare FULL (frozen-core FCI), BARE CASCI, eOBDF-gs, eOBDF-sa: E0, bright excitation energy, quench n_p(t)."""
import sys, warnings, json; warnings.filterwarnings("ignore")
sys.path.insert(0,"/Users/lantran/pyCMF-v1/examples/experimental/eobdf")
import numpy as np
from pyscf import gto, scf, mcscf, ao2mo, fci
from obdf2 import Downfold
from obdf3 import ActiveSpace, build_exact
from fbqk import Space
HA2EV=27.2114
def spec_quench(H,S2,D,Nops,psi0,tgrid):
    w,u=np.linalg.eigh(S2); P=u[:,abs(w)<1e-6]; e,c=np.linalg.eigh(P.T@H@P); V=P@c
    d=np.array([abs(V[:,k]@D@V[:,0])**2 for k in range(len(e))]); k=next(j for j in range(1,len(e)) if d[j]>0.05)
    cc=V.T@psi0; occ=np.array([[np.real(np.vdot(v,N@v)) for N in Nops] for v in (V@(np.exp(-1j*e*t)*cc) for t in tgrid)])
    return e[0],e[k]-e[0],d[k],occ
def run(name,atom,basis,nfz,ncas,nel,tgrid=np.linspace(0,60,121)):
    mol=gto.M(atom=atom,basis=basis,verbose=0); mf=scf.RHF(mol).run(); C=mf.mo_coeff.copy(); nmo=C.shape[1]
    nocc=mol.nelectron//2; na=nel//2; ncore=nocc-na; act=list(range(ncore,ncore+ncas))
    # CASCI on HF orbitals: GS and brightest singlet ES 1-RDMs
    cas=mcscf.CASCI(mf,ncas,nel); cas.fcisolver.nroots=8; cas.fcisolver.spin=0; cas.fix_spin_(ss=0); cas.kernel()
    dz=(C.T@mol.intor("int1e_r")[2]@C)[np.ix_(act,act)]
    dms=[cas.fcisolver.make_rdm1(ci,ncas,nel) for ci in cas.ci]
    tdm=[abs(np.sum(dz*cas.fcisolver.trans_rdm1(cas.ci[0],ci,ncas,nel)))**2 for ci in cas.ci]
    kb=next(j for j in range(1,len(tdm)) if tdm[j]>0.05); res={}
    for ens,g in (("gs",dms[0]),("sa",0.5*(dms[0]+dms[kb]))):
        occ,U=np.linalg.eigh(g); o=np.argsort(-occ); occ,U=occ[o],U[:,o]
        Cr=C.copy(); Cr[:,act]=C[:,act]@U
        df=Downfold(mol,Cr,ncore,ncas,nel); df.frozen=nfz
        c,h,v,_=build_exact(df,occ,s=0.5,keep3=False)
        res[ens]=(Cr,c,h,v)
    out={}
    for lab in ("full","bare","gs","sa"):
        Cr=res["sa" if lab in ("full","bare","sa") else "gs"][0]   # orbitals of the comparison
        dzo=Cr.T@mol.intor("int1e_r")[2]@Cr
        if lab=="full":
            mc=mcscf.CASCI(mf,nmo-nfz,mol.nelectron-2*nfz); mc.mo_coeff=Cr; h1,ec=mc.get_h1eff(); eri=ao2mo.restore(1,mc.get_h2eff(),nmo-nfz)
            Sp=Space(nmo-nfz,nocc-nfz,nocc-nfz); H=Sp.hamiltonian(h1,eri,ec); idx=list(range(nfz,nmo))
            D=sum(dzo[p,q]*Sp._E[a][b] for a,p in enumerate(idx) for b,q in enumerate(idx)).toarray()
            Nops=[Sp._E[idx.index(p)][idx.index(p)].toarray() for p in act]
            hf=np.zeros(Sp.dim); hf[Sp.hf]=1; L,Hh=idx.index(act[na]),idx.index(act[na-1])
            psi=Sp._E[L][Hh]@hf; S2=Sp.s2().toarray()
        else:
            asp=ActiveSpace(ncas,(na,na)); n2=2*ncas
            if lab=="bare":
                mc=mcscf.CASCI(mf,ncas,nel); mc.mo_coeff=Cr; h1,ec=mc.get_h1eff(); eri=ao2mo.restore(1,mc.get_h2eff(),ncas)
                Sp=Space(ncas,na,na); H=Sp.hamiltonian(h1,eri,ec)
                D=sum(dzo[act[a],act[b]]*Sp._E[a][b] for a in range(ncas) for b in range(ncas)).toarray()
                Nops=[Sp._E[a][a].toarray() for a in range(ncas)]; hf=np.zeros(Sp.dim); hf[Sp.hf]=1
                psi=Sp._E[na][na-1]@hf; S2=Sp.s2().toarray()
            else:
                _,c,h,v=res[lab]; H=asp.operator(c,h,v); H=.5*(H+H.T)
                def one(m):
                    hs=np.zeros((n2,n2)); hs[:ncas,:ncas]=m; hs[ncas:,ncas:]=m; return asp.operator(0.,hs,np.zeros((n2,)*4))
                D=one(dzo[np.ix_(act,act)]); Nops=[one(np.diag(np.eye(ncas)[a])) for a in range(ncas)]
                hfdet=((1<<na)-1)|(((1<<na)-1)<<ncas); hf=np.zeros(len(asp.basis)); hf[asp.basis.index(hfdet)]=1
                X=np.zeros((ncas,ncas)); X[na,na-1]=1; psi=one(X)@hf; S2=asp.s2()
        psi=psi/np.linalg.norm(psi)
        out[lab]=spec_quench(H,S2,D,Nops,psi,tgrid)
    f=out["full"]; print(f"== {name} {basis} fz{nfz} ({nel}e,{ncas}o)  full: E0 {f[0]:.6f}  bright {HA2EV*f[1]:.3f} eV |mu|^2 {f[2]:.3f}")
    for lab in ("bare","gs","sa"):
        o=out[lab]; print(f"  {lab:4s} dE0 {1e3*(o[0]-f[0]):7.2f} mHa  bright {HA2EV*o[1]:.3f} eV (err {HA2EV*(o[1]-f[1]):+.3f})  |mu|^2 {o[2]:.3f}  quench max|dn| {np.abs(o[3]-f[3]).max():.4f}",flush=True)
if __name__=="__main__":
    run("LiH_1.6","Li 0 0 0; H 0 0 1.6","sto-3g",0,3,2)
    run("H2O_eq","O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692","sto-3g",0,4,4)
    run("H6_1.5","; ".join(f"H 0 0 {1.5*i}" for i in range(6)),"sto-3g",0,4,4)
    run("LiH_1.6","Li 0 0 0; H 0 0 1.6","6-31g",1,4,2)
    run("LiH_1.6","Li 0 0 0; H 0 0 1.6","cc-pvdz",1,4,2)
