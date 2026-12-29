"""Prototype A (static OBDF): is OBDF's one-body correction enough for dynamics/spectra?
Common orbitals = OBMP2 orbitals. Three Hamiltonians: FULL (all orbitals, exact), BARE (CASCI in active),
OBDF (CASCI + v_ext). Tests: (1) E0 and low excitation energies + z-dipole strengths, (2) quench from the
HOMO->LUMO singlet: active occupations n_p(t)."""
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"/Users/lantran/pyCMF-v1/src")
import numpy as np, json
import pycmf
from pyscf import gto, scf, ao2mo, mcscf
from fbqk import Space
def ham(h1,eri,ec,n,na):
    S=Space(n,na,na); H=S.hamiltonian(h1,eri,ec); return S,H
def hf_vec(S):
    v=np.zeros(S.dim); v[S.hf]=1; return v
def run(name,atom,ncas,nelecas,basis="sto-3g",tgrid=np.linspace(0,60,121)):
    mol=gto.M(atom=atom,basis=basis,verbose=0); mf=scf.RHF(mol).run()
    mp=pycmf.OBMP2(mf); mp.verbose=0; mp.kernel()
    ob=pycmf.OBDF(mp,ncas,nelecas); ob.verbose=0; ob.build()
    C=mp.mo_coeff if not isinstance(mp.mo_coeff,(list,tuple)) else mp.mo_coeff[0]
    nmo=C.shape[1]; nocc=mol.nelectron//2; nca=nelecas//2; ncore=nocc-nca; act=list(range(ncore,ncore+ncas))
    # FULL in OBMP2 orbitals
    h1f=C.T@mf.get_hcore()@C; erif=ao2mo.restore(1,ao2mo.kernel(mol,C),nmo); Sf,Hf=ham(h1f,erif,mol.energy_nuc(),nmo,nocc)
    # BARE CASCI with same orbitals
    mc=mcscf.CASCI(mf,ncas,nelecas); mc.mo_coeff=C; h1b,ecb=mc.get_h1eff(); erib=ao2mo.restore(1,mc.get_h2eff(),ncas)
    Sb,Hb=ham(h1b,erib,ecb,ncas,nca)
    h1o,eco=ob.get_h1eff(); So,Ho=ham(h1o,ob.get_h2eff(),eco,ncas,nca)
    dz=C.T@mol.intor("int1e_r")[2]@C
    def dip(S,idx):  # z-dipole operator (electronic) in this space
        D=0*S._E[0][0]
        for a,p in enumerate(idx):
            for b,q in enumerate(idx):
                if abs(dz[p,q])>1e-12: D=D+dz[p,q]*S._E[a][b]
        return D
    out={}
    for lab,S,H,idx in (("full",Sf,Hf,list(range(nmo))),("bare",Sb,Hb,act),("obdf",So,Ho,act)):
        w,V=np.linalg.eigh(H); S2=S.s2(); D=dip(S,idx)
        sing=[k for k in range(len(w)) if abs(V[:,k]@(S2@V[:,k]))<1e-6]
        g=sing[0]; exc=[(w[k]-w[g], abs(V[:,k]@(D@V[:,g]))**2) for k in sing[1:]]
        bright=sorted([x for x in exc if x[1]>1e-3],key=lambda x:x[0])[:3]
        # quench: HOMO->LUMO singlet in this space; occupations of active orbitals
        hidx=idx.index(act[nca-1]); lidx=idx.index(act[nca]); psi=S._E[lidx][hidx]@hf_vec(S); psi/=np.linalg.norm(psi)
        c=V.T@psi; occ=[]
        for t in tgrid:
            v=V@(np.exp(-1j*w*t)*c); occ.append([float(np.real(np.vdot(v,S._E[idx.index(p)][idx.index(p)]@v))) for p in act])
        out[lab]=dict(e0=w[g],dim=S.dim,bright=bright,occ=np.array(occ))
    f=out["full"]; print(f"== {name} full dim {f['dim']}, active ({nelecas}e,{ncas}o) dim {out['bare']['dim']}")
    for lab in ("full","bare","obdf"):
        o=out[lab]; err=1e3*(o["e0"]-f["e0"]); docc=np.abs(o["occ"]-f["occ"]).max() if lab!="full" else 0
        print(f"  {lab:4s} E0 err {err:7.2f} mHa | bright exc (eV, |mu|^2): "+", ".join(f"{27.2114*e:.3f}/{s:.3f}" for e,s in o["bright"])+f" | quench max|dn| {docc:.4f}")
    return out
if __name__=="__main__":
    run("LiH_1.6","Li 0 0 0; H 0 0 1.6",3,2)
    run("LiH_1.6","Li 0 0 0; H 0 0 1.6",4,2)
    run("H2O_eq","O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",4,4)
    run("H6_1.5","; ".join(f"H 0 0 {1.5*i}" for i in range(6)),4,4)
