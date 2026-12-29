"""Unrestricted scaled-CC reference (dim<=400): UHF -> UCCSD amplitudes, psi_s = exp(s(T-T^dag))|UHF> in UHF MO basis.
Overlap with the lowest SINGLET FCI state, <S^2> of psi_s; compare with RHF/RCCSD route (exp34)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, json, sys
from functools import reduce
from scipy.linalg import expm, eigh
from scipy.optimize import minimize_scalar
from pyscf import gto, scf, cc, ao2mo, fci
from pyscf.fci import cistring, direct_uhf, spin_op
def Emats(norb,ne):
    strs=cistring.make_strings(range(norb),ne); d=len(strs); link=cistring.gen_linkstr_index(range(norb),ne)
    E=np.zeros((norb,norb,d,d))
    for s0 in range(d):
        for a,i,s1,sg in link[s0]: E[a,i,s1,s0]+=sg
    return E
def run(lab,atom,stab=True):
    mol=gto.M(atom=atom,basis="sto-3g",spin=0,verbose=0); n=mol.nao; na=nb=mol.nelectron//2
    rhf=scf.RHF(mol).run()
    mf=scf.UHF(mol); dm=mf.get_init_guess(); dm[0][0,0]+=0.3; dm[1][0,0]-=0.3   # break symmetry
    mf.kernel(dm)
    if stab:
        for _ in range(3):
            mo,_,st,_=mf.stability(return_status=True)
            if st: break
            mf.kernel(mf.make_rdm1(mo,mf.mo_occ))
    ca,cb=mf.mo_coeff; S=mol.intor("int1e_ovlp")
    ss_uhf=mf.spin_square()[0]
    ucc=cc.UCCSD(mf); ucc.max_cycle=300; ucc.kernel(); conv=ucc.converged
    t1a,t1b=ucc.t1; t2aa,t2ab,t2bb=ucc.t2
    # Hamiltonian in UHF basis
    h=mf.get_hcore(); h1=(ca.T@h@ca, cb.T@h@cb)
    eri=(ao2mo.kernel(mol,ca,compact=False).reshape([n]*4), ao2mo.kernel(mol,(ca,ca,cb,cb),compact=False).reshape([n]*4), ao2mo.kernel(mol,cb,compact=False).reshape([n]*4))
    h2=direct_uhf.absorb_h1e(h1,eri,n,(na,nb),.5)
    da=cistring.num_strings(n,na); D=da*da
    Hm=np.zeros((D,D))
    for k in range(D):
        v=np.zeros(D); v[k]=1; Hm[:,k]=direct_uhf.contract_2e(h2,v.reshape(da,da),n,(na,nb)).ravel()
    Hm=.5*(Hm+Hm.T); w,V=eigh(Hm); enuc=mol.energy_nuc()
    s2=[spin_op.spin_square(V[:,k].reshape(da,da),n,(na,nb),(ca,cb),S)[0] for k in range(min(D,12))]
    k0=next(k for k in range(len(s2)) if s2[k]<1e-3); g0=V[:,k0]
    # cluster operator (occupied = first na orbitals in each spin)
    E=Emats(n,na); I=np.eye(da); o=na
    Ta=sum(t1a[i,a]*E[o+a,i] for i in range(o) for a in range(n-o))+.25*sum(t2aa[i,j,a,b]*E[o+a,i]@E[o+b,j] for i in range(o) for j in range(o) for a in range(n-o) for b in range(n-o))
    Tb=sum(t1b[i,a]*E[o+a,i] for i in range(o) for a in range(n-o))+.25*sum(t2bb[i,j,a,b]*E[o+a,i]@E[o+b,j] for i in range(o) for j in range(o) for a in range(n-o) for b in range(n-o))
    T=np.kron(Ta,I)+np.kron(I,Tb)+sum(t2ab[i,j,a,b]*np.kron(E[o+a,i],E[o+b,j]) for i in range(o) for j in range(o) for a in range(n-o) for b in range(n-o))
    A=T-T.T; ref=np.zeros(D); ref[0]=1   # string 0 = lowest orbitals occupied
    psi=lambda s: expm(s*A)@ref
    En=lambda s: psi(s)@Hm@psi(s)
    ss=minimize_scalar(En,bounds=(0,1.5),method="bounded").x
    ov=lambda s: abs(g0@psi(s))**2
    S2=lambda s: spin_op.spin_square(psi(s).reshape(da,da),n,(na,nb),(ca,cb),S)[0]
    s2all=np.array([spin_op.spin_square(V[:,k].reshape(da,da),n,(na,nb),(ca,cb),S)[0] for k in range(D)])
    sing=s2all<1e-3; ps=psi(ss); wsing=float(np.sum((V[:,sing].T@ps)**2)); ov_proj=ov(ss)/wsing
    gap_any=1e3*(w[1]-w[0]) if k0==0 else None; gap_sing=1e3*(w[np.where(sing)[0][1]]-w[k0])
    low=w<w[0]+1.6e-3; w_low=float(np.sum((V[:,low].T@ps)**2)); n_low=int(low.sum()); wl_uhf=float(np.sum((V[:,low].T@ref)**2))
    r0=dict(w_low=w_low,n_low=n_low,w_low_uhf=wl_uhf,w_singlet=wsing,ov_proj=ov_proj,gap_any=gap_any,gap_singlet=gap_sing)
    r=dict(uccsd_conv=bool(conv),e_ucc=1e3*(ucc.e_tot-(w[k0]+enuc)),ss_uhf=ss_uhf,s_star=ss,
           ov_uhf=ov(0),ov_s1=ov(1),ov_s=ov(ss),S2_s=S2(ss),err_s=1e3*(En(ss)-w[k0]),gs_singlet_is_lowest=(k0==0),
           **r0)
    print(f"{lab:9s} UCCSD conv={conv!s:5s} err {r['e_ucc']:8.1f} | <S2>UHF {ss_uhf:.2f} | s* {ss:.3f} | ov UHF {r['ov_uhf']:.3f} s=1 {r['ov_s1']:.3f} s* {r['ov_s']:.3f} | <S2>psi_s {r['S2_s']:.2f} | E(s*)-E0 {r['err_s']:.1f} mHa | singlet wt {r['w_singlet']:.3f} -> ov after S-projection {r['ov_proj']:.3f} | weight within 1.6 mHa of E0: UHF {r['w_low_uhf']:.3f} psi_s {r['w_low']:.3f} ({r['n_low']} states) | gap {r['gap_any']:.2f}",flush=True)
    return r
out={}
for R in (1.5,2.0,2.5,3.0,3.5):
    out[f"H6 {R}"]=run(f"H6 {R}","; ".join(f"H 0 0 {R*i}" for i in range(6)))
for R in (2.0,3.0):
    out[f"H4sq {R}"]=run(f"H4sq {R}",f"H 0 0 0; H {R} 0 0; H {R} {R} 0; H 0.02 {R} 0")
json.dump(out,open("results_exp35_uccsd.json","w"),indent=1,default=float)
