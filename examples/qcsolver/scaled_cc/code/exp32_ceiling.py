"""P1 ceiling test: is the 0.5-1 eV active-space error for the bright state due to orbital relaxation?
Same active space: (a) CASCI on GS (RHF) orbitals, (a') CASCI on GS-CASSCF orbitals, (b) SA-CASSCF (1/2 GS + 1/2 bright),
(c) Delta-CASSCF (state-specific bright - GS CASSCF). Reference: FCI in the full basis (frozen-core where noted).
Bright state = lowest singlet with |mu|^2 > 0.05 (same as exp28)."""
import sys, warnings, json; warnings.filterwarnings("ignore")
import numpy as np
from pyscf import gto, scf, mcscf, fci, ao2mo
EV=27.211386
cases=[("LiH sto","Li 0 0 0; H 0 0 1.6","sto-3g",3,2,0),("LiH 631g","Li 0 0 0; H 0 0 1.6","6-31g",4,2,1),
       ("LiH ccpvdz","Li 0 0 0; H 0 0 1.6","cc-pvdz",4,2,1),
       ("H2O sto","O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692","sto-3g",4,4,0),
       ("H6_1.5 sto","; ".join(f"H 0 0 {1.5*i}" for i in range(6)),"sto-3g",4,4,0)]
def singlet_solver(mol,n=8):
    s=fci.direct_spin1.FCI(mol); s=fci.addons.fix_spin_(s,ss=0); s.nroots=n; return s
def bright(mc,mol,nroots):
    """CASCI-like analysis on mc.mo_coeff: energies of singlet roots + |mu|^2 from root 0."""
    cas=mcscf.CASCI(mol.RHF() if False else mc._scf,mc.ncas,mc.nelecas); cas.mo_coeff=mc.mo_coeff
    cas.fcisolver=singlet_solver(mol,nroots); cas.verbose=0; e=cas.kernel()[0]; ci=cas.ci
    nc=mc.ncore; Ca=mc.mo_coeff[:,nc:nc+mc.ncas]
    with mol.with_common_orig((0,0,0)): dip=mol.intor("int1e_r")
    D=[Ca.T@d@Ca for d in dip]; mu=[]
    for k in range(1,len(ci)):
        t=cas.fcisolver.trans_rdm1(ci[0],ci[k],mc.ncas,mc.nelecas); mu.append(sum(np.sum(t*Dx)**2 for Dx in D))
    return np.array(e),np.array(mu)
def first_bright(e,mu):
    j=next(k for k in range(len(mu)) if mu[k]>0.05)+1; return j,(e[j]-e[0])*EV,mu[j-1]
out={}
for name,atom,basis,ncas,nel,fc in cases:
    mol=gto.M(atom=atom,basis=basis,verbose=0,symmetry=False); mf=scf.RHF(mol).run()
    # FCI reference (frozen core fc orbitals) with bright selection
    ncore_full=fc; nact_full=mol.nao-fc
    casf=mcscf.CASCI(mf,nact_full,mol.nelectron-2*fc); casf.fcisolver=singlet_solver(mol,12); casf.verbose=0
    class W: pass
    ef,muf=bright(casf,mol,12); jf,wf,mf_=first_bright(ef,muf)
    r={"fci":wf}
    nr=8
    # (a) CASCI on RHF orbitals
    ca=mcscf.CASCI(mf,ncas,nel); ca.verbose=0
    e,mu=bright(ca,mol,nr); ja,wa,_=first_bright(e,mu); r["a_casci_rhf"]=wa
    # GS CASSCF
    gs=mcscf.CASSCF(mf,ncas,nel); gs.fcisolver=singlet_solver(mol,1); gs.fcisolver.nroots=1; gs.verbose=0; gs.kernel()
    e,mu=bright(gs,mol,nr); jg,wg,_=first_bright(e,mu); r["a2_casci_gscasscf"]=wg
    # (b) SA-CASSCF: 1/2 GS + 1/2 bright (index from RHF-CASCI analysis)
    w=np.zeros(ja+1); w[0]=0.5; w[ja]=0.5
    sa=mcscf.CASSCF(mf,ncas,nel); sa.fcisolver=singlet_solver(mol,ja+1); sa.verbose=0
    sa=sa.state_average_(list(w)); sa.kernel()
    e,mu=bright(sa,mol,nr); jb,wb,_=first_bright(e,mu); r["b_sa_casscf"]=wb
    # (c) Delta-CASSCF: state-specific bright root
    ss=mcscf.CASSCF(mf,ncas,nel); ss.fcisolver=singlet_solver(mol,ja+1); ss.verbose=0
    ss=ss.state_specific_(ja); 
    try:
        ss.kernel(); r["c_delta_casscf"]=(ss.e_tot-gs.e_tot)*EV
    except Exception as ex: r["c_delta_casscf"]=None
    out[name]=r
    f=lambda x: "  --  " if x is None else f"{x:7.3f} ({x-wf:+.3f})"
    print(f"{name:11s} ({nel}e,{ncas}o) FCI {wf:7.3f} | (a) CASCI/RHF {f(r['a_casci_rhf'])} | (a') CASCI/GS-CASSCF {f(r['a2_casci_gscasscf'])} | (b) SA {f(r['b_sa_casscf'])} | (c) dCASSCF {f(r['c_delta_casscf'])}",flush=True)
json.dump(out,open("results_exp32.json","w"),indent=1)
