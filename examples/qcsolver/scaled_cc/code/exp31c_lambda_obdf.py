"""Active-space lambda: bare CASCI Hamiltonian vs OBDF effective Hamiltonian (same OBMP2 orbitals), with E0 error vs
full-space FCI (in the same basis). Block-encoding cost ~ lambda, so the question is accuracy at equal lambda."""
import sys, warnings, json; warnings.filterwarnings("ignore")
sys.path.insert(0,"/Users/lantran/pyCMF-v1/src")
import numpy as np, pycmf
from pyscf import gto, scf, ao2mo, mcscf, fci
from lam import lam_formula
cases=[("LiH sto","Li 0 0 0; H 0 0 1.6","sto-3g",3,2),("LiH 631g","Li 0 0 0; H 0 0 1.6","6-31g",4,2),
       ("H2O sto","O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692","sto-3g",4,4),
       ("H6_1.5 sto","; ".join(f"H 0 0 {1.5*i}" for i in range(6)),"sto-3g",4,4),
       ("H6_2.0 sto","; ".join(f"H 0 0 {2.0*i}" for i in range(6)),"sto-3g",4,4),
       ("H4_2.0 631g","; ".join(f"H 0 0 {2.0*i}" for i in range(4)),"6-31g",4,4)]
out={}
for name,atom,basis,ncas,nel in cases:
    mol=gto.M(atom=atom,basis=basis,verbose=0); mf=scf.RHF(mol).run()
    efull=fci.FCI(mf).kernel()[0]
    mp=pycmf.OBMP2(mf); mp.verbose=0; mp.kernel(); C=mp.mo_coeff if not isinstance(mp.mo_coeff,(list,tuple)) else mp.mo_coeff[0]
    ob=pycmf.OBDF(mp,ncas,nel); ob.verbose=0; ob.build()
    mc=mcscf.CASCI(mf,ncas,nel); mc.mo_coeff=C; h1b,ecb=mc.get_h1eff(); erib=ao2mo.restore(1,mc.get_h2eff(),ncas)
    h1o,eco=ob.get_h1eff(); erio=ao2mo.restore(1,ob.get_h2eff(),ncas)
    r={}
    for lab,h1,eri,ec in (("bare",h1b,erib,ecb),("obdf",h1o,erio,eco)):
        e=fci.direct_spin1.kernel(h1,eri,ncas,nel,ecore=ec)[0]; r[lab]=dict(lam=lam_formula(h1,eri)[2],err=1e3*(e-efull))
    nmo=C.shape[1]; Cf=mf.mo_coeff; h1f=Cf.T@mf.get_hcore()@Cf; erif=ao2mo.restore(1,ao2mo.kernel(mol,Cf),nmo)
    r["full"]=dict(lam=lam_formula(h1f,erif)[2],err=0.0)
    out[name]=r
    print(f"{name:12s} ({nel}e,{ncas}o) | full lam {r['full']['lam']:7.2f} | bare lam {r['bare']['lam']:6.3f} err {r['bare']['err']:7.2f} mHa | OBDF lam {r['obdf']['lam']:6.3f} err {r['obdf']['err']:7.2f} mHa",flush=True)
json.dump(out,open("results_exp31c.json","w"),indent=1)
