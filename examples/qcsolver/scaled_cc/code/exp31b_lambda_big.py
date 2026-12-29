"""lambda in larger bases (full space or frozen core; integrals only, no FCI) for canonical vs OBMP2 vs MP2-NO vs
(occ/virt) localized; plus active-space bare vs OBDF Hamiltonians (same OBMP2 orbitals)."""
import sys, warnings, json; warnings.filterwarnings("ignore")
sys.path.insert(0,"/Users/lantran/pyCMF-v1/src")
import numpy as np, pycmf
from pyscf import gto, scf, ao2mo, mcscf, mp, lo
from lam import lam_formula
G={"LiH":"Li 0 0 0; H 0 0 1.6","H2O":"O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
   "H2O_2x":"O 0 0 0.2346; H 0 1.5144 -0.9384; H 0 -1.5144 -0.9384",
   "H6_1.5":"; ".join(f"H 0 0 {1.5*i}" for i in range(6)),"H6_2.0":"; ".join(f"H 0 0 {2.0*i}" for i in range(6)),
   "N2_1.1":"N 0 0 0; N 0 0 1.1","N2_2.0":"N 0 0 0; N 0 0 2.0"}
out={}
def lamC(mol,mf,C,ncore,nact):
    mc=mcscf.CASCI(mf,nact,mol.nelectron-2*ncore); mc.mo_coeff=C; h1,ec=mc.get_h1eff(); eri=ao2mo.restore(1,mc.get_h2eff(),nact)
    return lam_formula(h1,eri)[2]
for name,atom in G.items():
    for basis in ("6-31g","cc-pvdz"):
        mol=gto.M(atom=atom,basis=basis,verbose=0); mf=scf.RHF(mol).run(); C=mf.mo_coeff; no=mol.nelectron//2
        ncore=0 if name.startswith("H6") else (1 if name!="N2_1.1" and name!="N2_2.0" else 2); nact=mol.nao-ncore
        if nact>30: continue
        ob=pycmf.OBMP2(mf); ob.verbose=0; ob.kernel(); Co=ob.mo_coeff if not isinstance(ob.mo_coeff,(list,tuple)) else ob.mo_coeff[0]
        m2=mp.MP2(mf).run(verbose=0); w,U=np.linalg.eigh(m2.make_rdm1()); Cn=C@U[:,::-1]
        Cb=np.hstack([C[:,:ncore],lo.PM(mol,C[:,ncore:no]).kernel(),lo.PM(mol,C[:,no:]).kernel()])
        Cob=np.hstack([Co[:,:ncore],lo.PM(mol,Co[:,ncore:no]).kernel(),lo.PM(mol,Co[:,no:]).kernel()])
        r={k:lamC(mol,mf,X,ncore,nact) for k,X in (("can",C),("obmp2",Co),("mp2no",Cn),("pm_ov",Cb),("obmp2_pm_ov",Cob))}
        out[f"{name}/{basis}"]=r
        print(f"{name:7s} {basis:8s} nact {nact:2d} | "+"  ".join(f"{k} {v:8.2f} ({v/r['can']:.3f})" for k,v in r.items()),flush=True)
json.dump(out,open("results_exp31b.json","w"),indent=1)
