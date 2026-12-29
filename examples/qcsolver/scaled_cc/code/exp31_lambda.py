"""(A) Pauli 1-norm lambda of the active-space Hamiltonian under different orbital choices; (C) overlap of the
reference determinant (and psi_s) with the FCI ground state. Same active window (ncore, nact) for every orbital set."""
import sys, warnings, json; warnings.filterwarnings("ignore")
sys.path.insert(0,"/Users/lantran/pyCMF-v1/src")
import numpy as np, pycmf
from pyscf import gto, scf, ao2mo, mcscf, mp, lo, fci
from lam import lam_formula
from exp22_mrcc import systems
def loc(mol,C,kind):
    return (lo.Boys if kind=="boys" else lo.PM)(mol,C).kernel() if C.shape[1]>1 else C
def orbsets(mol,mf):
    C=mf.mo_coeff; no=mol.nelectron//2; out={"can":C}
    out["boys_ov"]=np.hstack([loc(mol,C[:,:no],"boys"),loc(mol,C[:,no:],"boys")])
    out["pm_ov"]=np.hstack([loc(mol,C[:,:no],"pm"),loc(mol,C[:,no:],"pm")])
    m2=mp.MP2(mf).run(verbose=0); d=m2.make_rdm1(); w,U=np.linalg.eigh(d); out["mp2no"]=C@U[:,::-1]
    ob=pycmf.OBMP2(mf); ob.verbose=0; ob.kernel(); Co=ob.mo_coeff if not isinstance(ob.mo_coeff,(list,tuple)) else ob.mo_coeff[0]
    out["obmp2"]=Co
    out["obmp2_boys_ov"]=np.hstack([loc(mol,Co[:,:no],"boys"),loc(mol,Co[:,no:],"boys")])
    out["boys_all"]=loc(mol,C,"boys")
    return out
res={}
for name in sys.argv[1:]:
    atom,kw=systems[name]; mol=gto.M(atom=atom,basis="sto-3g",verbose=0); mf=scf.RHF(mol).run()
    ncore=kw.get("ncore",0); nact=kw.get("nact",mol.nao-ncore); nel=mol.nelectron-2*ncore
    r={}
    for lab,C in orbsets(mol,mf).items():
        mc=mcscf.CASCI(mf,nact,nel); mc.mo_coeff=C; h1,ec=mc.get_h1eff(); eri=ao2mo.restore(1,mc.get_h2eff(),nact)
        lt,lv,l=lam_formula(h1,eri)
        e,ci=fci.direct_spin1.kernel(h1,eri,nact,nel,ecore=ec,nroots=1)
        g2=None if lab=="boys_all" else float(ci[0,0]**2)
        r[lab]=dict(lam=l,lamT=lt,lamV=lv,E0=e,g2=g2)
    e_ref=r["can"]["E0"]
    print(f"== {name} (ncore {ncore}, nact {nact})")
    for lab,x in r.items():
        print(f"  {lab:14s} lam {x['lam']:8.3f} (T {x['lamT']:7.3f} V {x['lamV']:7.3f})  ratio {x['lam']/r['can']['lam']:.3f}  dE0 {1e3*(x['E0']-e_ref):7.2f} mHa  "+("" if x['g2'] is None else f"|<Phi0|Psi>|^2 {x['g2']:.3f}"),flush=True)
    res[name]=r
json.dump(res,open("results_exp31.json","w"),indent=1,default=float)
