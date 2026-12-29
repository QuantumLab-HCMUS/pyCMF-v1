"""(1) lambda_DF vs orbitals (active window as exp31); (2) few-determinant baseline for initial-state overlap:
top-k determinants of the exact FCI vector (idealized SCI/CASCI; upper bound for a k-det state)."""
import sys, warnings, json; warnings.filterwarnings("ignore")
sys.path.insert(0,"/Users/lantran/pyCMF-v1/src")
import numpy as np, pycmf
from pyscf import gto, scf, ao2mo, mcscf, lo, fci
from lam import lam_formula, lam_df
from exp22_mrcc import systems
d26=json.load(open("results_exp26.json")); out={}
for name in sys.argv[1:]:
    atom,kw=systems[name]; mol=gto.M(atom=atom,basis="sto-3g",verbose=0); mf=scf.RHF(mol).run(); C=mf.mo_coeff; no=mol.nelectron//2
    ncore=kw.get("ncore",0); nact=kw.get("nact",mol.nao-ncore); nel=mol.nelectron-2*ncore
    ob=pycmf.OBMP2(mf); ob.verbose=0; ob.kernel(); Co=ob.mo_coeff if not isinstance(ob.mo_coeff,(list,tuple)) else ob.mo_coeff[0]
    sets={"can":C,"obmp2":Co,"boys_all":lo.Boys(mol,C).kernel()}
    r={}
    for lab,X in sets.items():
        mc=mcscf.CASCI(mf,nact,nel); mc.mo_coeff=X; h1,ec=mc.get_h1eff(); eri=ao2mo.restore(1,mc.get_h2eff(),nact)
        r[lab]=dict(pauli=lam_formula(h1,eri)[2],df=lam_df(h1,eri)[2],rank=lam_df(h1,eri)[3])
    mc=mcscf.CASCI(mf,nact,nel); h1,ec=mc.get_h1eff(); eri=ao2mo.restore(1,mc.get_h2eff(),nact)
    e,ci=fci.direct_spin1.kernel(h1,eri,nact,nel,ecore=ec); c2=np.sort((ci**2).ravel())[::-1]
    few={k:float(c2[:k].sum()) for k in (1,2,4,8,16)}
    out[name]=dict(lam=r,few=few,psi_s=d26[name]["ov"],psi_s_prep=d26[name]["r"]*d26[name]["prep"],nq=2*nact)
    print(f"{name:9s} | "+" ".join(f"{k}: P {v['pauli']:6.2f} DF {v['df']:6.2f}" for k,v in r.items())+
          f" || gamma2 top-k: "+" ".join(f"{k}:{v:.3f}" for k,v in few.items())+f" | psi_s {d26[name]['ov']:.3f} (prep {d26[name]['r']*d26[name]['prep']} CNOT)",flush=True)
json.dump(out,open("results_exp31d.json","w"),indent=1)
