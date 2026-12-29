"""HF determinant in OBMP2 orbitals as Krylov reference (overlap with FCI, best-Delta Krylov error)."""
import numpy as np, json
from pyscf import gto, scf
import pycmf
from fbqk import *
systems = {
 "H4_1.5":  ("H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5", {}),
 "LiH_1.6": ("Li 0 0 0; H 0 0 1.6", {}),
 "BeH2_1.33": ("Be 0 0 0; H 0 0 1.33; H 0 0 -1.33", dict(ncore=1)),
 "H2O_eq":  ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", dict(ncore=1)),
 "H6_1.5":  ("; ".join(f"H 0 0 {1.5*i}" for i in range(6)), {}),
}
Ds=[0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0]; ns=(2,3,5,7)
out={}
for name,(atom,kw) in systems.items():
    mol=gto.M(atom=atom,basis="sto-3g",verbose=0); mf=scf.RHF(mol).run()
    ob=pycmf.OBMP2(mf); ob.verbose=0; ob.kernel()
    C=np.asarray(ob.mo_coeff)
    if C.ndim==3: C=C[0]
    r={"obmp2_conv":bool(ob.converged),"e_obmp2":float(ob.e_tot)}
    for lab,mo in [("HF",None),("OBMP2",C)]:
        P=Problem(molecule(atom,mo=mo,**kw)); e0=P.e0
        def kry(phi,n,D):
            c=P.evecs.T@phi; st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(n)])
            return 1e3*(gevp(st.conj()@P.H@st.T, st.conj()@st.T,1e-10)[0][0]-e0)
        r[lab]=dict(ovl=float(abs(P.psi0[P.sp.hf])**2), Eref=1e3*(P.energy(P.phi0)-e0),
                    kry=[min(kry(P.phi0,n,D) for D in Ds) for n in ns])
    out[name]=r
    print(f"{name:10s} OBMP2 conv {r['obmp2_conv']} | ref overlap HF {r['HF']['ovl']:.3f} -> OBMP2 {r['OBMP2']['ovl']:.3f} | <ref|H|ref>-E0 {r['HF']['Eref']:.1f} -> {r['OBMP2']['Eref']:.1f} mHa | Krylov n=2,3,5,7: HF "+
          " ".join(f"{x:.4f}" for x in r['HF']['kry'])+" | OBMP2 "+" ".join(f"{x:.4f}" for x in r['OBMP2']['kry']),flush=True)
json.dump(out,open("results_exp8.json","w"),indent=1,default=float)
