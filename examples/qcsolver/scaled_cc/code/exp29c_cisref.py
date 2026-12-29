"""Excited reference candidates for target = first excited singlet in the ground-state symmetry block:
CIS (singlet, same block), e^{sA}|CIS>, and their overlap with target / ground."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, json, sys
from scipy.sparse.linalg import expm_multiply
from fbqk import *
from exp22_mrcc import systems, ccsd_active
from ucc_factors import factors
d=json.load(open('results_exp26.json')); out={}
for name in sys.argv[1:]:
    atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); sp=P.sp; idp=list(range(sp.n)); hf=np.real(P.phi0)
    t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],sp.na,idp); F=factors(P,t1,t2); s=d[name]["s"]; r=d[name]["r"]
    def dress(x,sc=s):
        v=x.copy()
        for _ in range(r):
            for _,c,K in F: v=expm_multiply(sc*c*K/r,v)
        return v
    ev,V=P.evals,P.evecs; S2=P.S2; s2=np.real(np.einsum('ik,ik->k',V.conj(),S2@V))
    whf=np.abs(V.T@hf)**2; blk=[k for k in range(len(ev)) if whf[k]>1e-10]; Pb=V[:,blk]
    tgt=[k for k in blk if abs(s2[k])<1e-6][1]
    hfdet=sp.dets[sp.hf]; lev=np.array([bin(int(x^hfdet)).count('1')//2 for x in sp.dets])
    I=np.where(lev==1)[0]; Hs=P.H[np.ix_(I,I)]; Hs=Hs.toarray() if hasattr(Hs,'toarray') else Hs
    S2s=S2[np.ix_(I,I)]; S2s=S2s.toarray() if hasattr(S2s,'toarray') else S2s
    ec,Vc=np.linalg.eigh(Hs+10*S2s)   # push non-singlets up
    cis=None
    for j in range(len(ec)):
        x=np.zeros(sp.dim); x[I]=Vc[:,j]
        if np.linalg.norm(Pb.T@x)**2>0.5: cis=x; ecis=ec[j]; break
    phi=dress(cis); phi/=np.linalg.norm(phi)
    ov=lambda x,k: abs(V[:,k]@x)**2
    res=dict(gap=1e3*(ev[tgt]-ev[0]),cis_gap=1e3*(ecis-ev[0]),ov_cis=ov(cis,tgt),ov_dressed=ov(phi,tgt),gs_in_dressed=ov(phi,0),
             e_dressed_err=1e3*(P.energy(phi)-ev[tgt]))
    out[name]=res
    print(f"{name:9s} target gap {res['gap']:6.0f} mHa | CIS: ov {res['ov_cis']:.3f} | e^(sA)CIS: ov {res['ov_dressed']:.3f}, GS weight {res['gs_in_dressed']:.3f}, E-Etgt {res['e_dressed_err']:7.1f} mHa",flush=True)
json.dump(out,open("results_exp29c.json","w"),indent=1,default=float)
