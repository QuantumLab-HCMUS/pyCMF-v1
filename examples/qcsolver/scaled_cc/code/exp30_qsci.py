"""Does psi_s help sample-based methods? Sample bitstrings (|c|^2), spin-close (swap alpha/beta), diagonalize H in the
selected determinants. Inputs: psi_s (scaled), psi_1 (s=1, TE-QSCI-like unscaled UCC(CCSD)), and SKQD-style union of
e^{-iHk dt}|ref>, k<5, for ref=HF and ref=psi_s. Report median #shots to reach 1.6 mHa (20 seeds)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, json, sys
from scipy.sparse.linalg import expm_multiply
from fbqk import *
from exp22_mrcc import systems, ccsd_active
from ucc_factors import factors
d=json.load(open('results_exp26.json')); out={}
for name in sys.argv[1:]:
    atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); sp=P.sp; hf=np.real(P.phi0)
    t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],sp.na,list(range(sp.n))); F=factors(P,t1,t2); r=d[name]["r"]
    def prep(sc):
        v=hf.copy()
        for _ in range(r):
            for _,c,K in F: v=expm_multiply(sc*c*K/r,v)
        return v.astype(complex)
    H=P.H.toarray() if hasattr(P.H,'toarray') else P.H
    na=len(sp.astr); nb=len(sp.bstr); ia,ib=np.divmod(np.arange(sp.dim),nb)   # dets ravel order: a-major
    def close(idx):
        a=np.unique(ia[idx]); b=np.unique(ib[idx]); ab=np.union1d(a,b) if na==nb else None
        if ab is not None: a=b=ab
        return (a[:,None]*nb+b[None,:]).ravel()
    def err(sel): 
        e=np.linalg.eigvalsh(H[np.ix_(sel,sel)])[0]; return 1e3*(e-P.e0)
    D=np.pi/(P.evals[-1]-P.evals[0])
    def krylov_probs(ref,n=5): return [np.abs(P.U_H(ref,k*D))**2 for k in range(n)]
    inputs={"psi_s":[np.abs(prep(d[name]["s"]))**2],"psi_1":[np.abs(prep(1.0))**2],
            "SKQD_hf":krylov_probs(P.phi0),"SKQD_s":krylov_probs(prep(d[name]["s"]))}
    res={}
    for lab,probs in inputs.items():
        need=[]
        for seed in range(20):
            rng=np.random.default_rng(seed); got=None
            for N in [2**k for k in range(4,21)]:
                idx=np.unique(np.concatenate([rng.choice(sp.dim,size=max(1,N//len(probs)),p=p/p.sum()) for p in probs]))
                sel=close(idx)
                if err(sel)<1.6: got=(N,len(sel)); break
            need.append(got)
        ok=[g for g in need if g]; med=(int(np.median([g[0] for g in ok])),int(np.median([g[1] for g in ok]))) if len(ok)>=10 else None
        res[lab]=med
    out[name]=dict(dim=sp.dim,res=res)
    print(f"{name:9s} dim {sp.dim:4d} | "+" | ".join(f"{k}: {'--' if v is None else f'{v[0]:.0e} sh, d={v[1]}'}" for k,v in res.items()),flush=True)
json.dump(out,open("results_exp30.json","w"),indent=1,default=float)
