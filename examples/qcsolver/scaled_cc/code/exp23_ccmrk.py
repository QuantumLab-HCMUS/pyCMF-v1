"""CC-dressed multireference real-time Krylov (CC-MRSQK) vs bare-determinant MRSQK vs single-ref.
Basis: e^{-i m D H} psi_k, k<K refs, m<n.  psi_k = exp(T_k-T_k^dag)|Phi_k> (classical RCCSD amps) or |Phi_k>.
Noise: one Hadamard-test estimate per distinct (k,l,lag) for H' and S (block Toeplitz), s_0^{kk}=1 exact."""
import numpy as np, json, sys, time
from fbqk import *
from exp22_mrcc import build_states, det_vec, systems, TGT, SEEDS
from exp12_noise import trotter_cnots
def lagmats(P,V,n,D,eref):
    """G[k,l,d] = <psi_k| e^{-i d D H} (H-eref)|psi_l>, F = overlap, d in -(n-1)..n-1"""
    C=P.evecs.T@V; ds=np.arange(-(n-1),n)
    ph=np.exp(-1j*np.outer(ds,P.evals)*D)                     # (nd, dim)
    F=np.einsum('ik,di,il->kld',C.conj(),ph,C); G=np.einsum('ik,di,i,il->kld',C.conj(),ph,P.evals-eref,C)
    return F,G,ds
def assemble(F,G,ds,n):
    K=F.shape[0]; off=n-1; S=np.zeros((K*n,K*n),complex); H=np.zeros_like(S)
    for k in range(K):
        for l in range(K):
            for a in range(n):
                for b in range(n):
                    d=b-a; S[k*n+a,l*n+b]=F[k,l,d+off]; H[k*n+a,l*n+b]=G[k,l,d+off]
    return H,S
def add_noise(F,G,sig,hn,rng):
    """independent estimate per distinct element; Hermitian partner F[l,k,-d]=conj(F[k,l,d])"""
    K,_,nd=F.shape; off=nd//2; F=F.copy(); G=G.copy()
    for k in range(K):
        for l in range(k,K):
            for d in range(nd):
                if k==l and d<off: continue
                z=rng.standard_normal(4)
                if k==l and d==off:
                    G[k,k,d]+=sig*hn*z[0]; continue
                F[k,l,d]+=sig*(z[0]+1j*z[1]); G[k,l,d]+=sig*hn*(z[2]+1j*z[3])
                F[l,k,2*off-d]=np.conj(F[k,l,d]); G[l,k,2*off-d]=np.conj(G[k,l,d])
    return F,G
def err(F,G,ds,n,eref,e0,sig,hn,rng=None):
    if rng is not None: F,G=add_noise(F,G,sig,hn,rng)
    H,S=assemble(F,G,ds,n); return 1e3*(gevp(H,S,10*sig if sig>0 else 1e-10,1)[0][0]+eref-e0)
def sigstar(F,G,ds,n,eref,e0,hn,q=0.10):
    def fr(ls):
        rng=np.random.default_rng(1); s=10**ls
        return np.mean([abs(err(F,G,ds,n,eref,e0,s,hn,rng))>TGT for _ in range(SEEDS)])
    lo,hi=-7.0,-2.0
    if fr(lo)>q: return None
    for _ in range(8):
        mid=(lo+hi)/2
        if fr(mid)<=q: lo=mid
        else: hi=mid
    return 10**lo
if __name__=="__main__":
    names=sys.argv[1:] or list(systems); out={}
    for name in names:
        t0=time.time(); atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); e0=P.e0
        eref=P.energy(P.phi0); hn=max(abs(P.evals[0]-eref),abs(P.evals[-1]-eref)); D=np.pi/(P.evals[-1]-P.evals[0])
        tc=trotter_cnots(m); st=[s for s in build_states(P,m,4) if s["conv"]]
        print(f"== {name} dim {P.sp.dim} E_HF-E0 {1e3*(eref-e0):.1f}  CCSD-conv refs {len(st)}  E_CCSD-E0 {1e3*(st[0]['e_cc']-e0):.2f}  Trotter/step {tc}",flush=True)
        rows=[]
        for lab,dress in (("bare",False),("cc",True)):
            for K in range(1,len(st)+1):
                V=np.array([s["psi"] if dress else det_vec(P,s["perm"][:P.sp.na]) for s in st[:K]]).T.astype(complex)
                preps=[s["prep"] if dress else 0 for s in st[:K]]
                for n in (1,2,3,5,7):
                    if K*n>14: continue
                    F,G,ds=lagmats(P,V,n,D,eref); ex=err(F,G,ds,n,eref,e0,0,hn)
                    sg=sigstar(F,G,ds,n,eref,e0,hn)
                    nel=1 if (K==1 and n==1) else K*(4*n-3)+K*(K-1)//2*4*(2*n-1)
                    pc=max([3*p for p in preps]+[3*(a+b) for i,a in enumerate(preps) for b in preps[i+1:]]) if (K>1 or n>1) else preps[0]
                    cn=pc+2*tc*(n-1); sh=None if sg is None else nel/sg**2
                    rows.append(dict(kind=lab,K=K,n=n,exact=ex,sig=sg,shots=sh,cnot=cn))
                    print(f"  {lab:4s} K={K} n={n}: exact {ex:8.2f} mHa  shots {'--' if sh is None else f'{sh:.1e}'}  CNOT {cn}",flush=True)
        out[name]=dict(rows=rows,trotter=tc,ehf=eref-e0,nref=len(st))
        json.dump(out,open(f"results_exp23_{'_'.join(names)}.json","w"),indent=1,default=float)
