"""Noise check of the candidate pipelines (prep + real-time Krylov) with an energy-free
Delta rule (Delta = pi / spectral spread of the sector) and threshold eps = 10*sigma.
Also: CNOT estimate of one first-order Trotter step exp(-iH dt) (JW, unoptimized)."""
import numpy as np, json, sys
from fbqk import *
from costs import driver_cnots, _inside
from exp10_prep import systems

def trotter_cnots(m):
    """first-order Trotter step of the full JW Hamiltonian, each distinct spin-orbital
    excitation term a+p a+q a_r a_s + h.c. (p<q, r<s, (p,q)!=(r,s)) costed as a double (13+2 ladders),
    each number-number term n_p n_q as 2 CNOTs, one-body hoppings as singles. Upper-bound style."""
    n=m["n"]; h1=m["h1"]; eri=m["eri"]; N=2*n
    def so(p): return p%n, p//n
    cn=0
    # two-body antisymmetrized <pq||rs> in spin orbitals
    def g(p,q,r,s):
        (P,sp),(Q,sq),(R,sr),(S,ss)=so(p),so(q),so(r),so(s)
        v=0.0
        if sp==sr and sq==ss: v+=eri[P,R,Q,S]
        if sp==ss and sq==sr: v-=eri[P,S,Q,R]
        return v
    pairs=[(p,q) for p in range(N) for q in range(p+1,N)]
    for a,(p,q) in enumerate(pairs):
        for (r,s) in pairs[a:]:
            if abs(g(p,q,r,s))<1e-10: continue
            if (p,q)==(r,s): cn+=2
            else: cn+=13+2*(_inside(p,r)+_inside(q,s))
    for p in range(N):
        for q in range(p+1,N):
            (P,sp),(Q,sq)=so(p),so(q)
            if sp==sq and abs(h1[P,Q])>1e-10: cn+=2*abs(p-q)
    return cn

if __name__ == "__main__":
    out={}
    for name in (sys.argv[1:] or list(systems)):
        atom,kw=systems[name]; m=molecule(atom,**kw); P=Problem(m); e0=P.e0
        spread=P.evals[-1]-P.evals[0]; D=np.pi/spread
        tc=trotter_cnots(m)
        preps={"HF":P.phi0}
        h=P.adapt_vqe(L=12,maxiter_opt=2)
        for L in (2,4,8,12):
            if L<=len(h): preps[f"ADAPT-it2 L={L}"]=h[L-1]["state"]
        g=P.adapt_greedy(L=12)
        for L in (4,8):
            if L<=len(g): preps[f"greedy L={L}"]=g[L-1]["state"]
        print(f"== {name}  spread {spread:.2f} Ha -> Delta {D:.3f};  one Trotter step ~ {tc} CNOT (JW, unoptimized)")
        R={}
        for lab,phi in preps.items():
            row=[]
            for nk in (3,5,7):
                c=P.evecs.T@phi; st=np.array([P.evecs@(np.exp(-1j*P.evals*D*j)*c) for j in range(nk)])
                idx=list(range(nk)); ex=1e3*(qkd(P,st,idx,eps=1e-10)[0][0]-e0)
                cell=[ex]
                for sig in (1e-4,1e-3):
                    errs=np.array([1e3*(qkd(P,st,idx,eps=10*sig,noise=sig,rng=np.random.default_rng(s))[0][0]-e0) for s in range(30)])
                    cell+= [float(np.median(errs)), float(np.mean(errs<-1.6))]
                row.append(cell)
            R[lab]=row
            print(f"   {lab:16s}"+" | ".join(f"n={nk}: ex {c[0]:7.3f}  s1e-4 {c[1]:7.3f}({c[2]:.2f})  s1e-3 {c[3]:7.3f}({c[4]:.2f})" for nk,c in zip((3,5,7),row)),flush=True)
        out[name]=dict(spread=spread,Delta=D,trotter_cnots=tc,res=R)
    json.dump(out,open("results_exp12.json","w"),indent=1,default=float)
