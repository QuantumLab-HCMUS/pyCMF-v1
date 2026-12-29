"""Two checks requested in the JSTD review (18/12/2026).
(A) CNOT model vs simulation: ADAPT simulates exp(theta*K) for a spin-adapted generator K = sum of spin-orbital parts,
    while CNOTs are counted for the product of spin-orbital exponentials. At the optimized ADAPT angles, compare the
    energy of the prepared state, and the exact Krylov energy (Delta rule) for n>=2, between the two circuits.
(B) Winner's curse: re-evaluate sigma* (q=10%) of the Table 4 winning configurations with three independent seed sets
    (100 samples each) and recompute the realistic and upper-bound total shots and the ratios."""
import numpy as np, json, re, sys
from scipy.sparse.linalg import expm_multiply
from fbqk import *
from exp10_prep import systems
from exp19_toeplitz import moments, toeplitz, noisy, TGT
SEEDS=100
def parts(P, lab):
    sp_=P.sp; n=sp_.n
    a1=lambda p,q: sp_.op([(p,1),(q,0)])
    if lab[0]=="S":
        _,a,i=lab; ts=[a1(a,i), a1(a+n,i+n)]
    else:
        _,a,i,b,j=lab; ts={}
        for s in (0,1):
            for t in (0,1):
                m=(a1(a+s*n,i+s*n)@a1(b+t*n,j+t*n)).tocsr(); m.eliminate_zeros()
                if m.nnz==0: continue
                key=tuple(sorted([(a+s*n,i+s*n),(b+t*n,j+t*n)]))
                ts[key]=ts.get(key,0)+m
        ts=list(ts.values())
    return [(t-t.T).tocsr() for t in ts]
def errs(h,s,eref,hn,sig,e0,seed):
    rng=np.random.default_rng(seed); out=[]
    for _ in range(SEEDS):
        Hn,Sn,_,_=noisy(h,s,sig,hn,rng); out.append(1e3*(gevp(Hn,Sn,10*sig,1)[0][0]+eref-e0))
    return np.array(out)
def sigstar(h,s,eref,hn,e0,seed,q=0.10):
    fr=lambda ls: np.mean(np.abs(errs(h,s,eref,hn,10**ls,e0,seed))>TGT)
    lo,hi=-7.0,-2.0
    if fr(lo)>q: return None
    for _ in range(8):
        mid=(lo+hi)/2
        if fr(mid)<=q: lo=mid
        else: hi=mid
    return 10**lo
log=open("log_exp33_checks.txt","w")
def pr(*a):
    s=" ".join(str(x) for x in a); print(s,flush=True); log.write(s+"\n"); log.flush()
win={}; cur=None
for l in open("log_exp20.txt"):
    m=re.match(r"== (\S+)",l)
    if m: cur=m.group(1); win[cur]=[]; continue
    for v,L,n in re.findall(r"\[(\w+) L=(\d+) n=(\d+)",l):
        win[cur].append((v,int(L),int(n)))
names=sys.argv[1:] or list(systems)
for name in names:
    atom,kw=systems[name]; P=Problem(molecule(atom,**kw)); e0=P.e0; M=len(P.pool)
    D=np.pi/(P.evals[-1]-P.evals[0]); eref=P.energy(P.phi0); hn=max(abs(P.evals[0]-eref),abs(P.evals[-1]-eref))
    hist={}; steps={}
    for lab,mi in (("full",500),("it2",2)):
        h=P.adapt_vqe(L=40,maxiter_opt=mi); hist[lab]=h; prev=P.phi0; Eprev=P.energy(P.phi0); st=[]
        for x in h:
            g=np.sort(np.abs(P.signals(prev)[0]))[::-1]
            st.append(dict(gap=g[0]-g[1],dE=Eprev-x["E"],nf=x["nfev_step"],l=x["L"])); prev=x["state"]; Eprev=x["E"]
        steps[lab]=st
    rows={(r["var"],r["L"],r["n"]):r for r in json.load(open(f"results_exp19_{name}.json"))[name]["all"]}
    pr(f"== {name}")
    cfgs=sorted(set(win[name]))
    # (A)
    for v,L,n in cfgs:
        if L==0: pr(f"  A {v} L=0 n={n}: HF, no ADAPT circuit"); continue
        x=hist[v][L-1]; phi=np.real(P.phi0).astype(float)
        for j,t in zip(x["ops"],x["theta"]):
            for K in parts(P,P.labels[j]): phi=expm_multiply(t*K,phi)
        ps=x["state"]; dEp=1e3*(P.energy(phi)-P.energy(ps)); line=f"  A {v} L={L} n={n}: dE_prep {dEp:+.4f} mHa"
        if n>=2:
            ek=[]
            for st in (ps,phi.astype(complex)):
                h,s=moments(P,st,n,D,eref); ek.append(1e3*(gevp(toeplitz(h),toeplitz(s),1e-10,1)[0][0]+eref-e0))
            line+=f" | Krylov err sum {ek[0]:.4f} prod {ek[1]:.4f} (d {ek[1]-ek[0]:+.4f})"
        pr(line)
    # (B)
    res={}
    for v,L,n in cfgs:
        r=rows[(v,L,n)]; psi=P.phi0 if L==0 else hist[v][L-1]["state"]
        h,s=moments(P,psi,n,D,eref); out=[]
        for seed in (101,202,303):
            sg=sigstar(h,s,eref,hn,e0,seed)
            if sg is None: out.append(None); continue
            real=r["nel"]/sg**2
            for st in steps[v][:L]:
                real+=2*M/max(st["gap"]/(3*hn),sg)**2+st["nf"]*(1+2*st["l"])/max(st["dE"]/(3*hn),sg)**2
            out.append((sg,real,(r["eee"]+r["nel"])/sg**2))
        res[(v,L,n)]=out
        pr(f"  B {v} L={L} n={n}: sigma* seed1 {r['sig_0.1']:.2e} | new " + ", ".join("None" if o is None else f"{o[0]:.2e}" for o in out))
    pr("  ratios n=1 best / Krylov best, per seed set (realistic, upper bound):")
    for k,(ci,key) in enumerate((("real",1),("pess",2))):
        for si in range(3):
            a=[res[c][si][key] for c in res if c[2]==1 and res[c][si]]; b=[res[c][si][key] for c in res if c[2]>=2 and res[c][si]]
            pr(f"    {ci} seed set {si+1}: {min(a)/min(b):.3g}")
