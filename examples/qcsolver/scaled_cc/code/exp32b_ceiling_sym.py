"""P1 ceiling test with symmetry-labelled state matching. Target = FCI bright state (lowest singlet with |mu|^2>0.05),
identified by (irrep, rank within irrep); every method uses the same (irrep, rank)."""
import sys, warnings, json; warnings.filterwarnings("ignore")
import numpy as np
from pyscf import gto, scf, mcscf, fci, symm
EV=27.211386
cases_all=[("LiH sto","Li 0 0 0; H 0 0 1.6","sto-3g",3,2,0),("LiH 631g","Li 0 0 0; H 0 0 1.6","6-31g",4,2,1),
       ("LiH ccpvdz","Li 0 0 0; H 0 0 1.6","cc-pvdz",4,2,1),
       ("H2O sto","O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692","sto-3g",4,4,0),
       ("H6_1.5 sto","; ".join(f"H 0 0 {1.5*i}" for i in range(6)),"sto-3g",4,4,0)]
NR=10
cases=cases_all
MODE=sys.argv[1] if len(sys.argv)>1 else "rank"
def solver(mol,irrep,n):
    s=fci.direct_spin1_symm.FCI(mol); s.wfnsym=irrep; s.nroots=n; s.spin=0; s=fci.addons.fix_spin_(s,ss=0); return s
def casci_states(mf,C,ncas,nel,irreps,mol):
    """per irrep: energies & ci of NR singlet roots on orbitals C"""
    out={}
    for ir in irreps:
        cas=mcscf.CASCI(mf,ncas,nel); cas.mo_coeff=C; cas.fcisolver=solver(mol,ir,NR); cas.verbose=0
        try: e,_,ci,_,_=cas.kernel()
        except Exception: continue
        e=np.atleast_1d(e); ci=ci if isinstance(ci,list) else [ci]; out[ir]=(e,ci,cas)
    return out
def tdip(cas,ci0,ci1,mol):
    nc=cas.ncore; Ca=cas.mo_coeff[:,nc:nc+cas.ncas]
    with mol.with_common_orig((0,0,0)): dip=mol.intor("int1e_r")
    t=fci.direct_spin1.trans_rdm1(ci0,ci1,cas.ncas,cas.nelecas); return sum(np.sum(t*(Ca.T@d@Ca))**2 for d in dip)
out={}
for name,atom,basis,ncas,nel,fc in cases:
    sub="C2v" if name.startswith(("LiH","H2O")) else "D2h"; mol=gto.M(atom=atom,basis=basis,verbose=0,symmetry=True,symmetry_subgroup=sub); mf=scf.RHF(mol).run()
    irreps=list(mol.irrep_name); gsir=mol.irrep_name[0]  # totally symmetric (closed shell GS)
    def analyse(st,label):
        e0=st[gsir][0][0]; ci0=st[gsir][1][0]; cas0=st[gsir][2]; lst=[]
        for ir,(e,ci,cas) in st.items():
            for k in range(len(e)):
                if ir==gsir and k==0: continue
                lst.append((e[k],ir,k,tdip(cas0,ci0,ci[k],mol)))
        return e0,sorted(lst)
    # FCI (frozen core fc)
    stF=casci_states(mf,mf.mo_coeff,mol.nao-fc,mol.nelectron-2*fc,irreps,mol); e0F,lF=analyse(stF,"fci")
    eB,irB,kB,muB=next(x for x in lF if x[3]>0.05); wF=(eB-e0F)*EV
    r=dict(fci=wF,irrep=irB,rank=kB,mu=muB)
    if MODE=="maxmu":
        cand=[x for x in lF if x[1]==irB]; eB,irB,kB,muB=max(cand,key=lambda x:x[3]); wF=(eB-e0F)*EV; r.update(fci=wF,rank=kB,mu=muB)
    def exc_on(C,tag):
        st=casci_states(mf,C,ncas,nel,[gsir,irB],mol)
        if irB not in st: return None,None
        mus=[tdip(st[gsir][2],st[gsir][1][0],c,mol) for c in st[irB][1]]
        if irB==gsir: mus[0]=-1.0
        k=int(np.argmax(mus)) if MODE=="maxmu" else kB
        if k>=len(mus): return None,None
        exc_on.k=k
        return (st[irB][0][k]-st[gsir][0][0])*EV, mus[k]
    r["a"],r["a_mu"]=exc_on(mf.mo_coeff,"a"); kA=exc_on.k if MODE=="maxmu" else kB
    gs=mcscf.CASSCF(mf,ncas,nel); gs.fcisolver=solver(mol,gsir,1); gs.verbose=0; gs.kernel()
    r["a2"],r["a2_mu"]=exc_on(gs.mo_coeff,"a2")
    # (b) SA: 1/2 GS + 1/2 target
    sa=mcscf.CASSCF(mf,ncas,nel); sa.verbose=0
    if irB==gsir:
        sa.fcisolver=solver(mol,gsir,kA+1); w=[0.0]*(kA+1); w[0]=0.5; w[kA]+=0.5; sa=sa.state_average_(w)
    else:
        n=max(kA+1,2); w=[0.5,0.0]+[0.0]*n; w[2+kA]=0.5; sa=mcscf.state_average_mix_(sa,[solver(mol,gsir,2),solver(mol,irB,n)],w)
    sa.kernel(); r["b"],r["b_mu"]=exc_on(sa.mo_coeff,"b")
    # (c) Delta-CASSCF
    ss=mcscf.CASSCF(mf,ncas,nel); ss.fcisolver=solver(mol,irB,max(kA+1,2) if irB==gsir else kA+1); ss.verbose=0
    if kA>0 or irB==gsir: ss=ss.state_specific_(kA)
    ss.kernel(); eS=ss.e_tot if np.ndim(ss.e_tot)==0 else ss.e_tot[kA]
    r["c"]=(eS-gs.e_tot)*EV
    out[name]=r
    f=lambda x: "   --   " if x is None else f"{x:6.3f} ({x-wF:+.3f})"
    print(f"{name:11s} ({nel}e,{ncas}o) target {irB}#{kB} mu2 {muB:.2f} FCI {wF:6.3f} | (a) CASCI/RHF {f(r['a'])} | (a') CASCI/GS-CASSCF {f(r['a2'])} | (b) SA-CASSCF {f(r['b'])} | (c) dCASSCF {f(r['c'])}",flush=True)
json.dump(out,open(f"results_exp32b_{MODE}.json","w"),indent=1,default=float)
