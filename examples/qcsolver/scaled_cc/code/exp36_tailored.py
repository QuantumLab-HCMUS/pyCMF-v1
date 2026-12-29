"""Tailored CCSD amplitudes for the scaled-CC reference in the strong-correlation regime (dim<=400).
TCCSD: CAS(k,k) CASCI amplitudes (t1=c1/c0, t2=c2/c0-t1t1) frozen inside RCCSD; then psi_s=exp(s(T-T^dag))|HF>.
Compare overlap with the lowest HF-connected state: HF, RCCSD-sCC, TCCSD-sCC (s* exact and s_BCH4)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, json, math
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import minimize_scalar
from pyscf import gto, scf, cc, ao2mo, fci
from pyscf.cc import rccsd
from pyscf.ci import cisd
from fbqk import *
from exp22_mrcc import ccsd_active, T_op
def cas_amps(h1,eri,no,k):
    """CASCI over k occupied + k virtual orbitals around the Fermi level; returns t1,t2 blocks (k x k)."""
    core=list(range(no-k)); act=list(range(no-k,no+k))
    h=h1[np.ix_(act,act)].copy()
    for c in core: h+=2*eri[np.ix_(act,act,[c],[c])][:,:,0,0]-eri[np.ix_(act,[c],[c],act)][:,0,0,:]
    g=eri[np.ix_(act,act,act,act)]
    e,ci=fci.direct_spin1.kernel(h,g,2*k,(k,k),nroots=1)
    c0,c1,c2=cisd.cisdvec_to_amplitudes(cisd.from_fcivec(ci,2*k,(k,k)),2*k,k)
    t1=c1/c0; t2=c2/c0-np.einsum("ia,jb->ijab",t1,t1); return t1,t2
def tccsd(h1,eri,ecore,no,k):
    t1c,t2c=cas_amps(h1,eri,no,k); n=h1.shape[0]
    mol=gto.M(verbose=0); mol.nelectron=2*no; mol.incore_anyway=True
    mf=scf.RHF(mol); mf.get_hcore=lambda *a: h1; mf.get_ovlp=lambda *a: np.eye(n)
    mf._eri=ao2mo.restore(8,eri,n); mf.energy_nuc=lambda *a: ecore
    occ=np.zeros(n); occ[:no]=2; mf.mo_coeff=np.eye(n); mf.mo_occ=occ
    dm=np.diag(occ); f=h1+mf.get_veff(mol,dm); mf.mo_energy=np.diag(f).copy(); mf.e_tot=mf.energy_tot(dm); mf.converged=True
    O=slice(no-k,no); V=slice(0,k)
    class T(rccsd.RCCSD):
        def fix(self,t1,t2):
            t1=t1.copy(); t2=t2.copy(); t1[O,V]=t1c; t2[O,O,V,V]=t2c; return t1,t2
        def update_amps(self,t1,t2,eris): return self.fix(*rccsd.RCCSD.update_amps(self,t1,t2,eris))
        def run_diis(self,t1,t2,istep,normt,de,adiis): return self.fix(*rccsd.RCCSD.run_diis(self,t1,t2,istep,normt,de,adiis))
    c=T(mf); c.max_cycle=300; c.verbose=0
    c.kernel()
    if not c.converged:
        c=T(mf); c.max_cycle=500; c.verbose=0; c.diis=False; c.iterative_damping=0.5; c.kernel()
    return c.t1,c.t2,c.e_tot,c.converged
def sCC(P,hf,t1,t2):
    A=(lambda T_:(T_-T_.T).tocsr())(T_op(P,t1,t2,list(range(P.sp.n))))
    E=lambda s:P.energy(expm_multiply(s*A,hf)); ss=minimize_scalar(E,bounds=(0,1.5),method="bounded").x
    return A,ss,E(ss)
out={}
cases=[("H6 1.5","; ".join(f"H 0 0 {1.5*i}" for i in range(6)),{}),("H6 2.0","; ".join(f"H 0 0 {2.0*i}" for i in range(6)),{}),
       ("H6 2.5","; ".join(f"H 0 0 {2.5*i}" for i in range(6)),{}),("H6 3.0","; ".join(f"H 0 0 {3.0*i}" for i in range(6)),{}),
       ("H4sq 1.5","H 0 0 0; H 1.5 0 0; H 1.5 1.5 0; H 0.02 1.5 0",{}),("H4sq 2.0","H 0 0 0; H 2.0 0 0; H 2.0 2.0 0; H 0.02 2.0 0",{}),
       ("N2 2.0","N 0 0 0; N 0 0 2.0",dict(ncore=4,nact=6)),("N2 2.5","N 0 0 0; N 0 0 2.5",dict(ncore=4,nact=6))]
for lab,atom,kw in cases:
    m=molecule(atom,**kw); P=Problem(m); hf=np.real(P.phi0); no=P.sp.na; n=P.sp.n
    ovs=np.abs(P.evecs.T@hf)**2; j=int(np.argmax(ovs>1e-8)); g0=P.evecs[:,j]; e0=P.evals[j]
    ov=lambda A,s: abs(g0@expm_multiply(s*A,hf))**2
    t1,t2,e,cv=ccsd_active(m["h1"],m["eri"],m["ecore"],no,list(range(n)))
    row=dict(ov_hf=ovs[j])
    if cv:
        A,ss,Es=sCC(P,hf,t1,t2); row.update(rccsd_err=1e3*(e-e0),r_s=ss,r_ov=ov(A,ss),r_err=1e3*(Es-e0))
    else: row.update(rccsd_err=None)
    for k in (1,2):
        if k>min(no,n-no): continue
        try:
            t1,t2,e,cv=tccsd(m["h1"],m["eri"],m["ecore"],no,k)
            if not cv: row[f"t{k}"]=None; continue
            A,ss,Es=sCC(P,hf,t1,t2); row[f"t{k}"]=dict(err=1e3*(e-e0),s=ss,ov=ov(A,ss),serr=1e3*(Es-e0))
        except Exception as ex: row[f"t{k}"]=str(ex)[:60]
    out[lab]=row
    f=lambda d: "fail" if not isinstance(d,dict) else f"TCC err {d['err']:7.1f} s* {d['s']:.3f} ov {d['ov']:.3f} E(s*) {d['serr']:6.1f}"
    rc=f"RCCSD err {row['rccsd_err']:7.1f} s* {row['r_s']:.3f} ov {row['r_ov']:.3f} E(s*) {row['r_err']:6.1f}" if row['rccsd_err'] is not None else "RCCSD not converged"
    print(f"{lab:9s} HF ov {row['ov_hf']:.3f} | {rc} | CAS(2,2): {f(row.get('t1'))} | CAS(4,4): {f(row.get('t2'))}",flush=True)
json.dump(out,open("results_exp36_tailored.json","w"),indent=1,default=float)
