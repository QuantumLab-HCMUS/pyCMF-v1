import numpy as np, time
from fbqk import *
for name, atom, kw in [("H2","H 0 0 0; H 0 0 0.74",{}),
                       ("H4 linear 1.5A","H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5",{}),
                       ("LiH 1.6A","Li 0 0 0; H 0 0 1.6",{})]:
    t=time.time(); m=molecule(atom,**kw); P=Problem(m)
    print(name, "dim",P.sp.dim,"pool",len(P.pool),"Ehf",m["ehf"],"Efci",m["efci"],"%.1fs"%(time.time()-t))
    # HF energy check
    assert abs(P.energy(P.phi0)-m["ehf"])<1e-8
    # S2 of ground state, drivers commute with S2
    print("  <S2> gs", P.psi0@(P.S2@P.psi0), " max|[K,S2]|", max(abs((K@P.S2-P.S2@K)).max() for K in P.pool))
    # finite-difference check of A_m on a random complex state in the sector
    rng=np.random.default_rng(1); phi=P.U_H(P.phi0,0.7); phi=P.driver_step(phi,rng.standard_normal(len(P.pool))*0.1,1.0)
    A,S=P.signals(phi,metric=True); h=1e-5; err=0
    for m_ in range(min(5,len(A))):
        b=np.zeros(len(A)); b[m_]=1
        fd=(P.energy(P.driver_step(phi,b,h))-P.energy(P.driver_step(phi,b,-h)))/(2*h)
        err=max(err,abs(fd-A[m_]))
    print("  max |A - finite diff| =",err)
