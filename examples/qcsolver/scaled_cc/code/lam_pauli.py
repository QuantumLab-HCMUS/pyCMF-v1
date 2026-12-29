"""Pauli 1-norm lambda (identity excluded) of the JW qubit Hamiltonian, block order (alpha 0..n-1, beta n..2n-1),
computed exactly: |c_{x,z}| = |sum_b (-1)^{z.b} H[b, b^x]| / 2^q (Walsh-Hadamard per X-pattern).
Sanity: ground energy of the (na,nb) sector must equal FCI."""
import numpy as np, scipy.sparse as sp, sys
from fbqk import molecule
from exp10_prep import systems
def ops(q):
    I=sp.identity(2,format="csr"); Z=sp.diags([1.,-1.]).tocsr(); a=sp.csr_matrix(np.array([[0.,1.],[0.,0.]]))
    out=[]
    for p in range(q):        # qubit p is bit p of the index (little-endian)
        m=sp.identity(1,format="csr")
        for k in range(q): m=sp.kron(a if k==p else (Z if k<p else I),m,format="csr")
        out.append(m)
    return out
def fwht(A):  # along axis 1, unnormalized
    A=A.copy(); h=1; N=A.shape[1]
    while h<N:
        A=A.reshape(A.shape[0],-1,2,h); x=A[:,:,0,:].copy(); y=A[:,:,1,:]
        A[:,:,0,:]=x+y; A[:,:,1,:]=x-y; A=A.reshape(-1,N); h*=2
    return A
for name in (sys.argv[1:] or list(systems)):
    atom,kw=systems[name]; m=molecule(atom,**kw); n=m["n"]; q=2*n; N=2**q
    a=ops(q); ad=[x.T.tocsr() for x in a]; h1,eri=m["h1"],m["eri"]
    H=sp.csr_matrix((N,N))
    for p in range(n):
        for r in range(n):
            for sgm in (0,n): H=H+h1[p,r]*(ad[p+sgm]@a[r+sgm])
    for sg in (0,n):
        for tg in (0,n):
            for p in range(n):
                for r in range(n):
                    L=ad[p+sg]@ad[r+tg]
                    if L.nnz==0: continue
                    for qq in range(n):
                        for s_ in range(n):
                            v=eri[p,qq,r,s_]
                            if abs(v)>1e-12: H=H+0.5*v*(L@a[s_+tg]@a[qq+sg])
    H=H.toarray()
    idx=[b for b in range(N) if bin(b&((1<<n)-1)).count("1")==m["na"] and bin(b>>n).count("1")==m["nb"]]
    eg=np.linalg.eigvalsh(H[np.ix_(idx,idx)])[0]+m["ecore"]
    b=np.arange(N); lam=0.0
    for x in range(N):
        v=H[b,b^x]
        if not np.any(v): continue
        c=np.abs(fwht(v[None,:]))[0]/N
        if x==0: c[0]=0.0
        lam+=c.sum()
    # spectral range of H - E_ref in the sector (as used for hn) is reported by exp19; print sector range here too
    ev=np.linalg.eigvalsh(H[np.ix_(idx,idx)])
    print(f"{name}: q={q} |E0-FCI|={abs(eg-m['efci']):.1e}  lambda={lam:.3f} Ha  sector spread={ev[-1]-ev[0]:.3f} Ha",flush=True)
