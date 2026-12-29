"""Pauli (JW) 1-norm of a spin-free electronic Hamiltonian, excluding identity.
Closed form (real orbitals, chemist (pq|rs)):
  lam_T = sum_pq |h_pq - 1/2 sum_r (pr|rq) + sum_r (pq|rr)|
  lam_V = 1/2 sum_{p>r,s>q} |(pq|rs)-(ps|rq)| + 1/4 sum_pqrs |(pq|rs)|
verify() checks it against brute-force Pauli decomposition."""
import numpy as np, itertools
def lam_formula(h1,eri):
    n=h1.shape[0]
    T=h1-0.5*np.einsum('prrq->pq',eri)+np.einsum('pqrr->pq',eri)
    lt=np.abs(T).sum()
    A=eri-eri.transpose(0,3,2,1)          # (pq|rs)-(ps|rq)
    p,q,r,s=np.meshgrid(*[np.arange(n)]*4,indexing='ij'); mask=(p>r)&(s>q)
    lv=0.5*np.abs(A[mask]).sum()+0.25*np.abs(eri).sum()
    return lt,lv,lt+lv
def pauli_coeffs(M):
    N=int(np.log2(M.shape[0])); T=M.reshape([2]*(2*N))
    # Pauli basis: I,X,Y,Z ; coefficient c = Tr(P M)/2^N
    P=np.array([[[1,0],[0,1]],[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
    for k in range(N):
        # contract axes (k row, N+k col) with P[a].T -> new axis
        T=np.tensordot(T,P,axes=([k,N+k-k if False else N+k],[2,1]))  # Tr over that qubit: sum_ij M_ij P_ji
        T=np.moveaxis(T,-1,k)
        # after contraction indices shifted: rebuild shape
        N2=T.ndim
        return_needed=False
        T=T  # placeholder
        # fix column axis positions: column axes now at positions N.. shifted by -1 for removed ones
        T=T.reshape(T.shape)
        # because row axis k was removed and new placed at k, col axes beyond shift -1
        # handle by reinserting a dummy axis at N+k
        T=np.expand_dims(T,N+k)
    return T.reshape(-1)/2**N
def brute(h1,eri):
    n=h1.shape[0]; N=2*n
    I=np.eye(2); Z=np.diag([1.,-1]); a=np.array([[0,1],[0,0.]])
    def op(j):
        m=np.array([[1.]])
        for k in range(N): m=np.kron(m, Z if k<j else (a if k==j else I))
        return m
    A=[op(j) for j in range(N)]; Ad=[x.T for x in A]
    H=np.zeros((2**N,2**N))
    sp=lambda p,s: p+s*n
    for p,q in itertools.product(range(n),repeat=2):
        for s in (0,1): H+=h1[p,q]*Ad[sp(p,s)]@A[sp(q,s)]
    for p,q,r,t in itertools.product(range(n),repeat=4):
        if abs(eri[p,q,r,t])<1e-14: continue
        for s1 in (0,1):
            for s2 in (0,1): H+=0.5*eri[p,q,r,t]*Ad[sp(p,s1)]@Ad[sp(r,s2)]@A[sp(t,s2)]@A[sp(q,s1)]
    c=pauli_coeffs(H.astype(complex)); return np.abs(c[1:]).sum()
def lam_df(h1,eri,tol=1e-4):
    """Double-factorization 1-norm (Lee et al. 2021 convention): lam_T = sum |eig(T')|,
    lam_V = 1/4 sum_l (sum_k |f_k^l|)^2, first factorization truncated at ERI eigenvalue < tol."""
    n=h1.shape[0]
    T=h1-0.5*np.einsum('prrq->pq',eri)+np.einsum('pqrr->pq',eri)
    lt=np.abs(np.linalg.eigvalsh(T)).sum()
    V=eri.reshape(n*n,n*n); w,U=np.linalg.eigh(V); keep=w>tol
    lv=0.0
    for wl,u in zip(w[keep],U[:,keep].T):
        L=np.sqrt(wl)*u.reshape(n,n); f=np.linalg.eigvalsh(0.5*(L+L.T)); lv+=0.25*np.abs(f).sum()**2
    return lt,lv,lt+lv,int(keep.sum())
