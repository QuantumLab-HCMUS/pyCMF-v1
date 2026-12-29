import numpy as np
from fbqk import *
P=Problem(molecule("H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5"))
# gradient check of ADAPT grads vs A from signals (dE/dtheta for exp(theta K) == A)
A,_=P.signals(P.phi0); v=np.real(P.phi0)
g=np.array([2*(P.H@v)@(K@v) for K in P.pool]); print("grad==A:",np.allclose(g,A))
h=P.adapt_vqe(L=8)
for x in h: print(x["L"], 1e3*(x["E"]-P.e0), x["nfev"])
# adjoint grad check
