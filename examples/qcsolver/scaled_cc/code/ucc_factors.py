import sys; sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import minimize_scalar
from fbqk import *; from exp22_mrcc import systems, ccsd_active
def factors(P,t1,t2):
    """singlet-pool generators with amplitudes (same pool as ADAPT), coefficient per pool element"""
    no=P.sp.na; out=[]
    for K,lab in zip(P.pool,P.labels):
        if lab[0]=="S": a,i=lab[1:]; c=t1[i,a-no]
        else:
            a,i,b,j=lab[1:]; c=t2[i,j,a-no,b-no]*(0.5 if (a,i)==(b,j) else 1.0)
        if abs(c)>1e-10: out.append((abs(c),c,K))
    return sorted(out,key=lambda x:-x[0])
