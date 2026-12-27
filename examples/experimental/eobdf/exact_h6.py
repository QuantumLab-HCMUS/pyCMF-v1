'''Exact (untruncated) projections for H6/6-31G, CAS(6,6), using the eDF3 amplitudes:
    E_t3  : eDF3 as implemented (two-body truncated intermediates, active 3-body kept)
    E_x3  : exact P(H + [H,A] + 1/2[[H,A],A] + 1/6[[[F0,A],A],A])P
    E_inf : exact P e^-A H e^A P
    python exact_h6.py R1,R2,... out.json s'''
import json
import sys
import warnings

import numpy
from pyscf import ao2mo, lib
from pyscf.fci import cistring
from pyscf.fci import direct_nosym as dn

from ncomm import bare
from obdf2 import Downfold
from obdf3 import ActiveSpace
from oodf import build3
from run_h6 import setup

warnings.simplefilter('ignore')
lib.num_threads(2)
NORB, NEL = 12, (3, 3)


def spinfree(h_so, v_so, nmo):
    '''Spin-orbital (h, antisymmetrised v) of a spin-free operator -> spatial (h, X).'''
    a, b = slice(0, nmo), slice(nmo, 2 * nmo)
    h = h_so[a, a]
    X = v_so[a, b, a, b]
    err = max(abs(h_so[b, b] - h).max(), abs(v_so[a, a, a, a] - (X - X.transpose(0, 1, 3, 2))).max(),
              abs(v_so[a, b, b, a] + X.transpose(0, 1, 3, 2)).max())
    return h, X, err


def op(h, X, const=0.):
    '''Function v -> O v for O = const + sum h E + 1/2 sum X p+q+sr (spin free).'''
    g = X.transpose(0, 2, 1, 3).copy()
    eri = dn.absorb_h1e(h, g, NORB, NEL, .5)
    return lambda v: dn.contract_2e(eri, v, NORB, NEL) + const * v


def run(r, s):
    mol, C, n0, osa, e_fci, e_cas = setup(r)
    asp = ActiveSpace(6, (3, 3), osa, 0)
    df = Downfold(mol, C, 0, 6, 6)
    c, h, v, w3 = build3(df, n0, s, singles1=True, singles2=True, keep3=True)
    e_t3 = asp.solve(c, h, v, w3)[0]
    A, n, F0 = df._A3, df._n3, df._F0
    nmo = df.nmo
    ca, ha, va = bare(A[0], A[1], A[2], n)
    hA, XA, errA = spinfree(ha, va, nmo)
    hF = F0[1][:nmo, :nmo]
    # bare H in the MO basis
    h1 = C.T.dot(mol.intor('int1e_kin') + mol.intor('int1e_nuc')).dot(C)
    eri = ao2mo.restore(1, ao2mo.full(mol, C), nmo)
    Hop = op(h1, eri.transpose(0, 2, 1, 3), mol.energy_nuc())
    Aop = op(hA, XA, ca)
    Fop = op(hF, numpy.zeros((nmo,) * 4))
    # model space: alpha and beta strings within the first 6 (active) orbitals
    sa = cistring.make_strings(range(NORB), 3)
    act_mask = (1 << 6) - 1
    ia = numpy.where((sa & ~act_mask) == 0)[0]
    na = len(sa)
    basis = [(i, j) for i in ia for j in ia]

    def unit(k):
        x = numpy.zeros((na, na))
        x[basis[k]] = 1.
        return x

    def com(X, Y):
        return lambda x: X(Y(x)) - Y(X(x))
    HA = com(Hop, Aop)
    HAA = com(HA, Aop)
    FAAA = com(com(com(Fop, Aop), Aop), Aop)
    nP = len(basis)
    Hx3 = numpy.zeros((nP, nP))
    W = numpy.zeros((nP, na * na))
    for k in range(nP):
        x = unit(k)
        y = Hop(x) + HA(x) + .5 * HAA(x) + FAAA(x) / 6.
        Hx3[:, k] = [y[b] for b in basis]
    e_x3 = numpy.linalg.eigvalsh(.5 * (Hx3 + Hx3.T))[0]
    # e^A on the model vectors via Taylor series (A is small)
    for k in range(nP):
        x = unit(k)
        acc, term = x.copy(), x.copy()
        for m in range(1, 40):
            term = Aop(term) / m
            acc += term
            if abs(term).max() < 1e-12:
                break
        W[k] = acc.ravel()
    HW = numpy.array([Hop(w.reshape(na, na)).ravel() for w in W])
    Hinf = W.dot(HW.T)
    e_inf = numpy.linalg.eigvalsh(.5 * (Hinf + Hinf.T))[0]
    res = {'R': r, 'FCI': e_fci, 'eDF3+w3': e_t3, 'exact3': e_x3, 'exact_inf': e_inf,
           'spin_err_A': errA, 'nonherm_x3': abs(Hx3 - Hx3.T).max()}
    print('R=%.2f  eDF3+w3 %7.2f  exact 3rd-order proj %7.2f  exact e^-A H e^A %7.2f  mEh'
          '  (A spin-free err %.1e, x3 asym %.1e)' % (
              r, (e_t3 - e_fci) * 1e3, (e_x3 - e_fci) * 1e3, (e_inf - e_fci) * 1e3, errA,
              res['nonherm_x3']), flush=True)
    return res


if __name__ == '__main__':
    s = float(sys.argv[3])
    out = []
    for r in [float(x) for x in sys.argv[1].split(',')]:
        out.append(run(r, s))
        json.dump(out, open(sys.argv[2], 'w'), indent=1)
