'''N2/6-31G model universe for exact checks: 1s frozen (folded in), core 2sg 2su,
CAS(6,6), 4 virtuals (2 ag + one pi_u pair); 12 orbitals, 10 electrons.
eDF variants vs FCI in this universe, and (exact=1) exact projections with the eDF3 A.
    python n2small.py R1,R2,... out.json s exact'''
import json
import sys
import warnings

import numpy
from pyscf import ao2mo, fci, gto, lib, mcscf, scf, symm
from pyscf.fci import cistring
from pyscf.fci import direct_nosym as dn

from ncomm import bare
from obdf2 import Downfold
from obdf3 import ActiveSpace, bare3, build_exact, sym_eigh
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)
NORB, NEL = 12, (5, 5)


def setup(r):
    mol = gto.M(atom='N 0 0 0; N 0 0 %.4f' % r, basis='6-31g', symmetry='D2h', verbose=0)
    mf = scf.RHF(mol)
    mf.irrep_nelec = {'Ag': 6, 'B1u': 4, 'B2u': 2, 'B3u': 2}
    mf.run(conv_tol=1e-11)
    lab = numpy.array(symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, mf.mo_coeff))
    occ = numpy.where(mf.mo_occ > 0)[0]
    first = lambda ir, k, pool: [i for i in pool if lab[i] == ir][:k]
    frozen = first('Ag', 1, occ) + first('B1u', 1, occ)
    core = first('Ag', 2, occ)[1:] + first('B1u', 2, occ)[1:]
    vir = numpy.where(mf.mo_occ == 0)[0]
    act = first('Ag', 3, occ)[2:] + first('B2u', 1, occ) + first('B3u', 1, occ) \
        + first('B2g', 1, vir) + first('B3g', 1, vir) + first('B1u', 1, vir)
    rest = [i for i in vir if i not in act]
    virt = first('Ag', 2, rest) + first('B2u', 1, rest) + first('B3u', 1, rest)
    idx = frozen + core + act + virt
    C = mf.mo_coeff[:, idx]
    orbsym = numpy.array(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    # frozen-core effective integrals over the 12 correlated orbitals
    cas = mcscf.CASCI(mf, 12, 10)
    cas.ncore = 2
    h1, ecore = cas.get_h1eff(C)
    Cc = C[:, 2:]
    eri = ao2mo.restore(1, ao2mo.full(mol, Cc), 12)
    # CASCI(6,6) natural orbitals inside the universe
    ca = fci.direct_spin1.FCI()
    sa = slice(2, 8)
    hc = h1 + 2 * numpy.einsum('pqii->pq', eri[:, :, :2, :2]) - numpy.einsum('piiq->pq', eri[:, :2, :2, :])
    ecas, civ = ca.kernel(hc[sa, sa], eri[sa, sa, sa, sa], 6, (3, 3))
    dm = ca.make_rdm1(civ, 6, (3, 3))
    occa, U = sym_eigh(dm, orbsym[4:10])
    Cc = Cc.copy()
    Cc[:, 2:8] = Cc[:, 2:8].dot(U)
    h1 = Cc.T.dot(mf.get_hcore()).dot(Cc)
    h1 = cas.get_h1eff(numpy.hstack([C[:, :2], Cc]))[0]
    eri = ao2mo.restore(1, ao2mo.full(mol, Cc), 12)
    e_fci = fci.direct_spin1.kernel(h1, eri, 12, NEL, ecore=ecore, conv_tol=1e-11)[0]
    return mol, Cc, h1, eri, ecore, occa, orbsym[4:10], e_fci, orbsym[2:]


def make_df(mol, Cc, h1, eri, ecore):
    df = Downfold(mol, Cc, 2, 6, 6)
    nmo = 12
    hso = numpy.zeros((24, 24))
    hso[:nmo, :nmo] = hso[nmo:, nmo:] = h1
    g = numpy.zeros((24,) * 4)
    phys = eri.transpose(0, 2, 1, 3)
    for s1 in (0, nmo):
        for s2 in (0, nmo):
            g[s1:s1 + nmo, s2:s2 + nmo, s1:s1 + nmo, s2:s2 + nmo] = phys
    df.h, df.v, df.enuc = hso, g - g.transpose(0, 1, 3, 2), ecore
    return df


def op(h, X, const=0.):
    g = X.transpose(0, 2, 1, 3).copy()
    e = dn.absorb_h1e(h, g, NORB, NEL, .5)
    return lambda v: dn.contract_2e(e, v, NORB, NEL) + const * v


def exact(df, h1, eri, ecore, osym):
    A, n, F0 = df._A3, df._n3, df._F0
    nmo = 12
    ca, ha, va = bare(A[0], A[1], A[2], n)
    a, b = slice(0, nmo), slice(nmo, 2 * nmo)
    hA, XA = ha[a, a], va[a, b, a, b]
    Hop = op(h1, eri.transpose(0, 2, 1, 3), ecore)
    Aop = op(hA, XA, ca)
    Fop = op(F0[1][a, a], numpy.zeros((nmo,) * 4))
    s = cistring.make_strings(range(NORB), 5)
    core, actm = 0b11, 0b11111100
    ia = numpy.where(((s & core) == core) & ((s & ~(core | actm)) == 0))[0]
    na = len(s)
    irr = numpy.array([numpy.bitwise_xor.reduce(osym[[p for p in range(NORB) if st >> p & 1]])
                       for st in s])
    basis = [(i, j) for i in ia for j in ia if irr[i] ^ irr[j] == 0]
    com = lambda X, Y: (lambda x: X(Y(x)) - Y(X(x)))
    HA, HAA = com(Hop, Aop), com(com(Hop, Aop), Aop)
    FAAA = com(com(com(Fop, Aop), Aop), Aop)
    nP = len(basis)
    Hx3 = numpy.zeros((nP, nP))
    W = numpy.zeros((nP, na * na))
    for k in range(nP):
        x = numpy.zeros((na, na))
        x[basis[k]] = 1.
        y = Hop(x) + HA(x) + .5 * HAA(x) + FAAA(x) / 6.
        Hx3[:, k] = [y[q] for q in basis]
        acc, term = x.copy(), x.copy()
        for m in range(1, 40):
            term = Aop(term) / m
            acc += term
            if abs(term).max() < 1e-12:
                break
        W[k] = acc.ravel()
    HW = numpy.array([Hop(w.reshape(na, na)).ravel() for w in W])
    e_x3 = numpy.linalg.eigvalsh(.5 * (Hx3 + Hx3.T))[0]
    e_inf = numpy.linalg.eigvalsh(.5 * (W.dot(HW.T) + HW.dot(W.T)))[0]
    return e_x3, e_inf


if __name__ == '__main__':
    s = float(sys.argv[3])
    do_exact = len(sys.argv) > 4 and sys.argv[4] == '1'
    out = []
    for r in [float(x) for x in sys.argv[1].split(',')]:
        mol, Cc, h1, eri, ecore, n0, osa, e_fci, osym = setup(r)
        asp = ActiveSpace(6, (3, 3), osa, 0)
        df = make_df(mol, Cc, h1, eri, ecore)
        na = df.occupations(n0)[df.act]
        e = {'eDF2': asp.solve(*build_exact(df, n0, s=s, keep3=False))[0]}
        for key, kw in (('wact0', dict(wact=0.)), ('ext', dict(wact='ext')), ('eDF3', {})):
            c, h, v, w3 = build3(df, n0, s, singles1=True, singles2=True, keep3=True, **kw)
            dc, dh, dv = bare3(w3, na)
            e[key] = asp.solve(c - dc, h - dh, v - dv, None)[0]
            e[key + '+w3'] = asp.solve(c, h, v, w3)[0]
        if do_exact:
            e['exact3'], e['exact_inf'] = exact(df, h1, eri, ecore, numpy.asarray(osym))
        print('R=%.4f n=%s ' % (r, numpy.round(n0, 2)) + ' '.join(
            '%s %.2f' % (k, (x - e_fci) * 1e3) for k, x in e.items()), flush=True)
        out.append({'R': r, 'FCI': e_fci, **e, 'n': n0.tolist()})
        json.dump(out, open(sys.argv[2], 'w'), indent=1)
