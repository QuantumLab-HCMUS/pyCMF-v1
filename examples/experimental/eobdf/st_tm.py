'''Singlet-triplet gap of ScH (X 1Sigma+ / a 3Delta, A2 component) vs frozen-core FCI.
cc-pVDZ, Sc 1s-3p frozen (9 orbitals), 4 valence electrons in 39 orbitals.
Active space Sc 4s 4p 3d + H 1s, CAS(4,10), chosen per irrep by an AVAS-type projection onto
ANO-RCC-MB AOs (the canonical virtual order puts diffuse s/p/d functions below the 3d).
The frozen core is folded into (h, E_core) and removed from the spin-orbital tensors (FCDownfold),
which is exact because no amplitude carries a frozen index.
    python st_tm.py ScH out.json [opt]       gap (opt: frozen-core FCI bond lengths)
    python st_tm.py check                     FCDownfold vs Downfold on SiH2 (5 frozen orbitals)'''
import json
import sys

import numpy
from pyscf import gto, scf, symm

import st_gap
from obdf2 import Downfold, so_index, so_integrals


class FCDownfold(Downfold):
    '''Downfold over the non-frozen orbitals C[:, ncore:]; the frozen core enters only through
    its mean field (h + J - K/2) and the constant E_core.'''

    def __init__(self, mol, C, ncore, ncas, nelecas):
        Cc, Cn = C[:, :ncore], C[:, ncore:]
        self.mol, self.C = mol, Cn
        self.nmo = nmo = Cn.shape[1]
        self.ncore, self.ncas, self.nelecas = 0, ncas, nelecas
        hao = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
        dmc = 2 * Cc.dot(Cc.T)
        vj, vk = scf.hf.get_jk(mol, dmc)
        veff = vj - .5 * vk
        self.h, self.v = so_integrals(mol, Cn)
        hc = Cn.T.dot(veff).dot(Cn)
        self.h[:nmo, :nmo] += hc
        self.h[nmo:, nmo:] += hc
        self.enuc = mol.energy_nuc() + numpy.einsum('ij,ji->', dmc, hao + .5 * veff)
        self.core = so_index([], nmo)
        self.act = so_index(range(ncas), nmo)
        self.vir = so_index(range(ncas, nmo), nmo)

    # st_gap.run sets df.frozen = nfz; here the frozen core is already folded away
    frozen = property(lambda self: 0, lambda self, x: None)


def avas_irrep(labels, ncas_irrep, nfz, basis='ano-rcc-mb'):
    '''All non-frozen occupied orbitals are active; in each irrep the virtual combinations with the
    largest projection onto the target minimal-basis AOs complete the active space.'''
    def select(mc, mf):
        mol, C, occ = mf.mol, mf.mo_coeff, mf.mo_occ
        pmol = mol.copy()
        pmol.basis = basis
        pmol.build(False, False)
        idx = pmol.search_ao_label(labels)
        s2 = pmol.intor_symmetric('int1e_ovlp')[numpy.ix_(idx, idx)]
        s21 = gto.intor_cross('int1e_ovlp', pmol, mol)[idx]
        osym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
        assert (occ[:nfz] == 2).all()
        oact = numpy.where(occ > 0)[0]
        oact = oact[oact >= nfz]
        act, rest = [C[:, oact]], []
        for ir, name in zip(mol.irrep_id, mol.irrep_name):
            vir = numpy.where((occ == 0) & (osym == ir))[0]
            nv = ncas_irrep.get(name, 0) - numpy.count_nonzero(osym[oact] == ir)
            sa = s21.dot(C[:, vir])
            u = numpy.linalg.eigh(sa.T.dot(numpy.linalg.solve(s2, sa)))[1][:, ::-1]
            act.append(C[:, vir].dot(u[:, :nv]))
            rest.append(C[:, vir].dot(u[:, nv:]))
        Cs = numpy.hstack([C[:, :nfz]] + act + rest)
        assert sum(a.shape[1] for a in act) == sum(ncas_irrep.values())
        return Cs
    return select


st_gap.MOL['ScH'] = dict(
    group='C2v', geom=st_gap.diat('Sc', 'H'), charge=0, nfz=9, nact=(4, 10),
    select=avas_irrep(['Sc 4s', 'Sc 4p', 'Sc 3d', 'H 1s'], {'A1': 5, 'A2': 1, 'B1': 2, 'B2': 2}, 9),
    states={'1Sigma+': (0, (1.775,), {'A1': 14, 'A2': 0, 'B1': 4, 'B2': 4}, 'A1'),
            '3Delta': (2, (1.80,), {'A1': (7, 6), 'A2': (1, 0), 'B1': (2, 2), 'B2': (2, 2)}, None)})


def optimise(name, label):
    '''frozen-core FCI bond length of a diatomic state'''
    from scipy.optimize import minimize_scalar
    r0 = st_gap.MOL[name]['states'][label][1][0]
    r = minimize_scalar(lambda x: st_gap.fci_ref(name, label, (x,))[0], bracket=(r0 - .03, r0 + .03),
                        tol=1e-6)
    return (float(r.x),), float(r.fun)


def check():
    out = {}
    for cls in (Downfold, FCDownfold):
        st_gap.Downfold = cls
        out[cls.__name__] = r = st_gap.run('SiH2', '3B1', ref=None)
        print(cls.__name__, '  '.join('%s %.10f' % (k, r[k]) for k in ('CASCI', 'eOBDF2', 'eOBDF3',
                                                                          'eOBDF3+<W3>')), flush=True)
    d = max(abs(out['Downfold'][k] - out['FCDownfold'][k]) for k in ('eOBDF2', 'eOBDF3', 'eOBDF3+<W3>'))
    print('max |diff| %.2e Eh' % d)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
        sys.exit()
    name, out = sys.argv[1], sys.argv[2]
    opt = 'opt' in sys.argv[3:]
    st_gap.Downfold = FCDownfold
    res = []
    for label in st_gap.MOL[name]['states']:
        geo = None
        if opt:
            geo, efci = optimise(name, label)
            print('%s %s FCI bond length r=%.4f E=%.10f' % (name, label, geo[0], efci), flush=True)
        r = st_gap.run(name, label, ref='fci', geo=geo)
        res.append(r)
        print(json.dumps(r), flush=True)
        json.dump(res, open(out, 'w'), indent=1)
    t, s = (res[0], res[1]) if res[0]['spin'] == 2 else (res[1], res[0])
    print('%s gap E(T)-E(S) kcal/mol' % name)
    for k in ('ref', 'CASCI', 'CASSCF', 'NEVPT2', 'eOBDF2', 'eOBDF3', 'eOBDF3+<W3>'):
        g = (t[k] - s[k]) * 627.5095
        err = '  errT %7.2f errS %7.2f mEh  gap err %6.2f' % (
            (t[k] - t['ref']) * 1e3, (s[k] - s['ref']) * 1e3, g - (t['ref'] - s['ref']) * 627.5095)
        print('%-12s %8.3f%s' % (k, g, err), flush=True)
