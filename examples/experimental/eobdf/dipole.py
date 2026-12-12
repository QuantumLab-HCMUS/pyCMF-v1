'''Dipole moments from eOBDF (cc-pVDZ, frozen core).
relaxed: finite field, mu = -dE/dF (central difference, field along the symmetry axis z), for
         frozen-core FCI, CASSCF, SC-NEVPT2, eOBDF2, eOBDF3, eOBDF3+<W3>;
unrelaxed (RDM-based): <Psi|P e^{-A} mu e^{A} P|Psi> through second order in A, contracted with the
         1- and 2-RDM of the active solver (eOBDF2: A = A1, eOBDF3: A = A1 + A2), and the bare
         operator with the solver 1-RDM.
    python dipole.py NAME STATE r1,r2,... out.json [F]'''
import json
import sys
import warnings

import numpy
from pyscf import gto, lib, mcscf, mrpt, scf, symm

import st_gap
from ncomm import bare, comm, comm_proj, normal_order
from obdf2 import Downfold
from obdf3 import ActiveSpace, bare3, build_exact, sym_eigh
from oodf import build3, doubles

warnings.simplefilter('ignore')
lib.num_threads(2)
AU2D = 2.541746
C2V_AH = dict(group='C2v', cas_irrep={'A1': 3, 'B1': 1, 'B2': 1}, core_irrep={'A1': 1}, nfz=1)
st_gap.MOL.update({
    'HF': dict(C2V_AH, geom=st_gap.diat('F', 'H'), charge=0, nact=(8, 5),
               states={'1Sigma+': (0, (0.917,), {'A1': 6, 'B1': 2, 'B2': 2}, 'A1')}),
    'BH': dict(C2V_AH, geom=st_gap.diat('B', 'H'), charge=0, nact=(4, 5),
               states={'1Sigma+': (0, (1.2324,), {'A1': 6, 'B1': 0, 'B2': 0}, 'A1')}),
    'H2O': dict(group='C2v', cas_irrep={'A1': 3, 'B1': 1, 'B2': 2}, core_irrep={'A1': 1}, nfz=1,
                geom=st_gap.ah2('O'), charge=0, nact=(8, 6),
                states={'1A1': (0, (0.9578, 104.48), None, 'A1')}),
    'LiH': dict(group='C2v', cas_irrep={'A1': 2}, core_irrep={'A1': 1}, nfz=1, geom=st_gap.diat('Li', 'H'),
                charge=0, nact=(2, 2), states={'1Sigma+': (0, (1.5957,), None, 'A1')}),
})


def scf_field(name, label, geo, F):
    m = st_gap.MOL[name]
    spin, g, occ, _ = m['states'][label]
    open_shell = spin > 0 or (occ is not None and any(isinstance(x, tuple) and x[0] != x[1]
                                                        for x in occ.values()))
    mol = gto.M(atom=m['geom'](*geo), basis='cc-pvdz', symmetry=m['group'], charge=m['charge'],
                spin=2 if open_shell else 0, verbose=0)
    mf = (scf.ROHF if open_shell else scf.RHF)(mol)
    if occ is not None:
        mf.irrep_nelec = occ
    z = mol.intor('int1e_r')[2]
    h0 = mf.get_hcore()
    mf.get_hcore = lambda *a: h0 + F * z
    mf.max_cycle = 200
    mf.run(conv_tol=1e-12)
    if not mf.converged:
        mf = mf.newton().run(conv_tol=1e-12)
    orbsym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff))
    return mol, mf, orbsym, z


def axis_sign(mol):
    '''+1 if the second atom (or the H centroid of AH2) lies at larger z than atom 0'''
    xyz = mol.atom_coords()
    return 1. if xyz[1:, 2].mean() > xyz[0, 2] else -1.


def so(x):
    n = x.shape[0]
    y = numpy.zeros((2 * n, 2 * n))
    y[:n, :n] = y[n:, n:] = x
    return y


def energies(name, label, geo, F, mc0=None, unrelaxed=False, ref='fci'):
    m = st_gap.MOL[name]
    nfz, (ncas_el, ncas) = m['nfz'], m['nact']
    mol, mf, orbsym, z = scf_field(name, label, geo, F)
    spin, wfnsym = st_gap.target(name, label, mol, mf, orbsym)
    nel = st_gap.nelec(ncas_el, spin)
    ts = spin / 2.
    res = {'SCF': mf.e_tot}
    ne = mol.nelectron - 2 * nfz
    if ref == 'fci':
        fc = mcscf.CASCI(mf, mol.nao - nfz, st_gap.nelec(ne, spin))
        fc.fcisolver.wfnsym = wfnsym
        fc.fcisolver.spin = spin
        fc.fcisolver.conv_tol = 1e-12
        fc.fcisolver.max_cycle = 300
        res['FCI'] = fc.kernel()[0]
        if unrelaxed:
            res['z_FCI'] = numpy.einsum('pq,pq->', fc.make_rdm1(), z)
    cas = mcscf.CASCI(mf, ncas, nel)
    C = mcscf.sort_mo_by_irrep(cas, mf.mo_coeff, m['cas_irrep'], m['core_irrep'])
    cas.fcisolver.wfnsym = wfnsym
    cas.fcisolver.spin = spin
    cas.fcisolver.conv_tol = 1e-13
    cas.kernel(C)
    res['CASCI'] = cas.e_tot
    dm = cas.fcisolver.make_rdm1(cas.ci, ncas, nel)
    osym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    osa = osym[nfz:nfz + ncas]
    occ, U = sym_eigh(dm, osa)
    C = C.copy()
    C[:, nfz:nfz + ncas] = C[:, nfz:nfz + ncas].dot(U)
    asp = ActiveSpace(ncas, nel, osa, wfnsym)
    df = Downfold(mol, C, nfz, ncas, ncas_el)
    df.frozen = nfz
    df.h = df.h + F * so(C.T.dot(z).dot(C))
    e2, vec2, _ = asp.solve(*build_exact(df, occ, s=1., keep3=False)[:3], None, target_s=ts)
    res['eOBDF2'] = e2
    c, h, v, w3 = build3(df, occ, 1., singles1=True, singles2=True, keep3=True)
    na = df.occupations(occ)[df.act]
    dc, dh, dv = bare3(w3, na)
    e3, vec3, _ = asp.solve(c - dc, h - dh, v - dv, None, target_s=ts)
    res['eOBDF3'] = e3
    w = w3 if 3 in asp.a else None
    res['eOBDF3+<W3>'] = e3 + vec3.dot(asp.operator(dc, dh, dv, w)).dot(vec3)
    if unrelaxed:
        # transformed dipole operator (electronic part, +z per electron), active projection
        n = df.occupations(occ)
        act = df.act
        ix1, ix2 = numpy.ix_(act, act), numpy.ix_(act, act, act, act)
        X = normal_order(0., so(C.T.dot(z).dot(C)), 0. * df.v, n)
        X = (X[0], X[1], None)
        H = normal_order(df.enuc, df.h, df.v, n)
        A1 = doubles(df, n, 1., H, True)[0]
        A3 = df._A3

        def transformed(A):
            xa = comm(X, A, n)
            p2 = comm_proj(xa, A, n, act)
            x2 = 0. if xa[2] is None else xa[2][ix2]
            return bare(X[0] + xa[0] + .5 * p2[0], X[1][ix1] + xa[1][ix1] + .5 * p2[1],
                        x2 + .5 * p2[2], na)

        zero2 = numpy.zeros((len(act),) * 4)
        zb = bare(X[0], X[1][ix1], zero2, na)
        res['z_bare2'] = vec2.dot(asp.operator(*zb, None)).dot(vec2)
        res['z_bare3'] = vec3.dot(asp.operator(*zb, None)).dot(vec3)
        res['z_eOBDF2'] = vec2.dot(asp.operator(*transformed(A1), None)).dot(vec2)
        res['z_eOBDF3'] = vec3.dot(asp.operator(*transformed(A3), None)).dot(vec3)
        res['z_CASCI'] = numpy.einsum('pq,pq->', cas.make_rdm1(), z)
    mc = mcscf.CASSCF(mf, ncas, nel)
    mc.fcisolver.wfnsym = wfnsym
    mc.fcisolver.spin = spin
    mc.conv_tol = 1e-11
    mc.conv_tol_grad = 1e-6
    mc.max_cycle_macro = 200
    if mc0 is not None:
        # guess from another geometry or field: Loewdin-orthonormalise in the current metric
        S = mol.intor('int1e_ovlp')
        w, V = numpy.linalg.eigh(mc0.T.dot(S).dot(mc0))
        mc0 = mc0.dot(V / numpy.sqrt(w)).dot(V.T)
    mc.kernel(mc0 if mc0 is not None else mcscf.sort_mo_by_irrep(mc, mf.mo_coeff, m['cas_irrep'],
                                                                     m['core_irrep']))
    res['CASSCF'] = mc.e_tot
    nv = mrpt.NEVPT(mc)
    nv.frozen = nfz
    res['NEVPT2'] = mc.e_tot + nv.kernel()
    if unrelaxed:
        res['z_CASSCF'] = numpy.einsum('pq,pq->', mc.make_rdm1(), z)
    nuc = numpy.dot(mol.atom_charges(), mol.atom_coords()[:, 2])
    return res, mc.mo_coeff, nuc, axis_sign(mol)


def dipole(name, label, geo, F=5e-4, ref='fci', guess=None):
    e0, mo0, nuc, sg = energies(name, label, geo, 0., mc0=guess, unrelaxed=True, ref=ref)
    ep = energies(name, label, geo, F, mo0, ref=ref)[0]
    em = energies(name, label, geo, -F, mo0, ref=ref)[0]
    out = {'mol': name, 'state': label, 'geom': list(geo), 'F': F, 'E0': e0, 'Ep': ep, 'Em': em}
    for k in ep:
        out[k] = sg * (-(ep[k] - em[k]) / (2 * F) + nuc)
    for k in [k for k in e0 if k.startswith('z_')]:
        out['unrel_' + k[2:]] = sg * (-e0[k] + nuc)
    return out, mo0


if __name__ == '__main__':
    name, label = sys.argv[1], sys.argv[2]
    geos = [tuple(float(y) for y in x.split(':')) for x in sys.argv[3].split(',')]
    F = float(sys.argv[5]) if len(sys.argv) > 5 else 5e-4
    res, guess = [], None
    for g in geos:
        d, guess = dipole(name, label, g, F, guess=guess)   # CASSCF continuation along the curve
        res.append(d)
        print('%s %s %s  ' % (name, label, g) + '  '.join(
            '%s %.4f' % (k, d[k]) for k in d if isinstance(d[k], float) and k not in ('F',)), flush=True)
        json.dump(res, open(sys.argv[4], 'w'), indent=1)
