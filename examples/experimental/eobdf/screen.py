'''Screening of eOBDF variants on small systems (cc-pVDZ, frozen core, s = 1, published one-shot protocol:
RHF/ROHF orbitals, gamma from CASCI, active natural orbitals).
    python screen.py SETS VARIANTS out.json
SETS (comma list): st (CH2, NH2+, NH, OH+ states), hf, n2, f2 (subsets of the published curves);
a set may restrict its points, e.g. n2:1.0679/1.7463.
VARIANTS (comma list):
  pub    eOBDF2, eOBDF3, eOBDF3+<W3> as published (sanity check against the result files)
  unrel  the same effective Hamiltonians, energies with the CASCI vector (no relaxation of the active state)
  vact2  eOBDF2 + 1/2 P[[V_act, A1], A1] P: the all-active part of the third-order W term, i.e. the
         first-order correction of the Fock-type denominators towards Dyall-type ones, at second order
  ipea   eOBDF2 with IPEA-type active hole/particle energies (0.25 Eh and on-site U)
  spin   spin-resolved quasi-free ensemble: n_alpha, n_beta of the CASCI state (high-spin states only)
  sc3    gamma iterated to self-consistency with the eOBDF3 Hamiltonian (damped), then <W3>
  wact   eOBDF3 without the all-active V part of 1/2[[V,A],A] (wact0) and with it built from amplitudes
         with >= 2 external indices only (wactext), as in the SM analysis of N2
References and geometries from the published result files.'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import gto, lib, mcscf, scf, symm

import run3
import st_gap
from ncomm import bare, comm, comm_proj, einsum, normal_order
from obdf2 import Downfold, amplitudes, block_diag_part, rotate, semicanonical
from obdf3 import ActiveSpace, bare3, build_exact, sym_eigh
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(2)
D = os.path.dirname(os.path.abspath(__file__)) + '/'
S = 1.
PES = {'hf': ('HFdz', ['hfdz_s1.0.json'], 'e', [0.917, 1.5, 2.0, 2.5, 3.0, 4.0]),
       'n2': ('N2fc', ['n2fc_k3_s1.0.json', 'n2fc_k3_s1.0b.json', 'n2fc_k3_s1.0_long.json'], 'eDF3',
              [1.0679, 1.4288, 1.7463, 1.905, 2.4, 3.2]),
       'f2': ('F2fc', ['f2_s1.0.json'], 'e', [1.2, 1.412, 1.6, 2.0, 2.4, 3.0])}
ST = ['CH2', 'NH2+', 'NH', 'OH+']


# ------------------------------------------------------------------ setups
def ctx_pes(name, r):
    sd = run3.SYS[name]
    mol = gto.M(atom=sd['geom'] % r, basis=sd['basis'], verbose=0, symmetry=sd.get('symm', True))
    hf = scf.RHF(mol)
    hf.irrep_nelec = sd.get('irrep_nelec', {})
    hf.run(conv_tol=1e-11)
    C, n0, osa = run3.orbitals(hf, None, 'rhf', sd)
    nel = (sd['nel'] // 2,) * 2
    core_e = [numpy.dot(C[:, k], hf.get_fock().dot(C[:, k])) for k in range(sd['ncore'])]

    def make_df():
        df = Downfold(mol, C, sd['ncore'], sd['ncas'], sd['nel'])
        if sd.get('nfrozen'):
            df.frozen_idx = numpy.argsort(core_e)[:sd['nfrozen']]
        return df
    na = n0 / 2
    return dict(make_df=make_df, asp=ActiveSpace(sd['ncas'], nel, osa, 0), n0=n0, osa=osa, ts=0.,
                nab=(na, na))


def ctx_st(name, label, geo):
    m = st_gap.MOL[name]
    nfz, (ncas_el, ncas) = m['nfz'], m['nact']
    mol, mf, scf_sym = st_gap.scf_state(name, label, geo)
    spin, wfnsym = st_gap.target(name, label, mol, mf, scf_sym)
    nel = st_gap.nelec(ncas_el, spin)
    cas = mcscf.CASCI(mf, ncas, nel)
    C = st_gap.active_orbitals(m, cas, mf)
    cas.fcisolver.wfnsym, cas.fcisolver.spin, cas.fcisolver.conv_tol = wfnsym, spin, 1e-12
    cas.kernel(C)
    dma, dmb = cas.fcisolver.make_rdm1s(cas.ci, ncas, nel)
    osym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    osa = osym[nfz:nfz + ncas]
    occ, U = sym_eigh(dma + dmb, osa)
    C = C.copy()
    C[:, nfz:nfz + ncas] = C[:, nfz:nfz + ncas].dot(U)

    def make_df():
        df = Downfold(mol, C, nfz, ncas, ncas_el)
        df.frozen = nfz
        return df
    nab = (numpy.diag(U.T.dot(dma).dot(U)), numpy.diag(U.T.dot(dmb).dot(U)))
    return dict(make_df=make_df, asp=ActiveSpace(ncas, nel, osa, wfnsym), n0=occ, osa=osa, ts=spin / 2.,
                nab=nab, ecas=cas.e_tot)


# ------------------------------------------------------------------ building blocks
def amps1(df, n, s, singles=True):
    '''first-order amplitudes and F0 exactly as obdf3.build_exact (ipea = 0)'''
    H = normal_order(df.enuc, df.h, df.v, n)
    fz = getattr(df, 'frozen_idx', None)
    if fz is None:
        fz = numpy.arange(getattr(df, 'frozen', 0))
    corr_core = df.core[~numpy.isin(df.core % df.nmo, fz)]
    hole = numpy.concatenate([corr_core, df.act])
    part = numpy.concatenate([df.act, df.vir])
    f, nmo = H[1], df.nmo
    blocks = [df.core, df.act, df.vir]
    blocks = [b[b < nmo] for b in blocks] + [b[b >= nmo] for b in blocks]
    blocks = [b for b in blocks if len(b)]
    U, eps = semicanonical(f, blocks)
    fs = U.T.dot(f).dot(U)
    vs = einsum('pqrs,pP,qQ,rR,sS->PQRS', df.v, U, U, U, U)
    A = rotate(amplitudes(fs, vs, eps, hole, part, df.act, s=s, singles=singles), U)
    return H, A, (0., block_diag_part(f, blocks), None)


def heff2(df, nact, s, wvact=0.):
    '''eOBDF2 (= build_exact keep3=False) plus wvact * 1/2 P[[V_act, A], A] P'''
    n = df.occupations(nact)
    H, A, F0 = amps1(df, n, s)
    act = df.act
    ix1, ix2 = numpy.ix_(act, act), numpy.ix_(act, act, act, act)
    c1, c2 = comm_proj(H, A, n, act), comm_proj(comm(F0, A, n), A, n, act)
    e0, f1, v2 = H[0] + c1[0] + .5 * c2[0], H[1][ix1] + c1[1] + .5 * c2[1], H[2][ix2] + c1[2] + .5 * c2[2]
    if wvact:
        va = numpy.zeros_like(H[2])
        va[ix2] = H[2][ix2]
        p = comm_proj(comm((0., 0. * H[1], va), A, n), A, n, act)
        e0, f1, v2 = e0 + .5 * wvact * p[0], f1 + .5 * wvact * p[1], v2 + .5 * wvact * p[2]
    return bare(e0, f1, v2, n[act])


def heff3(df, nact):
    '''eOBDF3 as published: (c, h, v) without the three-body part, and its bare pieces (dc, dh, dv, w3)'''
    c, h, v, w3 = build3(df, nact, S, singles1=True, singles2=True, keep3=True)
    dc, dh, dv = bare3(w3, df.occupations(nact)[df.act])
    return (c - dc, h - dh, v - dv), (dc, dh, dv, w3)


def expect(asp, op, vec):
    return vec.dot(asp.operator(*op)).dot(vec)


def w3exp(asp, w, vec):
    dc, dh, dv, w3 = w
    return expect(asp, (dc, dh, dv, w3 if 3 in asp.a else None), vec)


def casci_vec(df, asp, nact, ts):
    n = df.occupations(nact)
    H = normal_order(df.enuc, df.h, df.v, n)
    act = df.act
    cb = bare(H[0], H[1][numpy.ix_(act, act)], H[2][numpy.ix_(act, act, act, act)], n[act])
    e, vec, _ = asp.solve(*cb, None, target_s=ts)
    return e, vec


# ------------------------------------------------------------------ variants
def v_pub_unrel(x, want):
    df, asp, n0, ts = x['make_df'](), x['asp'], x['n0'], x['ts']
    r = {}
    h2 = heff2(df, n0, S)
    h3, w = heff3(df, n0)
    e2, vec2, _ = asp.solve(*h2, None, target_s=ts)
    e3, vec3, _ = asp.solve(*h3, None, target_s=ts)
    if 'pub' in want:
        r.update({'eOBDF2': e2, 'eOBDF3': e3, 'eOBDF3+<W3>': e3 + w3exp(asp, w, vec3)})
    if 'unrel' in want:
        ecas, v0 = casci_vec(df, asp, n0, ts)
        u3 = expect(asp, h3 + (None,), v0)
        r.update({'CASCI': ecas, 'u-eOBDF2': expect(asp, h2 + (None,), v0), 'u-eOBDF3': u3,
                  'u-eOBDF3+<W3>': u3 + w3exp(asp, w, v0)})
    return r


def v_vact2(x):
    df, asp = x['make_df'](), x['asp']
    return {'eOBDF2+Vact': asp.solve(*heff2(df, x['n0'], S, 1.), None, target_s=x['ts'])[0]}


def v_ipea(x):
    r = {}
    for ip, key in ((.25, 'eOBDF2-ipea0.25'), ('U', 'eOBDF2-ipeaU')):
        df = x['make_df']()
        r[key] = x['asp'].solve(*build_exact(df, x['n0'], s=S, keep3=False, ipea=ip)[:3], None,
                                target_s=x['ts'])[0]
    return r


def v_spin(x):
    if x['ts'] == 0:
        return {}
    df, asp, ts = x['make_df'](), x['asp'], x['ts']
    nsr = df.occupations(x['n0'])
    nsr[df.act] = numpy.concatenate(x['nab'])
    df.occupations = lambda nact, _n=nsr: _n.copy()
    e2 = asp.solve(*heff2(df, x['n0'], S), None, target_s=ts)[0]
    h3, w = heff3(df, x['n0'])
    e3, vec3, _ = asp.solve(*h3, None, target_s=ts)
    return {'sr-eOBDF2': e2, 'sr-eOBDF3': e3, 'sr-eOBDF3+<W3>': e3 + w3exp(asp, w, vec3)}


def v_sc3(x, maxiter=40, beta=.5, tol=1e-7):
    df, asp, ts, osa = x['make_df'](), x['asp'], x['ts'], x['osa']
    nact, e_old = x['n0'], None
    for it in range(maxiter):
        h3, w = heff3(df, nact)
        e3, vec, dm1 = asp.solve(*h3, None, target_s=ts)
        if e_old is not None and abs(e3 - e_old) < tol and abs(numpy.diag(dm1) - nact).max() < 1e-5:
            break
        g = (1 - beta) * numpy.diag(nact) + beta * dm1 if it else dm1
        occ, U = sym_eigh(g, osa)
        df._rotate_active(U)
        nact, e_old = occ, e3
    return {'sc-eOBDF3': e3, 'sc-eOBDF3+<W3>': e3 + w3exp(asp, w, vec), 'sc-iters': it,
            'sc-n': nact.tolist()}


def v_wact(x):
    r = {}
    for w, key in ((0., 'wact0'), ('ext', 'wactext')):
        df = x['make_df']()
        c, h, v, w3 = build3(df, x['n0'], S, singles1=True, singles2=True, keep3=True, wact=w)
        dc, dh, dv = bare3(w3, df.occupations(x['n0'])[df.act])
        r[key + '-eOBDF3'] = x['asp'].solve(c - dc, h - dh, v - dv, None, target_s=x['ts'])[0]
    return r


def evaluate(x, variants):
    r = {}
    want = [v for v in ('pub', 'unrel') if v in variants]
    if want:
        r.update(v_pub_unrel(x, want))
    for v, fn in (('vact2', v_vact2), ('ipea', v_ipea), ('spin', v_spin), ('wact', v_wact), ('sc3', v_sc3)):
        if v in variants:
            t0 = time.time()
            r.update(fn(x))
            r['t_' + v] = time.time() - t0
    return r


# ------------------------------------------------------------------ driver
def points(spec):
    name, sel = (spec.split(':') + [None])[:2]
    if name == 'st':
        for mol in ST:
            for x in json.load(open(D + 'st_%s.json' % mol.replace('+', 'p'))):
                yield 'st', mol, x['state'], x
        return
    sys_, files, key, rs = PES[name]
    if sel:
        rs = [float(t) for t in sel.split('/')]
    pub = {round(x['R'], 4): x for f in files for x in json.load(open(D + f))}
    for r in rs:
        x = dict(pub[round(r, 4)])
        x['_pubkey'] = key
        yield name, sys_, r, x


def main(sets, variants, out):
    res = []
    for spec in sets:
        for kind, sys_, lab, pub in points(spec):
            t0 = time.time()
            x = ctx_st(sys_, lab, tuple(pub['geom'])) if kind == 'st' else ctx_pes(sys_, lab)
            r = {'set': kind, 'sys': sys_, 'point': lab, 'ref': pub['ref'], 'spin': int(2 * x['ts'])}
            r.update(evaluate(x, variants))
            if kind == 'st':
                r['pub'] = {k: pub[k] for k in ('eOBDF2', 'eOBDF3', 'eOBDF3+<W3>', 'CASCI')}
            else:
                r['pub'] = {'eOBDF3': pub[pub['_pubkey']]}
            r['t'] = time.time() - t0
            res.append(r)
            json.dump(res, open(out, 'w'), indent=1)
            errs = ' '.join('%s %.2f' % (k, (v - r['ref']) * 1e3) for k, v in r.items()
                            if isinstance(v, float) and ('OBDF' in k or k == 'CASCI'))
            chk = max((abs(r[k] - v) for k, v in r['pub'].items() if k in r), default=float('nan'))
            print('%s %s %s | %s | pub check %.1e | %.0fs' % (kind, sys_, lab, errs, chk, r['t']), flush=True)
    return res


if __name__ == '__main__':
    main(sys.argv[1].split(','), sys.argv[2].split(','), sys.argv[3])
