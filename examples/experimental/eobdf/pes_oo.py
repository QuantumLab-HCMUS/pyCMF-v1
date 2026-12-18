'''Orbital choices for eOBDF along the HF/cc-pVDZ dissociation curve (F 1s frozen, CAS(8,5), s = 1).
    python pes_oo.py R1,R2,... VARIANTS out.json
VARIANTS (comma list):
  rhf      published one-shot protocol: RHF orbitals, CASCI gamma, active natural orbitals (sanity check
           against hfdz_s1.0.json)
  cas      CASSCF orbitals (F 1s frozen) and CASSCF gamma, same protocol
  obmp2no  natural orbitals of the correlated (unrelaxed) OBMP2 1-RDM (F 1s frozen in OBMP2), taken in each
           irrep outside the RHF F 1s; CASCI gamma on them, same protocol
  sc       RHF orbitals, gamma iterated at the eOBDF2 level (control for qf/full)
  qf       OO-eOBDF2, quasi-free condition Fbar = 0 between the spaces (oo_full mode 'qf')
  full     OO-eOBDF2, full orbital gradient with the cumulant (oo_full mode 'full')
For sc/qf/full eOBDF2 is the doubles-only OB energy and eOBDF3 uses the final gamma, first-order singles
dropped for qf/full (replaced by the rotation), second-order singles kept (+s2) and dropped (-s2), as
st_oo.py.  The F 1s orbital is the RHF one in every variant, so the frozen-core FCI reference of
hfdz_s1.0.json applies.'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import fci, gto, lib, mcscf, scf, symm

import oo_full
import run3
import screen
import st_oo
from obdf2 import Downfold
from obdf3 import ActiveSpace, build_exact, sym_eigh

warnings.simplefilter('ignore')
lib.num_threads(2)
D = os.path.dirname(os.path.abspath(__file__))
SD = run3.SYS['HFdz']
NC, NA, NE = SD['ncore'], SD['ncas'], SD['nel']
REF = {x['R']: x for x in json.load(open(os.path.join(D, 'hfdz_s1.0.json')))}


def rhf(r):
    mol = gto.M(atom=SD['geom'] % r, basis=SD['basis'], verbose=0, symmetry=SD['symm'])
    mf = scf.RHF(mol)
    mf.irrep_nelec = SD['irrep_nelec']
    mf.run(conv_tol=1e-11)
    assert mf.converged
    return mol, mf


def solver(mol):
    s = fci.direct_spin0_symm.FCI(mol)
    s.wfnsym, s.conv_tol, s.max_cycle = 0, 1e-12, 400
    return s


def casci_nos(mf, C):
    '''[1s | active NOs of the singlet CASCI gamma | virtual], CASCI energy'''
    cas = mcscf.CASCI(mf, NA, NE)
    cas.fcisolver = solver(mf.mol)
    C = mcscf.sort_mo_by_irrep(cas, C, SD['cas_irrep'], SD['core_irrep'])
    cas.kernel(C)
    assert numpy.all(cas.fcisolver.converged), 'CASCI not converged'
    return active_nos(mf.mol, C, cas.fcisolver.make_rdm1(cas.ci, NA, NE)), cas.e_tot


def active_nos(mol, C, dm):
    osym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    occ, U = sym_eigh(dm, osym[NC:NC + NA])
    C = C.copy()
    C[:, NC:NC + NA] = C[:, NC:NC + NA].dot(U)
    return C, occ, osym


def obmp2_orbitals(mf):
    '''NOs of the OBMP2 correlated 1-RDM, symmetry adapted, orthogonal to the RHF F 1s; [1s | NOs by
    decreasing occupation]'''
    from pycmf.mol.obmp2 import OBMP2
    from pycmf.properties.rdm import make_rdm1_mo
    mol, S = mf.mol, mf.get_ovlp()
    mp = OBMP2(mf, frozen=1, max_cycle=400)
    mp.verbose = 0
    mp.kernel()
    c1s = mf.mo_coeff[:, :1]
    P = 2 * mp.mo_coeff.dot(make_rdm1_mo(mp, correlated=True)[0]).dot(mp.mo_coeff.T)
    SPS = S.dot(P).dot(S)
    cols, occs = [], []
    for so in mol.symm_orb:
        Y = so - c1s.dot(c1s.T.dot(S).dot(so))                  # outside the 1s (zero for other irreps)
        w, u = numpy.linalg.eigh(Y.T.dot(S).dot(Y))
        Y = Y.dot(u[:, w > 1e-8] / numpy.sqrt(w[w > 1e-8]))
        n, v = numpy.linalg.eigh(Y.T.dot(SPS).dot(Y))
        cols.append(Y.dot(v))
        occs.append(n)
    C, occ = numpy.hstack(cols), numpy.concatenate(occs)
    C = numpy.hstack([c1s, C[:, numpy.argsort(-occ)]])
    info = dict(E_OBMP2=float(mp.e_tot), conv=bool(mp.converged),
                no_occ=numpy.round(numpy.sort(occ)[::-1][:8], 5).tolist())
    return C, info


def one_shot(mol, C, occ, osym):
    df = Downfold(mol, C, NC, NA, NE)
    df.frozen = NC
    asp = ActiveSpace(NA, (NE // 2,) * 2, osym[NC:NC + NA], 0)
    e2 = asp.solve(*screen.heff2(df, occ, 1.), None, target_s=0.)[0]
    h3, w = screen.heff3(df, occ)
    e3, vec3, _ = asp.solve(*h3, None, target_s=0.)
    return {'eOBDF2': e2, 'eOBDF3': e3, 'eOBDF3+<W3>': e3 + screen.w3exp(asp, w, vec3)}


def run(r, variants):
    mol, mf = rhf(r)
    res = {'R': r, 'RHF': mf.e_tot, 'ref': REF[r]['ref'], 'NEVPT2': REF[r]['NEVPT2'],
           'pub': {'eOBDF3': REF[r]['e'], 'eOBDF3+<W3>': REF[r]['e+w3']}}
    for v in variants:
        t0 = time.time()
        if v in ('rhf', 'obmp2no'):
            x = {}
            C = mf.mo_coeff
            if v == 'obmp2no':
                C, x = obmp2_orbitals(mf)
            (C, occ, osym), x['CASCI'] = casci_nos(mf, C)
            x.update(one_shot(mol, C, occ, osym))
        elif v == 'cas':
            mc = mcscf.CASSCF(mf, NA, NE)
            mc.fcisolver = solver(mol)
            mc.frozen = NC
            mc.conv_tol, mc.max_cycle_macro, mc.verbose = 1e-10, 200, 0
            mc.kernel(mcscf.sort_mo_by_irrep(mc, mf.mo_coeff, SD['cas_irrep'], SD['core_irrep']))
            assert mc.converged, 'CASSCF not converged'
            C, occ, osym = active_nos(mol, mc.mo_coeff, mc.fcisolver.make_rdm1(mc.ci, NA, NE))
            x = {'CASSCF': mc.e_tot, 'dC1s': float(abs(abs(C[:, 0].dot(mf.get_ovlp()).dot(mf.mo_coeff[:, 0]))
                                                         - 1))}
            x.update(one_shot(mol, C, occ, osym))
        else:
            mode = {'sc': 'none', 'qf': 'qf', 'full': 'full'}[v]
            (C, occ, osym), ecas = casci_nos(mf, mf.mo_coeff)
            df = Downfold(mol, C, NC, NA, NE)
            df.frozen = NC
            asp = ActiveSpace(NA, (NE // 2,) * 2, osym[NC:NC + NA], 0)
            e2, nact, it, grad, conv = oo_full.optimise(
                df, asp, occ, osym, s=1., mode=mode, target_s=0.,
                log=(lambda s: print(s, flush=True)) if mode != 'none' else None)
            x = {'CASCI': ecas, 'eOBDF2': e2, 'iters': it, 'grad': float(grad), 'conv': bool(conv)}
            if mode == 'none':
                x['eOBDF2+s'] = asp.solve(*build_exact(df, nact, s=1., keep3=False)[:3], None, target_s=0.)[0]
                x['eOBDF3'], x['eOBDF3+<W3>'] = st_oo.edf3(df, asp, nact, 0., True, True)
            else:
                x['eOBDF3+s2'], x['eOBDF3+<W3>+s2'] = st_oo.edf3(df, asp, nact, 0., False, True)
                x['eOBDF3-s2'], x['eOBDF3+<W3>-s2'] = st_oo.edf3(df, asp, nact, 0., False, False)
        x['n'] = [round(float(t), 5) for t in (occ if v not in ('sc', 'qf', 'full') else nact)]
        x['t'] = time.time() - t0
        res[v] = x
        err = '  '.join('%s %+.2f' % (k, (e - res['ref']) * 1e3) for k, e in x.items()
                        if k.startswith('eOBDF') or k in ('CASCI', 'CASSCF', 'E_OBMP2'))
        print('R %.3f %-8s %s  n %s  %.0f s' % (r, v, err, x['n'], x['t']), flush=True)
    return res


if __name__ == '__main__':
    rs = [float(t) for t in sys.argv[1].split(',')]
    variants, path = sys.argv[2].split(','), sys.argv[3]
    out = json.load(open(path)) if os.path.exists(path) else []
    done = {x['R'] for x in out}
    for r in rs:
        if r in done:
            continue
        out.append(run(r, variants))
        json.dump(out, open(path, 'w'), indent=1)
