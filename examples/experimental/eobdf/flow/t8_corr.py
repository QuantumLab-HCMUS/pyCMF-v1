'''H6/cc-pVDZ: eOBDF3 with correlating orbitals in the active space (the N2 CAS(10,20) lesson).
Active = valence (IAO span, canonical) + AO-projected correlating orbitals of every H, taken inside
the external space: 2s (radial) and/or 2p_z (along the chain); the rest (2p_x, 2p_y span) external.
Definition is geometry-independent (no selection by occupation), so the PES stays smooth.
Paper protocol on each space: RHF orbitals, gamma from bare CASCI, NOs, oodf.build3, FCI on H_eff.
    python t8_corr.py out.json R1,R2,... variants        (variants e.g. v,s,z,sz)'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import fci, lib, mcscf
from pyscf.fci import spin_op

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmrg_eff import spinfree  # noqa: E402
from hchain import chain, spaces, units  # noqa: E402
from obdf2 import Downfold  # noqa: E402
from oodf import build3  # noqa: E402
from t7_dz import fci_table  # noqa: E402

warnings.simplefilter('ignore')
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
N = 6
SHELL = {'s': ('2s',), 'z': ('2pz',), 'sz': ('2s', '2pz'), 'v': ()}


def lowdin(X, S):
    w, v = numpy.linalg.eigh(X.T.dot(S).dot(X))
    assert w.min() > 1e-6, w.min()
    return X.dot(v / numpy.sqrt(w)).dot(v.T)


def fock_diag(C, F):
    e, v = numpy.linalg.eigh(C.T.dot(F).dot(C))
    return C.dot(v)


def orbitals(mol, sp, variant):
    C, frags, occ0, kinds = units(sp, 2, 'canon')
    Cval, Cext, S, F = C[:, :N], sp['Cext'], sp['S'], sp['F']
    labs = mol.ao_labels()
    idx = [i for i, lab in enumerate(labs) if lab.split()[2] in SHELL[variant]]
    if not idx:
        return C, N
    assert len(idx) == N * len(SHELL[variant]), (variant, len(idx))
    P = Cext.dot(Cext.T).dot(S)                     # projector onto the external space
    Ccor = fock_diag(lowdin(P[:, idx], S), F)
    R = Cext - Ccor.dot(Ccor.T.dot(S).dot(Cext))    # complement inside the external space
    w, v = numpy.linalg.eigh(R.T.dot(S).dot(R))
    keep = w > 1e-6
    assert keep.sum() == Cext.shape[1] - len(idx), keep.sum()
    Crest = fock_diag(R.dot(v[:, keep] / numpy.sqrt(w[keep])), F)
    Cn = numpy.hstack([Cval, Ccor, Crest])
    assert abs(Cn.T.dot(S).dot(Cn) - numpy.eye(Cn.shape[1])).max() < 1e-8
    return Cn, N + len(idx)


def fci_solve(h1, g2, ncas, ecore, nosym=False):
    '''nosym: H_eff, whose g lacks the (pr|qs) = (rp|qs) symmetry that direct_spin0/1 assume.'''
    cis = fci.direct_nosym.FCISolver() if nosym else fci.direct_spin0.FCISolver()
    cis.conv_tol, cis.max_cycle, cis.nroots = 1e-11, 500, 3
    e, c = cis.kernel(h1, g2, ncas, (N // 2, N // 2), ecore=ecore)
    assert numpy.all(cis.converged), 'FCI on H_eff not converged'
    for ek, ck in zip(e, c):                        # lowest singlet
        if abs(spin_op.spin_square0(ck, ncas, (N // 2, N // 2))[0]) < 1e-4:
            return ek, ck
    raise RuntimeError('no singlet among 3 roots')


def run(R, efci, variants):
    mol, hf = chain(N, R, 'cc-pvdz')
    sp = spaces(mol, hf)
    res = {'R': R, 'FCI': efci}
    for var in variants:
        t0 = time.time()
        C, ncas = orbitals(mol, sp, var)
        cas = mcscf.CASCI(hf, ncas, N)
        h1, ecore = cas.get_h1eff(C)
        g2 = cas.get_h2eff(C)
        eb, ci = fci_solve(h1, g2, ncas, ecore)
        dm = fci.direct_spin0.make_rdm1(ci, ncas, (N // 2, N // 2))
        w, u = numpy.linalg.eigh(dm)
        w, u = w[::-1], u[:, ::-1]
        Cn = C.copy()
        Cn[:, :ncas] = C[:, :ncas].dot(u)
        df = Downfold(mol, Cn, 0, ncas, N)
        c, h, v, _ = build3(df, w, 1., singles1=True, singles2=True)
        c0, h1e, g2e, err = spinfree(c, h, v, ncas)
        assert err < 1e-8, err
        ed = fci_solve(h1e, g2e, ncas, c0, nosym=True)[0]
        res[var] = {'ncas': ncas, 'bare': float(eb), 'eOBDF3': float(ed), 'n': w.tolist(),
                    't': time.time() - t0}
    return res


if __name__ == '__main__':
    out_path = sys.argv[1]
    Rs = [float(x) for x in sys.argv[2].split(',')]
    variants = sys.argv[3].split(',')
    ref = fci_table()
    out = json.load(open(out_path)) if os.path.exists(out_path) else []
    done = {x['R'] for x in out}
    for R in Rs:
        if R in done:
            continue
        res = run(R, ref[round(R, 4)], variants)
        f = res['FCI']
        print('R=%.2f ' % R + ' | '.join('%s(6,%d) bare %.2f eOBDF3 %.2f %.0fs' % (
            k, res[k]['ncas'], (res[k]['bare'] - f) * 1e3, (res[k]['eOBDF3'] - f) * 1e3, res[k]['t'])
            for k in variants), flush=True)
        out.append(res)
        out.sort(key=lambda x: x['R'])
        json.dump(out, open(out_path, 'w'), indent=1)
