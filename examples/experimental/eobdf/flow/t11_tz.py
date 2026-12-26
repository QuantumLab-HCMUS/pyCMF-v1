'''H6 chain, eOBDF3 vs active-space size where the external space stays large (cc-pVTZ: 84 orbitals).
Active = valence (IAO span, canonical) + AO-projected correlating orbitals of every H inside the
external space (t8_corr.orbitals; geometry independent):
  v (6,6) | s +2s (6,12) | sz +2s,2pz (6,18) | sp +2s,2p (6,30) = first correlating shell of H
  (cc-pVTZ H: 1s | 2s2p | 3s3p3d), leaving 54 external orbitals.
Paper protocol on each space: RHF orbitals, gamma from bare CASCI, NOs, eOBDF3 s = 1 with singles,
built by sadf.build3 (spin adapted; = oodf.build3 to 1e-12, test_sadf2.log); exact integrals.
Solvers: FCI for ncas <= 12 (direct_spin0 bare, direct_nosym H_eff, lowest singlet); DMRG (block2
SU2 singlet, general two-body integrals) for ncas >= 18, with a reverse-schedule extrapolation.
NEVPT2 on the valence CASCI for comparison (its 4-RDM is out of reach beyond (6,12)).
Reference: t11_shci.py (cc-pVTZ), FCI (cc-pVDZ).
    python t11_tz.py out.json basis R1,R2,... variants [M]
    python t11_tz.py check        (cc-pVDZ R=2.0: sadf + DMRG vs t8_corr.json = oodf + FCI)'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import ao2mo, fci, lib, mcscf, mrpt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sadf  # noqa: E402
import t8_corr  # noqa: E402
from dmrg_eff import solve as dmrg  # noqa: E402
from hchain import chain, spaces  # noqa: E402

warnings.simplefilter('ignore')
THR = int(os.environ.get('OMP_NUM_THREADS', 1))
lib.num_threads(THR)
N = 6
NEL = (N // 2, N // 2)
FCI_MAX = 12
t8_corr.SHELL.update(sp=('2s', '2px', '2py', '2pz'))


def solve(h1, g2, ecore, ncas, bare, M):
    '''Lowest singlet: energy, spin-summed 1-RDM, DMRG info (None for FCI).'''
    if ncas <= FCI_MAX:
        if bare:
            e, ci = t8_corr.fci_solve(h1, g2, ncas, ecore)
            return e, fci.direct_spin0.make_rdm1(ci, ncas, NEL), None
        return sadf.fci_singlet(ecore, h1, g2, ncas, N)[0], None, None
    e, dm, info = dmrg(h1, g2, ecore, ncas, N, numpy.zeros(ncas, int), M=M, n_threads=THR,
                       tag='t11_%s_%d' % ('b' if bare else 'h', ncas),
                       reverse=(int(.75 * M), M // 2), lowmem=True)
    return e, dm, info


def run_variant(mol, hf, sp, var, M):
    t0 = time.time()
    C, ncas = t8_corr.orbitals(mol, sp, var)
    cas = mcscf.CASCI(hf, ncas, N)
    h1, ecore = cas.get_h1eff(C)
    g2 = ao2mo.restore(1, cas.get_h2eff(C), ncas)
    eb, dm, ib = solve(h1, g2, ecore, ncas, True, M)
    w, u = numpy.linalg.eigh(dm)
    w, u = w[::-1], u[:, ::-1]
    Cn = C.copy()
    Cn[:, :ncas] = C[:, :ncas].dot(u)
    t1 = time.time()
    c, h1e, g2e = sadf.build3(mol, Cn, 0, ncas, w)
    t_build = time.time() - t1
    ed, _, ih = solve(h1e, g2e, c, ncas, False, M)
    res = {'ncas': ncas, 'bare': float(eb), 'eOBDF3': float(ed), 'n': w.tolist(),
           't_build': t_build, 't': time.time() - t0}
    if ib is not None:
        res['dmrg_bare'], res['dmrg_heff'] = ib, ih
    if var == 'v':
        cas.fcisolver = fci.direct_spin0.FCISolver(mol)
        cas.fcisolver.conv_tol, cas.fcisolver.max_cycle = 1e-11, 500
        cas.kernel(C)
        assert abs(cas.e_tot - eb) < 1e-7, (cas.e_tot, eb)
        res['NEVPT2'] = float(cas.e_tot + mrpt.NEVPT(cas).kernel())
    return res


def check(M=1000):
    '''cc-pVDZ R=2.0, (6,18): DMRG path (FCI_MAX lowered) against the oodf + FCI numbers of t8.'''
    global FCI_MAX
    t8 = {x['R']: x for x in json.load(open('t8_corr.json'))}[2.0]
    mol, hf = chain(N, 2.0, 'cc-pvdz')
    sp = spaces(mol, hf)
    for var, fmax in (('s', 12), ('sz', 12), ('s', 6)):
        FCI_MAX = fmax
        r = run_variant(mol, hf, sp, var, M)
        print('check %-2s (6,%d) %s: bare %+.2e eOBDF3 %+.2e Eh vs t8  build %.1fs total %.0fs' % (
            var, r['ncas'], 'FCI' if r['ncas'] <= fmax else 'DMRG M=%d' % M,
            r['bare'] - t8[var]['bare'], r['eOBDF3'] - t8[var]['eOBDF3'], r['t_build'], r['t']),
            flush=True)
    FCI_MAX = 12


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
        sys.exit()
    out_path, basis = sys.argv[1], sys.argv[2]
    Rs = [float(x) for x in sys.argv[3].split(',')]
    variants = sys.argv[4].split(',')
    M = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
    out = {(x['basis'], x['R']): x for x in json.load(open(out_path))} \
        if os.path.exists(out_path) else {}
    for R in Rs:
        todo = [v for v in variants if v not in out.get((basis, R), {})]
        if not todo:
            continue
        mol, hf = chain(N, R, basis)
        sp = spaces(mol, hf)
        res = out.setdefault((basis, R), {'basis': basis, 'R': R, 'nmo': mol.nao, 'RHF': hf.e_tot})
        for var in todo:                          # saved after every variant (restartable)
            res[var] = run_variant(mol, hf, sp, var, M)
            r = res[var]
            print('%s R=%.2f %s(6,%d) bare %.8f eOBDF3 %.8f build %.1fs %.0fs%s' % (
                basis, R, var, r['ncas'], r['bare'], r['eOBDF3'], r['t_build'], r['t'],
                '  NEVPT2 %.8f' % r['NEVPT2'] if 'NEVPT2' in r else ''), flush=True)
            json.dump(sorted(out.values(), key=lambda x: (x['basis'], x['R'])),
                      open(out_path, 'w'), indent=1)
