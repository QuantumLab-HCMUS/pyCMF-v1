"""Compare determinant-space selection rules for sparse ADAPT on H_OBDF.
   python compare_spaces.py SYSTEM   (h2o6 | n2_8_eq | n2_8_str | n2_12_eq)  -> out/cmp_SYSTEM.jsonl
For every rule and threshold: ADAPT energy error vs the exact ground state of H_OBDF, |V| (determinants
allowed), ndet(psi), operators, time, and E_CI(V) (H diagonalised in the final V: quality of the space
itself, independent of the ADAPT ansatz)."""

import json
import os
import sys
import time
import numpy as np
from pyscf import gto, scf, fci
import pycmf
from pycmf.qcsolver import adapt as sv
from pycmf.qcsolver.mapping import obdf_integrals
from pycmf.qcsolver.sparse_adapt.adapt import SparseADAPT, SpaceADAPT, active_mp2_t2, ci_in_space

SYS = {
    'h2o6': ('O 0 0 0; H 0 -1.2 0.9; H 0 1.2 0.9', '6-31g', 6, 6),
    'n2_8_eq': ('N 0 0 0; N 0 0 1.1', 'cc-pvdz', 8, 10),
    'n2_8_str': ('N 0 0 0; N 0 0 1.6', 'cc-pvdz', 8, 10),
    'n2_12_eq': ('N 0 0 0; N 0 0 1.1', 'cc-pvdz', 12, 10),
}
name = sys.argv[1]
atom, basis, ncas, nel = SYS[name]
here = os.path.dirname(os.path.abspath(__file__))
outf = os.path.join(here, 'out', f'cmp_{name}.jsonl')
done = set()
if os.path.exists(outf):
    done = {(r['rule'], r['thr']) for r in map(json.loads, open(outf))}
mol = gto.M(atom=atom, basis=basis, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-11)
mp = pycmf.OBMP2(mf, verbose=0)
mp.max_cycle = 300
mp.kernel()
ham = pycmf.OBDF(mp, ncas=ncas, nelecas=nel)
ham.verbose = 0
h1, h2, ec, nelec = obdf_integrals(ham)
s = fci.direct_spin1.FCI()
s.conv_tol = 1e-11
e_fci, civ = s.kernel(h1, h2, ncas, nelec)
e_ex = e_fci + ec
nsig = {t: int((np.abs(civ) >= t).sum()) for t in (1e-2, 1e-3, 1e-4)}
print(f'{name}: exact {e_ex:.10f}; FCI dim {civ.size}; |c| >= 1e-2/1e-3/1e-4: {nsig}', flush=True)
fops = sv.singlet_gsd_pool(ncas)
t2_ob = sv.t2_operator(sv.obmp2_active_t2(ham), nelec[0])
t2_mp = sv.t2_operator(active_mp2_t2(h1, h2, nelec[0]), nelec[0])

RUNS = (
    [('coef', t) for t in (1e-3, 1e-4, 1e-6)]
    + [('t2_obmp2', t) for t in (1e-2, 1e-3, 1e-4)]
    + [('t2_actmp2', t) for t in (1e-2, 1e-3, 1e-4)]
    + [('hb', t) for t in (1e-2, 3e-3, 1e-3)]
    + [('pt2', t) for t in (1e-5, 1e-6, 1e-7)]
    + [('proj', t) for t in (1e-2, 1e-3, 1e-4)]
    + [('t2hb', t) for t in (1e-3, 3e-4, 1e-4)]
)
SKIP = set(os.environ.get('SKIP', '').split(','))
if ncas >= 12:
    SKIP.add(
        'coef'
    )  # unprojected sparse ADAPT needs H psi on the whole connected space per energy: hours at 12o
for rule, thr in RUNS:
    if (rule, thr) in done or rule in SKIP:
        continue
    t0 = time.time()
    if rule == 'coef':
        a = SparseADAPT(h1, h2, ec, ncas, nelec, fops, trunc=thr)
    else:
        a = SpaceADAPT(h1, h2, ec, ncas, nelec, fops)
        if rule == 't2_obmp2':
            a.set_space('t2', ('t2', 'proj'), t2_fop=t2_ob, eta=thr)
        elif rule == 't2_actmp2':
            a.set_space('t2', ('t2', 'proj'), t2_fop=t2_mp, eta=thr)
        elif rule == 'hb':
            a.set_space('hf', ('hb',), eps_hb=thr)
        elif rule == 'pt2':
            a.set_space('hf', ('pt2',), eps_pt2=thr)
        elif (
            rule == 't2hb'
        ):  # T2 for even excitations + heat-bath (eps = 3 eta) for the odd ones T2 cannot reach
            a.set_space('t2', ('t2', 'proj', 'hb'), t2_fop=t2_ob, eta=thr, eps_hb=3 * thr)
        elif rule == 'proj':
            a.set_space('hf', ('proj',), eta=thr)
    e = a.kernel(max_ops=100, gtol=1e-4, verbose=False)
    dt = time.time() - t0
    V = getattr(a, 'V', None)
    r = dict(
        rule=rule,
        thr=thr,
        err_mha=1e3 * (e - e_ex),
        nops=len(a.ops),
        ndet_psi=int(len(a.k)),
        nV=None if V is None else int(len(V)),
        V_hist=getattr(a, 'V_hist', None),
        time_s=dt,
        t_grow=getattr(a, 't_grow', None),
        n_fev=a.stats['n_fev'],
    )
    if V is not None:
        r['ci_V_err_mha'] = 1e3 * (ci_in_space(V, h1, h2, ncas, nelec, ec) - e_ex)
    else:
        r['ci_V_err_mha'] = 1e3 * (ci_in_space(np.sort(a.k), h1, h2, ncas, nelec, ec) - e_ex)
    print(
        f'{rule:10s} thr {thr:7.0e}  err {r["err_mha"]:9.4f} mHa  |V| {str(r["nV"]):>7s}  '
        f'ndet {r["ndet_psi"]:7d}  '
        f'ops {r["nops"]:3d}  CI(V) err {r["ci_V_err_mha"]:9.4f}  {dt:7.1f}s',
        flush=True,
    )
    with open(outf, 'a') as f:
        f.write(json.dumps(dict(r, system=name, nsig=nsig, fci_dim=int(civ.size))) + '\n')
