"""Sparse ADAPT (FastADAPT) beyond FCI: N2/cc-pVDZ in the full orbital space, bare Hamiltonian, against
DMRG reference energies computed in the group with block2 (SU2, D2h orbital symmetry):
  n2_ae  : R = 1.0977 A, all electrons (14e, 28o, FCI dim 1.4e12); DMRG M=1000 (SU2, D2h)
  n2_fc  : R = 1.905 A, N 1s frozen (10e, 26o, FCI dim 4.4e10); DMRG M=1500,
           RHF irrep_nelec Ag 6, B1u 4, B2u 2, B3u 2
DMRG energies are unextrapolated (upper bounds).  The space rule is T2 (MP2 amplitudes of H in the RHF
orbitals) + heat-bath; operator screen from t_V; local optimisation.
   python beyond_fci.py SYSTEM ETA FRAC NLOCAL NADD MAXOPS [POOL]  -> out/bfci_SYSTEM_eta..json"""

import json
import os
import sys
import time
import resource
import numpy as np
from pyscf import gto, scf, mcscf, ao2mo
from pycmf.qcsolver import adapt as sv
from pycmf.qcsolver.sparse_adapt.adapt import FastADAPT, active_mp2_t2

name, eta, frac, nlocal, nadd, maxops = (
    sys.argv[1],
    float(sys.argv[2]),
    float(sys.argv[3]),
    int(sys.argv[4]),
    int(sys.argv[5]),
    int(sys.argv[6]),
)
poolname = sys.argv[7] if len(sys.argv) > 7 else 'SD'
DMRG = {'n2_ae': -109.2805890786393, 'n2_fc': -108.99479566360192}  # Eh, unextrapolated M=1000 / M=1500
if name == 'n2_ae':
    R, ncore, irrep = 1.0977, 0, None
    ref = DMRG[name]
elif name == 'n2_fc':
    R, ncore, irrep = 1.905, 2, {'Ag': 6, 'B1u': 4, 'B2u': 2, 'B3u': 2}
    ref = DMRG[name]
mol = gto.M(atom='N 0 0 0; N 0 0 %.4f' % R, basis='cc-pvdz', symmetry='d2h', verbose=0)
mf = scf.RHF(mol)
if irrep:
    mf.irrep_nelec = irrep
mf.run(conv_tol=1e-11)
norb = mol.nao - ncore
if os.environ.get('NORB'):  # memory/time scaling runs: first NORB orbitals only
    norb = int(os.environ['NORB'])
nel = mol.nelectron - 2 * ncore
mc = mcscf.CASCI(mf, norb, nel)
h1, ecore = mc.get_h1eff()
h2 = ao2mo.restore(1, mc.get_h2eff(), norb)
nelec = (nel // 2, nel // 2)
occ = mf.mo_occ[ncore : ncore + norb]
perm = np.argsort(-occ, kind='stable')  # occupied first (irrep_nelec RHF may be non-aufbau)
h1, h2 = h1[np.ix_(perm, perm)], h2[np.ix_(perm, perm, perm, perm)]
assert np.all(occ[perm][: nelec[0]] == 2)
here = os.path.dirname(os.path.abspath(__file__))
tag = f'bfci_{name}_n{norb}_eta{eta:g}_f{frac:g}_l{nlocal}_a{nadd}_{poolname}'
out = dict(
    system=name,
    R=R,
    norb=norb,
    nelec=nel,
    e_hf=float(mf.e_tot),
    e_ref=ref,
    eta=eta,
    frac=frac,
    nlocal=nlocal,
    nadd=nadd,
    pool=poolname,
)


def rss():
    cur = int(open('/proc/self/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**20
    return f'rss {cur:.0f} MB, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB'


mem = {}
t0 = time.time()
print('integrals', rss(), flush=True)
fops = sv.singlet_sd_pool(norb, nelec[0]) if poolname == 'SD' else sv.singlet_gsd_pool(norb)
print(f'pool {len(fops)} ops {time.time() - t0:.0f}s', rss(), flush=True)
t2 = sv.t2_operator(active_mp2_t2(h1, h2, nelec[0]), nelec[0])
a = FastADAPT(h1, h2, ecore, norb, nelec, fops)
print(f'pool terms {time.time() - t0:.0f}s', rss(), flush=True)
out['V0'] = a.set_space('t2', ('t2', 'proj', 'hb'), t2_fop=t2, eta=eta, eps_hb=3 * eta)
print(f'space |V0| {out["V0"]} |t_V| {len(a.tV[0])} {time.time() - t0:.0f}s', rss(), flush=True)
if frac < 1:
    a.set_screen_V(frac=frac, sweep=10)
    print(f'screen {time.time() - t0:.0f}s', rss(), flush=True)
out['npool'], out['t_setup'] = len(fops), time.time() - t0
print(
    f'{name}: {nel}e/{norb}o, HF {mf.e_tot:.8f}, DMRG ref {ref:.8f}; '
    f'pool {poolname} {len(fops)}, |V0| {out["V0"]}, '
    f'setup {out["t_setup"]:.0f}s',
    flush=True,
)


def log(s):
    print(s + '  ' + rss(), flush=True)
    out['e_adapt'] = a.trace[-1][1] if a.trace else None


e = a.kernel(max_ops=maxops, gtol=1e-4, verbose=True, log=log, nlocal=nlocal, full_every=10, nadd=nadd)
out.update(
    e_adapt=e,
    err_vs_dmrg_mha=1e3 * (e - ref),
    corr_recovered=(e - mf.e_tot) / (ref - mf.e_tot),
    nops=len(a.ops),
    nV=int(len(a.V)),
    ndet=int(len(a.k)),
    converged=bool(a.converged),
    trace=a.trace,
    n_grad=a.stats['n_grad'],
    n_fev=a.stats['n_fev'],
    time_s=time.time() - t0,
    maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
)
json.dump(out, open(os.path.join(here, 'out', tag + '.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'trace'}), flush=True)
