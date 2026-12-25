#!/usr/bin/env python
'''
SPA in localized natural orbitals (LNO) vs SPA with orbital optimisation (SPA-OO),
with and without device noise, on OBDF and bare active-space Hamiltonians.

For every bond length:

  1. RHF, full FCI (small systems), CASSCF, OBMP2;
  2. OBDF Hamiltonian on OBMP2 natural orbitals and the bare (undressed)
     Hamiltonian in the same orbitals; their exact active-space energies;
  3. ideal device, both Hamiltonians: SPA in fixed orbitals (NO, LNO),
     SPA-OO started at the LNOs and at the NOs, SPA-OO from 12 starts
     (reference), DOCI.  The pairs (i, a) are chosen classically in the
     starting orbitals: lowest SPA energy over all assignments;
  4. noisy device (OBDF Hamiltonian, pair encoding, readout mitigation during
     the optimisation): angles only in the LNOs ('lno'), SPA-OO started at the
     LNOs ('oo'), angles only in the best orbitals of the classical (ideal)
     SPA-OO ('ocl'), with exact probabilities and, with --shots, with finite
     sampling.  For each
     solution: energy measured on the device (readout, zne), ideal energy of
     the same parameters, number of circuit executions.  Finite-shot runs are
     repeated with --repeats sampling seeds (mean and spread).

Usage:
    python spa_lno_oo.py h4                          # -> lno_h4.json
    python spa_lno_oo.py h2o --shots 10000           # adds the finite-shot runs
    python spa_lno_oo.py n2 --points 1.1 1.5 --nproc 2
    python spa_lno_oo.py h6 --no-multistart          # skip the 12-start reference

Systems: h4, h6 (linear chains), lih, hf, beh2, h2o, n2 (see spa_obdf_noise.py).
Energies in Hartree.
'''

import os

# small matrices: one BLAS/OpenMP thread per process is fastest (set before numpy)
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from spa_obdf_noise import SYSTEMS, geometry, casscf_energy, fci_energy, parse_noise  # noqa: E402


def best_oo(res):
    '''Lowest ideal SPA-OO result of one Hamiltonian (from LNO or 12 starts).'''
    return min((res[k] for k in ('oo', 'oo_multistart') if k in res), key=lambda x: x['e'])


def _spa(h, u0, *, oo, n_starts=1, noise=None, mode='readout', shots=None, max_cycle=100,
         seed=7, pairing='best'):
    '''Run SPA / SPA-OO on integrals h = (h1, h2, e_core, nelec); summary dict.
    The pairs are chosen classically in the starting orbitals (lowest SPA energy).'''
    from pycmf.qcsolver import spa
    m = spa.SPAOO(*h)
    m.verbose = 0
    m.pairing = pairing
    m.orbital_opt = oo
    m.n_starts = n_starts
    m.noise_params = noise
    m.mode = mode
    m.shots = shots
    m.max_cycle = max_cycle
    m.seed = seed
    t0 = time.time()
    e = float(m.kernel(u0=u0))
    out = dict(e=e, ncircuits=int(m.ncircuits), cycles=len(m.history),
               converged=bool(m.converged), time=time.time() - t0,
               pairs=[list(p) for p in m.pairs], theta=m.theta.tolist(), doci=m.doci(),
               u=m.u.tolist())
    if noise is not None:
        out['e_ideal'] = float(m.energy())                       # same parameters, no noise
        out['e_readout'] = float(m.energy(noise_params=noise, mode='readout', shots=shots))
        out['e_zne'] = float(m.energy(noise_params=noise, mode='zne', shots=shots))
    return out, m


def run_point(args):
    system, r, opts = args
    from pyscf import gto, scf, lib
    import pycmf
    from pycmf.qcsolver import spa
    from pycmf.qcsolver.mapping import obdf_integrals
    lib.num_threads(1)
    cfg = SYSTEMS[system]
    noise = opts['noise']
    t0 = time.time()
    out = dict(system=system, R=r)

    mol = gto.M(atom=geometry(system, r), basis=cfg['basis'], symmetry=cfg['symmetry'],
                verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    out['e_hf'] = float(mf.e_tot)
    use_fci = cfg.get('fci', True) and not opts['no_fci']
    out['e_fci'] = fci_energy(mf) if use_fci else None
    out['e_casscf'], out['casscf_converged'] = casscf_energy(mf, cfg)

    mp = pycmf.OBMP2(mf)
    mp.conv_tol = 1e-9
    mp.max_cycle = 300
    mp.verbose = 0
    mp.kernel()
    out['e_obmp2'] = float(mp.e_tot)
    out['obmp2_converged'] = bool(mp.converged)

    obdf = spa.obdf_active_space(mp, cfg['ncas'], cfg['nelecas'], irreps=cfg['irreps'])
    out['active'] = obdf.active_info
    ham = dict(obdf=obdf_integrals(obdf), bare=spa.bare_integrals(obdf))
    out['e_obdf_fci'] = float(obdf.kernel())
    out['e_casci_bare'] = float(spa.SPAOO(*ham['bare']).e_exact())
    u = {kind: spa.pair_orbitals(obdf, kind) for kind in ('no', 'lno')}

    # ideal device, both Hamiltonians
    out['ideal'] = {}
    for key, h in ham.items():
        res = {}
        res['no'], _ = _spa(h, u['no'], oo=False)
        res['lno'], _ = _spa(h, u['lno'], oo=False)
        res['oo'], _ = _spa(h, u['lno'], oo=True)
        res['oo_no'], _ = _spa(h, u['no'], oo=True)
        if not opts['no_multistart']:
            res['oo_multistart'], _ = _spa(h, None, oo=True, n_starts=opts['n_starts'])
        out['ideal'][key] = res
    # best orbitals of one Hamiltonian, evaluated with the other
    for a, b in (('bare', 'obdf'), ('obdf', 'bare')):
        ua = np.array(best_oo(out['ideal'][a])['u'])
        out[f'e_oo_{a}_in_{b}'] = _spa(ham[b], ua, oo=False)[0]['e']
    u['ocl'] = np.array(best_oo(out['ideal']['obdf'])['u'])

    # circuit resources
    m = spa.SPAOO(*ham['obdf'])
    m.pairs = out['ideal']['obdf']['lno']['pairs']
    out['resources'] = {enc: spa.circuit_resources(m.circuit(enc)) for enc in ('pair', 'jw')}

    # noisy device, OBDF Hamiltonian, pair encoding; one run per sampling seed
    out['noisy'] = {}
    settings = [('exact', None, [7])]
    if opts['shots']:
        settings.append(('shots', opts['shots'], list(range(1, opts['repeats'] + 1))))
    for name, shots, seeds in settings:
        mc = opts['max_cycle_shots'] if shots else 100
        out['noisy'][name] = {
            'lno': [_spa(ham['obdf'], u['lno'], oo=False, noise=noise, shots=shots,
                         seed=s)[0] for s in seeds],
            'oo': [_spa(ham['obdf'], u['lno'], oo=True, noise=noise, shots=shots,
                        max_cycle=mc, seed=s)[0] for s in seeds],
            'ocl': [_spa(ham['obdf'], u['ocl'], oo=False, noise=noise, shots=shots,
                         seed=s)[0] for s in seeds]}
    out['time'] = time.time() - t0
    print('%s R = %.3f done in %.0f s' % (system, r, out['time']), flush=True)
    return out


def summary(results):
    def mha(x):
        return 1e3 * x
    print('\nIdeal device, OBDF Hamiltonian: ansatz error E - E(OBDF-FCI) / mHa')
    print('%6s %9s %9s %9s %9s %9s %9s' % ('R', 'SPA(NO)', 'SPA(LNO)', 'OO(NO)', 'OO(LNO)',
                                          'OO(12)', 'DOCI(OO)'))
    for x in results:
        i, ref = x['ideal']['obdf'], x['e_obdf_fci']
        ms = i.get('oo_multistart', {}).get('e')
        print('%6.2f %9.2f %9.2f %9.2f %9.2f %9s %9.2f' % (
            x['R'], mha(i['no']['e'] - ref), mha(i['lno']['e'] - ref),
            mha(i['oo_no']['e'] - ref), mha(i['oo']['e'] - ref),
            '-' if ms is None else '%.2f' % mha(ms - ref), mha(best_oo(i)['doci'] - ref)))
    print('\nOBDF shift E(OBDF) - E(bare), same ansatz / mHa')
    print('%6s %9s %9s %9s' % ('R', 'LNO', 'OO', 'exact'))
    for x in results:
        o, b = x['ideal']['obdf'], x['ideal']['bare']
        print('%6.2f %9.2f %9.2f %9.2f' % (
            x['R'], mha(o['lno']['e'] - b['lno']['e']), mha(best_oo(o)['e'] - best_oo(b)['e']),
            mha(x['e_obdf_fci'] - x['e_casci_bare'])))
    for name in results[0]['noisy']:
        print(f'\nNoisy device ({name}): errors vs the best ideal SPA-OO / mHa (mean +- std '
              'over runs); circuit executions per run')
        print('%6s %4s %15s %15s %15s %9s %6s' % ('R', '', 'ideal@x', 'readout', 'zne',
                                                  'ncirc', 'conv'))
        for x in results:
            ref = best_oo(x['ideal']['obdf'])['e']
            for k in ('lno', 'oo', 'ocl'):
                runs = x['noisy'][name][k]

                def ms(key):
                    v = mha(np.array([r[key] for r in runs]) - ref)
                    return '%7.2f +- %5.2f' % (v.mean(), v.std())
                print('%6.2f %4s %15s %15s %15s %9d %3d/%-2d' % (
                    x['R'], k, ms('e_ideal'), ms('e_readout'), ms('e_zne'),
                    np.mean([r['ncircuits'] for r in runs]),
                    sum(r['converged'] for r in runs), len(runs)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('system', choices=sorted(SYSTEMS))
    ap.add_argument('--points', type=float, nargs='+', help='bond lengths (Angstrom)')
    ap.add_argument('--noise', nargs='*', metavar='KEY=VALUE',
                    help='override DEFAULT_NOISE entries, e.g. p_dep_2q=0.005')
    ap.add_argument('--shots', type=int, default=None,
                    help='also run the noisy optimisations with this many shots per circuit')
    ap.add_argument('--repeats', type=int, default=5,
                    help='independent sampling seeds for the finite-shot runs')
    ap.add_argument('--max-cycle-shots', type=int, default=20,
                    help='SPA-OO macro iterations with shots (it cannot reach conv_tol)')
    ap.add_argument('--nproc', type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument('--out', default=None, help='JSON file (default lno_<system>.json)')
    ap.add_argument('--no-fci', action='store_true', help='skip the full FCI reference')
    ap.add_argument('--no-multistart', action='store_true',
                    help='skip the 12-start SPA-OO reference')
    ap.add_argument('--n-starts', type=int, default=12)
    args = ap.parse_args()

    from pycmf.qcsolver.noise import DEFAULT_NOISE
    cfg = SYSTEMS[args.system]
    noise = dict(DEFAULT_NOISE)
    noise.update(parse_noise(args.noise or []))
    opts = dict(noise=noise, shots=args.shots, max_cycle_shots=args.max_cycle_shots,
                repeats=args.repeats,
                no_fci=args.no_fci, no_multistart=args.no_multistart, n_starts=args.n_starts)
    points = args.points or cfg['points']
    jobs = [(args.system, r, opts) for r in points]
    if args.nproc > 1 and len(jobs) > 1:
        from multiprocessing import Pool
        with Pool(min(args.nproc, len(jobs))) as pool:
            results = pool.map(run_point, jobs)
    else:
        results = [run_point(j) for j in jobs]
    results.sort(key=lambda x: x['R'])
    meta = dict(system=args.system, basis=cfg['basis'], ncas=cfg['ncas'],
                nelecas=cfg['nelecas'], irreps=cfg['irreps'], coordinate=cfg['coordinate'],
                noise=noise, shots=args.shots, max_cycle_shots=args.max_cycle_shots,
                repeats=args.repeats, python=sys.version.split()[0],
                command=' '.join(['python'] + sys.argv))
    out = args.out or f'lno_{args.system}.json'
    with open(out, 'w') as f:
        json.dump(dict(meta=meta, points=results), f, indent=1)
    summary(results)
    print('\nsaved', out)


if __name__ == '__main__':
    main()
