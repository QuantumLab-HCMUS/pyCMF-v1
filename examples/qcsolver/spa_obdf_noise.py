#!/usr/bin/env python
'''
OBDF + SPA-OO on a simulated quantum computer, without and with noise.

For every geometry of a dissociation curve:

  references   RHF, OBMP2, full FCI, CASSCF with the same active space
  Hamiltonian  OBDF on OBMP2 natural orbitals; its exact energy (OBDF-FCI) and
               the bare CASCI energy in the same orbitals (no dressing)
  ideal        SPA-OO in the pair encoding, DOCI in the optimised orbitals,
               plain SPA in the natural orbitals (no orbital optimisation)
  noisy        energies at the ideal optimum for the pair circuit (n qubits)
               and the Jordan-Wigner circuit (2n qubits), modes raw / readout /
               zne; VQE of the angles on the noisy device (readout mode);
               SPA-OO on the noisy device (pair encoding, readout mode)

Systems (6-31G): h4  linear H4, R(H-H), CAS(4e,4o)
                 h2o symmetric stretch of water, R(O-H), angle 104.5, CAS(4e,4o)
                 hf  H-F bond, R(H-F), CAS(2e,2o)

Usage:
    python spa_obdf_noise.py h4                         # default scan -> spa_h4.json
    python spa_obdf_noise.py h2o --points 0.96 1.5 2.2 --nproc 3
    python spa_obdf_noise.py hf --noise p_dep_2q=0.005 --out hf_p2q.json
    python spa_obdf_noise.py h4 --shots 10000 --out h4_shots.json
    python spa_obdf_noise.py h2o --skip-jw-vqe          # faster (no 8-qubit noisy VQE)
    python spa_obdf_noise.py h4 --points 1.25 --n-starts 30   # more starting orbitals

Energies are in Hartree.  Noise parameters not given take the defaults of
pycmf.qcsolver.noise.DEFAULT_NOISE.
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

SYSTEMS = {
    'h4': dict(basis='6-31g', symmetry=False, ncas=4, nelecas=4, irreps=None,
               points=[0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0],
               coordinate='R(H-H) / Angstrom'),
    'h2o': dict(basis='6-31g', symmetry=True, ncas=4, nelecas=4,
                irreps={'A1': (1, 1), 'B2': (1, 1)},
                points=[0.8, 0.96, 1.2, 1.4, 1.6, 1.9, 2.2, 2.5],
                coordinate='R(O-H) / Angstrom'),
    'hf': dict(basis='6-31g', symmetry='C2v', ncas=2, nelecas=2, irreps={'A1': (1, 1)},
               points=[0.75, 0.92, 1.1, 1.3, 1.6, 1.9, 2.2, 2.5],
               coordinate='R(H-F) / Angstrom'),
    'lih': dict(basis='6-31g', symmetry='C2v', ncas=2, nelecas=2, irreps={'A1': (1, 1)},
                points=[1.2, 1.6, 2.0, 2.5, 3.0, 3.5, 4.0],
                coordinate='R(Li-H) / Angstrom'),
    'beh2': dict(basis='6-31g', symmetry='D2h', ncas=4, nelecas=4,
                 irreps={'Ag': (1, 1), 'B1u': (1, 1)},
                 points=[1.0, 1.33, 1.6, 2.0, 2.5, 3.0, 3.5],
                 coordinate='R(Be-H), symmetric stretch / Angstrom'),
    'h6': dict(basis='6-31g', symmetry=False, ncas=6, nelecas=6, irreps=None,
               points=[0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
               coordinate='R(H-H) / Angstrom'),
    'n2': dict(basis='6-31g', symmetry='D2h', ncas=6, nelecas=6, fci=False,
               irreps={'Ag': (1, 0), 'B2u': (1, 0), 'B3u': (1, 0),
                       'B2g': (0, 1), 'B3g': (0, 1), 'B1u': (0, 1)},
               points=[0.95, 1.1, 1.3, 1.5, 1.75, 2.0, 2.4],
               coordinate='R(N-N) / Angstrom'),
}


def geometry(system, r):
    if system == 'h4':
        return [('H', (0., 0., i * r)) for i in range(4)]
    if system == 'h2o':
        half = np.deg2rad(104.5) / 2
        return [('O', (0., 0., 0.)),
                ('H', (0., r * np.sin(half), r * np.cos(half))),
                ('H', (0., -r * np.sin(half), r * np.cos(half)))]
    if system == 'hf':
        return [('H', (0., 0., 0.)), ('F', (0., 0., r))]
    if system == 'lih':
        return [('Li', (0., 0., 0.)), ('H', (0., 0., r))]
    if system == 'beh2':
        return [('Be', (0., 0., 0.)), ('H', (0., 0., r)), ('H', (0., 0., -r))]
    if system == 'h6':
        return [('H', (0., 0., i * r)) for i in range(6)]
    if system == 'n2':
        return [('N', (0., 0., 0.)), ('N', (0., 0., r))]
    raise ValueError(system)


def casscf_energy(mf, cfg):
    '''CASSCF with the active space chosen like the OBDF one (canonical RHF orbitals).'''
    from pyscf import mcscf, symm
    from pycmf.qcsolver import spa
    mol = mf.mol
    nocc = mol.nelectron // 2
    nocc_act = cfg['nelecas'] // 2
    nvir_act = cfg['ncas'] - nocc_act
    if mol.symmetry:
        lab = list(symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, mf.mo_coeff))
    else:
        lab = [None] * mf.mo_coeff.shape[1]
    e = mf.mo_energy
    io, iv = spa.select_active(-e[:nocc], -e[nocc:], lab[:nocc], lab[nocc:],
                               nocc_act, nvir_act, cfg['irreps'])
    caslist = sorted([int(i) + 1 for i in io] + [int(nocc + a) + 1 for a in iv])
    mc = mcscf.CASSCF(mf, cfg['ncas'], cfg['nelecas'])
    mc.verbose = 0
    mc.conv_tol = 1e-10
    mc.max_cycle_macro = 200
    if mol.symmetry:
        mc.fcisolver.wfnsym = mol.irrep_name[0]   # totally symmetric (A1, Ag)
    mo = mc.sort_mo(caslist)
    e_cas = mc.kernel(mo)[0]
    return float(e_cas), bool(mc.converged)


def fci_energy(mf):
    from pyscf import fci
    solver = fci.FCI(mf)
    if mf.mol.symmetry:
        solver.wfnsym = mf.mol.irrep_name[0]
    solver = fci.addons.fix_spin_(solver, ss=0)
    solver.conv_tol = 1e-10
    return float(solver.kernel()[0])


def run_point(args):
    system, r, opts = args
    from pyscf import gto, scf, mcscf, lib
    import pycmf
    from pycmf.qcsolver import spa
    lib.num_threads(1)
    cfg = SYSTEMS[system]
    noise = opts['noise']
    shots = opts['shots']
    t0 = time.time()
    out = dict(system=system, R=r)

    mol = gto.M(atom=geometry(system, r), basis=cfg['basis'], symmetry=cfg['symmetry'],
                verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    out['e_hf'] = float(mf.e_tot)
    out['e_fci'] = None if opts['no_fci'] or not cfg.get('fci', True) else fci_energy(mf)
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
    out['e_obdf_fci'] = float(obdf.kernel())
    cas = mcscf.CASCI(mf, cfg['ncas'], cfg['nelecas'])
    cas.verbose = 0
    out['e_casci_no'] = float(cas.kernel(obdf.mp.mo_coeff)[0])   # bare H, same orbitals

    # ideal device
    mc = spa.SPAOO.from_obdf(obdf)
    mc.verbose = 0
    mc.n_starts = opts['n_starts']
    out['e_spaoo'] = float(mc.kernel())
    out['spaoo_converged'] = bool(mc.converged)
    out['pairs'] = [list(p) for p in mc.pairs]
    out['theta'] = mc.theta.tolist()
    out['e_doci_oo'] = mc.doci()
    m0 = spa.SPAOO.from_obdf(obdf)
    m0.verbose = 0
    m0.orbital_opt = False
    m0.pairs = mc.pairs
    out['e_spa_no'] = float(m0.kernel())
    out['resources'] = {enc: spa.circuit_resources(mc.circuit(enc)) for enc in ('pair', 'jw')}
    for enc in ('pair', 'jw'):
        out['resources'][enc]['nterms'] = len(mc.hamiltonian(enc))
        out['resources'][enc]['ngroups'] = len(mc.estimator(enc).groups)

    # noisy device at the ideal optimum
    out['noisy_fixed'] = {}
    for enc in ('pair', 'jw'):
        out['noisy_fixed'][enc] = {
            mode: mc.energy(encoding=enc, noise_params=noise, mode=mode, shots=shots)
            for mode in ('raw', 'readout', 'zne')}

    # noisy VQE of the angles in the optimised orbitals
    out['noisy_vqe'] = {}
    for enc in ('pair',) if opts['skip_jw_vqe'] else ('pair', 'jw'):
        e, th = mc.vqe(encoding=enc, noise_params=noise, mode='readout', shots=shots)
        e_true = mc.energy(theta=th, encoding='pair')
        out['noisy_vqe'][enc] = dict(e=e, theta=th.tolist(), e_ideal_at_theta=e_true)

    # SPA-OO on the noisy device (pair encoding, readout), started at the ideal optimum
    if not opts['skip_noisy_oo']:
        mn = spa.SPAOO.from_obdf(obdf)
        mn.verbose = 0
        mn.noise_params = noise
        mn.shots = shots
        mn.mode = 'readout'
        mn.pairs = mc.pairs
        mn.max_cycle = 30
        e = mn.kernel(u0=mc.u, theta0=mc.theta)
        check = spa.SPAOO(mn.h1, mn.h2, mn.e_core, mn.nelec)
        check.pairs = mn.pairs
        out['noisy_oo'] = dict(e=float(e), converged=bool(mn.converged),
                               cycles=len(mn.history),
                               e_ideal_at_solution=check.energy(theta=mn.theta))
    out['time'] = time.time() - t0
    print('done %s R=%.3f in %.0f s' % (system, r, out['time']), flush=True)
    return out


def parse_noise(items):
    noise = {}
    for item in items or []:
        key, val = item.split('=')
        noise[key] = None if val.lower() == 'none' else float(val)
    return noise


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('system', choices=sorted(SYSTEMS))
    ap.add_argument('--points', type=float, nargs='+', help='bond lengths (Angstrom)')
    ap.add_argument('--noise', nargs='*', metavar='KEY=VALUE',
                    help='overrides of DEFAULT_NOISE, e.g. p_dep_2q=0.005 T1=None')
    ap.add_argument('--shots', type=int, default=None,
                    help='shots per circuit (default: exact probabilities)')
    ap.add_argument('--nproc', type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument('--out', default=None, help='JSON file (default spa_<system>.json)')
    ap.add_argument('--no-fci', action='store_true', help='skip the full FCI reference')
    ap.add_argument('--skip-jw-vqe', action='store_true', help='no noisy VQE for the JW circuit')
    ap.add_argument('--skip-noisy-oo', action='store_true', help='no SPA-OO on the noisy device')
    ap.add_argument('--n-starts', type=int, default=12,
                    help='starting rotations of the ideal SPA-OO (identity + random)')
    args = ap.parse_args()

    from pycmf.qcsolver.noise import noise_parameters
    noise = parse_noise(args.noise)
    noise_parameters(noise)            # validate the keys before starting
    points = args.points or SYSTEMS[args.system]['points']
    opts = dict(noise=noise, shots=args.shots, no_fci=args.no_fci,
                skip_jw_vqe=args.skip_jw_vqe, skip_noisy_oo=args.skip_noisy_oo,
                n_starts=args.n_starts)
    jobs = [(args.system, r, opts) for r in points]
    if args.nproc > 1:
        from multiprocessing import Pool
        with Pool(args.nproc) as pool:
            results = pool.map(run_point, jobs)
    else:
        results = [run_point(j) for j in jobs]

    import pycmf
    meta = dict(system=args.system, coordinate=SYSTEMS[args.system]['coordinate'],
                basis=SYSTEMS[args.system]['basis'], ncas=SYSTEMS[args.system]['ncas'],
                nelecas=SYSTEMS[args.system]['nelecas'],
                noise=noise_parameters(noise), shots=args.shots, n_starts=args.n_starts,
                pycmf_version=getattr(pycmf, '__version__', None), command=' '.join(sys.argv))
    out = args.out or 'spa_%s.json' % args.system
    with open(out, 'w') as f:
        json.dump(dict(meta=meta, points=results), f, indent=1)

    print('\nErrors in mHa.  ansatz = E - E(OBDF-FCI); noisy = E(noisy) - E(SPA-OO ideal), pair circuit')
    print('%6s %10s %10s %10s %10s | %9s %9s %9s' % ('R', 'OBDF-FCI', 'CASSCF', 'SPA(NO)', 'SPA-OO',
                                                     'raw', 'readout', 'zne'))
    for x in results:
        ref = x['e_fci'] if x['e_fci'] is not None else x['e_obdf_fci']
        nf = x['noisy_fixed']['pair']
        print('%6.2f %10.2f %10.2f %10.2f %10.2f | %9.2f %9.2f %9.2f' % (
            x['R'], 1e3 * (x['e_obdf_fci'] - ref), 1e3 * (x['e_casscf'] - ref),
            1e3 * (x['e_spa_no'] - x['e_obdf_fci']), 1e3 * (x['e_spaoo'] - x['e_obdf_fci']),
            1e3 * (nf['raw'] - x['e_spaoo']), 1e3 * (nf['readout'] - x['e_spaoo']),
            1e3 * (nf['zne'] - x['e_spaoo'])))
    print('(OBDF-FCI and CASSCF columns relative to %s)' %
          ('full FCI' if results[0]['e_fci'] is not None else 'OBDF-FCI'))
    print('results written to', out)


if __name__ == '__main__':
    main()
