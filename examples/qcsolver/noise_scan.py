#!/usr/bin/env python
'''
Energy error as a function of the noise strength at one geometry.

All error rates of DEFAULT_NOISE are multiplied by a scale factor s
(depolarising and readout probabilities x s, T1 and T2 / s; s = 0 is a
noiseless device).  For each s the SPA-OO state of the ideal optimum is
evaluated with the pair and Jordan-Wigner circuits in the raw, readout and
zne modes.

    python noise_scan.py h2o 1.4                       # -> scan_h2o_1.40.json, .png
    python noise_scan.py h4 1.5 --scales 0 0.1 0.3 1 3
'''

import os

# small matrices: one BLAS/OpenMP thread per process is fastest (set before numpy)
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from spa_obdf_noise import SYSTEMS, geometry  # noqa: E402


def scaled_noise(s):
    from pycmf.qcsolver.noise import DEFAULT_NOISE
    if s == 0:
        return dict(p_dep_1q=0., p_dep_2q=0., T1=None, p_meas_1_given_0=0., p_meas_0_given_1=0.)
    return dict(p_dep_1q=DEFAULT_NOISE['p_dep_1q'] * s, p_dep_2q=DEFAULT_NOISE['p_dep_2q'] * s,
                T1=DEFAULT_NOISE['T1'] / s, T2=DEFAULT_NOISE['T2'] / s,
                p_meas_1_given_0=DEFAULT_NOISE['p_meas_1_given_0'] * s,
                p_meas_0_given_1=DEFAULT_NOISE['p_meas_0_given_1'] * s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('system', choices=sorted(SYSTEMS))
    ap.add_argument('R', type=float)
    ap.add_argument('--scales', type=float, nargs='+', default=[0, .1, .25, .5, 1, 2])
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    from pyscf import gto, scf
    import pycmf
    from pycmf.qcsolver import spa
    cfg = SYSTEMS[args.system]
    mol = gto.M(atom=geometry(args.system, args.R), basis=cfg['basis'],
                symmetry=cfg['symmetry'], verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    mp = pycmf.OBMP2(mf)
    mp.conv_tol = 1e-9
    mp.max_cycle = 300
    mp.verbose = 0
    mp.kernel()
    obdf = spa.obdf_active_space(mp, cfg['ncas'], cfg['nelecas'], irreps=cfg['irreps'])
    mc = spa.SPAOO.from_obdf(obdf)
    mc.verbose = 0
    e_ideal = mc.kernel()
    rows = []
    for s in args.scales:
        nz = scaled_noise(s)
        row = dict(scale=s, noise=nz)
        for enc in ('pair', 'jw'):
            row[enc] = {m: mc.energy(encoding=enc, noise_params=nz, mode=m) - e_ideal
                        for m in ('raw', 'readout', 'zne')}
        rows.append(row)
        print('s = %5.2f  ' % s + '  '.join(
            '%s/%s %+8.2f' % (enc, m, 1e3 * row[enc][m])
            for enc in ('pair', 'jw') for m in ('raw', 'readout', 'zne')), flush=True)
    stem = args.out or 'scan_%s_%.2f' % (args.system, args.R)
    json.dump(dict(system=args.system, R=args.R, e_spaoo_ideal=e_ideal,
                   e_obdf_fci=mc.e_exact(), rows=rows), open(stem + '.json', 'w'), indent=1)

    colors = dict(raw='#d97706', readout='#2a78d6', zne='#008a17')
    fig, a = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    s = np.array([r['scale'] for r in rows])
    keep = s > 0
    for enc, st in (('pair', 's-'), ('jw', '^--')):
        for m in ('raw', 'readout', 'zne'):
            err = np.array([abs(r[enc][m]) for r in rows]) * 1e3
            a.plot(s[keep], err[keep], st, color=colors[m], label=f'{enc}, {m}')
    a.set_xscale('log')
    a.set_yscale('log')
    a.axhline(1.6, color='#999999', lw=.8, ls=':')
    a.set_xlabel('noise scale s (1 = DEFAULT_NOISE)')
    a.set_ylabel('|E(noisy) - E(ideal)| / mHa')
    a.set_title('%s, R = %.2f A' % (args.system.upper(), args.R), loc='left')
    a.grid(True, color='#e6e6e6', which='both')
    a.legend(fontsize=8, ncol=2)
    fig.savefig(stem + '.png', dpi=150)
    print('saved', stem + '.json', stem + '.png')


if __name__ == '__main__':
    main()
