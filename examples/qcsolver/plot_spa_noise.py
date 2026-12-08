#!/usr/bin/env python
'''
Figures from the JSON written by spa_obdf_noise.py.

    python plot_spa_noise.py spa_h4.json                 # -> spa_h4.png
    python plot_spa_noise.py spa_h2o.json --out h2o.pdf

Panels: (a) potential energy curves; (b) signed errors relative to full FCI
(symlog scale: linear between -1 and 1 mHa, logarithmic outside);
(c) errors of the ansatz relative to OBDF-FCI (same Hamiltonian);
(d) noise-induced errors E(noisy) - E(ideal) at the ideal optimum for the pair
and Jordan-Wigner circuits.
'''

import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# colour per method, fixed order
C = dict(fci='#1f1f1f', casscf='#2a78d6', obdf='#6b6b6b', spano='#e34948',
         spaoo='#008a17', doci='#8a5cd8', raw='#d97706', readout='#2a78d6', zne='#008a17')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    data = json.load(open(args.json))
    meta, pts = data['meta'], sorted(data['points'], key=lambda x: x['R'])
    R = np.array([x['R'] for x in pts])

    def col(f):
        return np.array([np.nan if f(x) is None else f(x) for x in pts], dtype=float)

    e_obdf = col(lambda x: x['e_obdf_fci'])
    e_fci = col(lambda x: x['e_fci'])
    have_fci = not np.isnan(e_fci).all()
    e_spaoo = col(lambda x: x['e_spaoo'])

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    kw = dict(lw=1.8, ms=5)

    a = ax[0, 0]
    if have_fci:
        a.plot(R, e_fci, '-', color=C['fci'], label='FCI (full)', **kw)
    a.plot(R, col(lambda x: x['e_casscf']), 'o-', color=C['casscf'], label='CASSCF', **kw)
    a.plot(R, e_obdf, '--', color=C['obdf'], label='OBDF-FCI (exact solver)', **kw)
    a.plot(R, e_spaoo, 'D-', color=C['spaoo'], label='OBDF + SPA-OO, ideal', **kw)
    for mode in ('raw', 'readout', 'zne'):
        a.plot(R, col(lambda x: x['noisy_fixed']['pair'][mode]), 's:', color=C[mode],
               label=f'OBDF + SPA-OO, noisy ({mode})', **kw)
    a.set_ylabel('E / Hartree')
    a.set_title('(a) Potential energy curves', loc='left', fontweight='bold')
    a.legend(fontsize=8)

    a = ax[0, 1]
    if have_fci:
        for key, lab, c, st in (('e_casscf', 'CASSCF', C['casscf'], 'o-'),
                                ('e_obdf_fci', 'OBDF-FCI', C['obdf'], '--'),
                                ('e_casci_no', 'bare CASCI, same orbitals', C['doci'], 'v-'),
                                ('e_spaoo', 'OBDF + SPA-OO, ideal', C['spaoo'], 'D-')):
            a.plot(R, 1e3 * (col(lambda x: x[key]) - e_fci), st, color=c, label=lab, **kw)
        a.plot(R, 1e3 * (col(lambda x: x['noisy_fixed']['pair']['zne']) - e_fci), 's:',
               color=C['zne'], label='OBDF + SPA-OO, noisy (zne)', **kw)
        a.set_yscale('symlog', linthresh=1.)
        a.set_ylabel('E - E(FCI) / mHa  (symlog, linear in [-1, 1])')
        for y in (-1.6, 0, 1.6):
            a.axhline(y, color='#999999', lw=.8, ls=':' if y else '-')
        a.legend(fontsize=8, loc='best', framealpha=.9)
    else:
        a.text(.5, .5, 'no FCI reference', ha='center', transform=a.transAxes)
    a.set_title('(b) Errors relative to full FCI', loc='left', fontweight='bold')

    a = ax[1, 0]
    for key, lab, c, st in (('e_spa_no', 'SPA, natural orbitals', C['spano'], 'o-'),
                            ('e_doci_oo', 'DOCI, optimised orbitals', C['doci'], ':'),
                            ('e_spaoo', 'SPA-OO', C['spaoo'], 'D-')):
        a.plot(R, 1e3 * (col(lambda x: x[key]) - e_obdf), st, color=c, label=lab, **kw)
    a.set_yscale('symlog', linthresh=.01)
    a.set_ylim(bottom=-.005)
    a.set_ylabel('E - E(OBDF-FCI) / mHa  (symlog)')
    a.axhline(1.6, color='#999999', lw=.8, ls=':')
    a.set_title('(c) Ansatz error (same OBDF Hamiltonian, ideal)', loc='left', fontweight='bold')
    a.legend(fontsize=8)

    a = ax[1, 1]
    for enc, st in (('pair', 's-'), ('jw', '^--')):
        for mode in ('raw', 'readout', 'zne'):
            nq = pts[0]['resources'][enc]['nqubits']
            cx = pts[0]['resources'][enc]['ncx']
            a.plot(R, 1e3 * np.abs(col(lambda x: x['noisy_fixed'][enc][mode]) - e_spaoo), st,
                   color=C[mode], label=f'{enc} ({nq} q, {cx} CNOT), {mode}', **kw)
    a.set_yscale('log')
    a.set_ylabel('|E(noisy) - E(ideal)| / mHa')
    a.set_title('(d) Noise-induced error at the ideal optimum', loc='left', fontweight='bold')
    a.legend(fontsize=8, ncol=2, loc='best', framealpha=.9)

    for a in ax.flat:
        a.set_xlabel(meta['coordinate'])
        a.grid(True, color='#e6e6e6', lw=.6, which='both')
    nz = meta['noise']
    fig.suptitle('%s/%s, CAS(%de,%do); noise: p1q=%g, p2q=%g, T1=%s, readout=%g/%g, shots=%s'
                 % (meta['system'].upper(), meta['basis'], meta['nelecas'], meta['ncas'],
                    nz['p_dep_1q'], nz['p_dep_2q'], nz['T1'], nz['p_meas_1_given_0'],
                    nz['p_meas_0_given_1'], meta['shots']), x=.01, ha='left')
    out = args.out or args.json.rsplit('.', 1)[0] + '.png'
    fig.savefig(out, dpi=150)
    print('saved', out)


if __name__ == '__main__':
    main()
