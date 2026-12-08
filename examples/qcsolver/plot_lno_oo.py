#!/usr/bin/env python
'''
Figures from the JSON written by spa_lno_oo.py.

    python plot_lno_oo.py lno_h4.json                 # -> lno_h4.png
    python plot_lno_oo.py lno_n2.json --out n2.pdf

Panels: (a) errors relative to full FCI (potential energy curves when no FCI);
(b) ansatz errors relative to OBDF-FCI on an ideal device; (c) energy shift
brought by OBDF (OBDF minus bare Hamiltonian, same ansatz); (d) quality of the
parameters found on the noisy device (their ideal energy minus the best ideal
SPA-OO energy); (e) energies measured on the noisy device minus the best ideal
SPA-OO energy; (f) circuit executions of each optimisation.
"Best ideal SPA-OO" is the lower of SPA-OO started at the LNOs and from 12 starts.
Symlog axes are linear between -lin and lin and logarithmic outside.
'''

import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

C = dict(fci='#1f1f1f', casscf='#8a5cd8', obdf='#6b6b6b', bare='#b0b0b0', no='#e34948',
         lno='#d97706', oo='#008a17', ocl='#2a78d6', ms='#6b6b6b', doci='#8a5cd8')
LABEL = dict(lno='LNO, angles only', oo='SPA-OO on device (from LNO)',
             ocl='angles only, classical OO orbitals')


def best_oo(res):
    return min((res[k] for k in ('oo', 'oo_multistart') if k in res), key=lambda x: x['e'])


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

    def ideal(ham, key, field='e'):
        return col(lambda x: x['ideal'][ham].get(key, {}).get(field))

    def best(ham, field='e'):
        return col(lambda x: best_oo(x['ideal'][ham])[field])

    e_fci = col(lambda x: x['e_fci'])
    e_obdf = col(lambda x: x['e_obdf_fci'])
    e_cas = col(lambda x: x['e_casci_bare'])
    e_oo = best('obdf')

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(2, 3, figsize=(17, 10.5), constrained_layout=True)
    kw = dict(lw=1.8, ms=5)

    a = ax[0, 0]
    curves = (('CASCI, bare H (exact)', e_cas, C['bare'], '--'),
              ('OBDF-FCI (exact)', e_obdf, C['obdf'], '--'),
              ('CASSCF', col(lambda x: x['e_casscf']), C['casscf'], 'o-'),
              ('SPA(LNO), bare H', ideal('bare', 'lno'), C['lno'], 's:'),
              ('SPA-OO, bare H', best('bare'), C['oo'], 'D:'),
              ('OBDF + SPA(LNO)', ideal('obdf', 'lno'), C['lno'], 's-'),
              ('OBDF + SPA-OO', e_oo, C['oo'], 'D-'))
    if not np.isnan(e_fci).all():
        for lab, e, c, st in curves:
            a.plot(R, 1e3 * (e - e_fci), st, color=c, label=lab, **kw)
        a.set_yscale('symlog', linthresh=1.)
        a.set_ylabel('E - E(FCI) / mHa  (symlog, lin. in [-1, 1])')
        a.axhline(0, color='#999999', lw=.8)
        a.set_title('(a) Errors relative to full FCI', loc='left', fontweight='bold')
    else:
        for lab, e, c, st in curves:
            a.plot(R, e, st, color=c, label=lab, **kw)
        a.set_ylabel('E / Hartree')
        a.set_title('(a) Potential energy curves (no FCI)', loc='left', fontweight='bold')
    a.legend(fontsize=8)

    a = ax[0, 1]
    for lab, e, c, st in (('SPA(NO)', ideal('obdf', 'no'), C['no'], 'o-'),
                          ('SPA(LNO)', ideal('obdf', 'lno'), C['lno'], 's-'),
                          ('SPA-OO from NO', ideal('obdf', 'oo_no'), C['no'], 'v:'),
                          ('SPA-OO from LNO', ideal('obdf', 'oo'), C['oo'], 'D-'),
                          ('SPA-OO, 12 starts', ideal('obdf', 'oo_multistart'), C['ms'], 'x--'),
                          ('DOCI, LNO', ideal('obdf', 'lno', 'doci'), C['doci'], ':'),
                          ('DOCI, best OO orbitals', best('obdf', 'doci'), C['doci'], '-.')):
        if not np.isnan(e).all():
            a.plot(R, 1e3 * (e - e_obdf), st, color=c, label=lab, **kw)
    a.set_yscale('symlog', linthresh=.1)
    a.set_ylim(bottom=-.05)
    a.set_ylabel('E - E(OBDF-FCI) / mHa  (symlog)')
    a.set_title('(b) Ansatz error, ideal device', loc='left', fontweight='bold')
    a.legend(fontsize=8)

    a = ax[0, 2]
    for lab, e1, e0, c, st in (
            ('SPA(LNO)', ideal('obdf', 'lno'), ideal('bare', 'lno'), C['lno'], 's-'),
            ('SPA-OO (best)', e_oo, best('bare'), C['oo'], 'D-'),
            ('exact (OBDF-FCI - CASCI)', e_obdf, e_cas, C['obdf'], '--')):
        a.plot(R, 1e3 * (e1 - e0), st, color=c, label=lab, **kw)
    if not np.isnan(e_fci).all():
        a.plot(R, 1e3 * (e_fci - e_cas), ':', color=C['fci'],
               label='FCI - CASCI (true external)', **kw)
    a.axhline(0, color='#999999', lw=.8)
    a.set_ylabel('E(OBDF) - E(bare) / mHa')
    a.set_title('(c) Energy shift brought by OBDF', loc='left', fontweight='bold')
    a.legend(fontsize=8)

    settings = list(pts[0]['noisy'])
    style = dict(exact=('-', 'exact prob.'), shots=('--', '%s shots' % meta['shots']))
    mk = dict(lno='s', oo='D', ocl='o')

    def noisy(name, k, field):
        '''1e3 * (values - best ideal SPA-OO), one array of runs per R.'''
        return [1e3 * (np.array([r[field] for r in x['noisy'][name][k]])
                       - best_oo(x['ideal']['obdf'])['e']) for x in pts]

    a = ax[1, 0]
    for name in settings:
        for k in ('lno', 'oo', 'ocl'):
            v = noisy(name, k, 'e_ideal')
            med = np.array([np.median(y) for y in v])
            # bars: min-max over the sampling seeds
            err = np.array([[m - y.min(), y.max() - m] for m, y in zip(med, v)]).T
            a.errorbar(R, med, yerr=err if name == 'shots' else None,
                       fmt=mk[k] + style[name][0], color=C[k], capsize=3,
                       label=f'{LABEL[k]}, {style[name][1]}', **kw)
    a.set_yscale('symlog', linthresh=.01)
    a.set_ylim(bottom=-.002)
    a.set_ylabel('E_ideal(found params) - E(best SPA-OO) / mHa  (symlog)')
    a.set_title('(d) Parameters optimised on the noisy device', loc='left', fontweight='bold')
    a.legend(fontsize=7, ncol=2, title='shots: median, min-max', title_fontsize=7,
             loc='upper center', bbox_to_anchor=(.5, -.13), frameon=False)

    a = ax[1, 1]
    for name in settings:
        for k in ('lno', 'oo', 'ocl'):
            for field, fill in (('e_readout', 'none'), ('e_zne', None)):
                if name == 'shots' and field == 'e_readout':
                    continue
                v = noisy(name, k, field)
                a.errorbar(R, [y.mean() for y in v],
                           yerr=[y.std() for y in v] if name == 'shots' else None,
                           fmt=mk[k] + style[name][0], color=C[k], mfc=fill, capsize=3,
                           label=f'{k.upper()}, {field[2:]}, {style[name][1]}', **kw)
    a.axhline(0, color='#999999', lw=.8)
    a.set_yscale('symlog', linthresh=1.)
    a.set_ylabel('E(noisy device) - E(best SPA-OO, ideal) / mHa  (symlog)')
    a.set_title('(e) Energies measured on the noisy device', loc='left', fontweight='bold')
    a.legend(fontsize=7, ncol=3, title='shots: mean +- std', title_fontsize=7,
             loc='upper center', bbox_to_anchor=(.5, -.13), frameon=False)

    a = ax[1, 2]
    series = [('ideal', 'lno', ideal('obdf', 'lno', 'ncircuits')),
              ('ideal', 'oo', ideal('obdf', 'oo', 'ncircuits')),
              ('ideal', 'oo12', ideal('obdf', 'oo_multistart', 'ncircuits'))]
    for name in settings:
        for k in ('lno', 'oo', 'ocl'):
            series.append((name, k, col(lambda x: np.mean([r['ncircuits']
                                                          for r in x['noisy'][name][k]]))))
    lab = dict(lno='LNO', oo='OO(LNO)', oo12='OO(12 starts)', ocl='classical-OO orbitals')
    ls = dict(ideal=':', exact='-', shots='--')
    mk['oo12'] = 'x'
    for name, k, v in series:
        if not np.isnan(v).all():
            a.plot(R, v, mk[k] + ls[name], color=C['ms'] if k == 'oo12' else C[k],
                   label=f'{lab[k]}, {name}', **kw)
    a.set_yscale('log')
    a.set_ylabel('circuit executions per optimisation')
    a.set_title('(f) Cost', loc='left', fontweight='bold')
    a.legend(fontsize=7, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.13), frameon=False)

    for a in ax.flat:
        a.set_xlabel(meta['coordinate'])
        a.grid(True, color='#e6e6e6', lw=.6, which='both')
    nz = meta['noise']
    fig.suptitle('%s/%s, CAS(%de,%do); noise: p1q=%g, p2q=%g, T1=%s, readout=%g/%g; shots=%s'
                 % (meta['system'].upper(), meta['basis'], meta['nelecas'], meta['ncas'],
                    nz['p_dep_1q'], nz['p_dep_2q'], nz['T1'], nz['p_meas_1_given_0'],
                    nz['p_meas_0_given_1'], meta['shots']), x=.01, ha='left')
    out = args.out or args.json.rsplit('.', 1)[0] + '.png'
    fig.savefig(out, dpi=140)
    print('saved', out)


if __name__ == '__main__':
    main()
