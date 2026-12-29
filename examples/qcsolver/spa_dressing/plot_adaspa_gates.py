"""SQD error (10^4 samples) versus the number of two-qubit gates of the sampling circuit, for HF + k ADAPT,
AdaSPA, sCC-ref, LUCJ(CCSD) and the control (closed-shell determinant + ADAPT in the SPA-OO orbitals);
12-qubit (top) and 16-qubit (bottom) active spaces.  Open markers: the sampled strings span the full space
(SQD is then the exact diagonalisation).

    python3 plot_adaspa_gates.py results gates.pdf     (reads adaspa_large_<key>.json, adaspa_ctrl_<key>.json)
"""

import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

src = sys.argv[1]
ROWS = [
    [
        ('N2_1.10_6', 'N$_2$ 1.10 Å (6e,6o)'),
        ('N2_1.75_6', 'N$_2$ 1.75 Å (6e,6o)'),
        ('N2_2.40_6', 'N$_2$ 2.40 Å (6e,6o)'),
        ('H6_1.00_6', 'H$_6$ 1.0 Å'),
        ('H6_2.00_6', 'H$_6$ 2.0 Å'),
    ],
    [
        ('N2_1.10_8', 'N$_2$ 1.10 Å (6e,8o)'),
        ('N2_1.75_8', 'N$_2$ 1.75 Å (6e,8o)'),
        ('N2_2.40_8', 'N$_2$ 2.40 Å (6e,8o)'),
        ('H8_1.00_8', 'H$_8$ 1.0 Å'),
        ('H8_2.00_8', 'H$_8$ 2.0 Å'),
    ],
]
SER = [
    ('HF', 'HF + ADAPT', '#257de0', 'o'),
    ('SPA', 'AdaSPA', '#f47230', 's'),
    ('sCC', 'sCC-ref (10–100% of factors)', '#00b894', 'D'),
    ('LUCJ', 'LUCJ(CCSD)', '#f2a600', '^'),
]
CTRL = [('HFS', 'closed-shell determinant + ADAPT, SPA-OO orbitals', '#7a5cc7', 'v')]
INK, MUTE, FLOOR, N = '#222222', '#8a8a8a', 1e-2, 10000

plt.rcParams.update(
    {
        'font.size': 7.5,
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': MUTE,
        'axes.linewidth': 0.6,
        'text.color': INK,
        'axes.labelcolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'pdf.fonttype': 42,
    }
)
fig, axes = plt.subplots(2, 5, figsize=(7.1, 3.95), sharey=True, sharex=True)
for axrow, row in zip(axes, ROWS):
    for ax, (key, title) in zip(axrow, row):
        d = json.load(open('%s/adaspa_large_%s.json' % (src, key)))
        ns = d['nstrings']
        ax.axhline(1.6, color=MUTE, lw=0.6, ls=(0, (1, 2)), zorder=1)
        rows = list(d['rows'])
        if os.path.exists('%s/adaspa_ctrl_%s.json' % (src, key)):
            rows += json.load(open('%s/adaspa_ctrl_%s.json' % (src, key)))['rows']
        for kind, _, col, mrk in SER + CTRL:
            pts = []
            for r in rows:
                if r.get('kind') != kind:
                    continue
                g = r['all'][0] if r.get('all') else r['ladder'][0]
                nstr, err = {x[0]: (x[1], x[2]) for x in r['shots']}[N]
                pts.append(
                    (max(g, 4), max(err, FLOOR), nstr > ns - 0.5)
                )  # HF determinant (0 gates) at the left edge
            pts.sort()
            ax.plot(
                [p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.2 if len(pts) > 1 else 0, zorder=3
            )
            for x, y, full in pts:
                ax.plot(
                    [x],
                    [y],
                    marker=mrk,
                    ms=3.6,
                    mfc='white' if full else col,
                    mec=col if full else 'white',
                    mew=0.9 if full else 0.6,
                    color=col,
                    zorder=4,
                )
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(FLOOR * 0.6, 900)
        ax.set_xlim(3, 6000)
        ax.set_title(title, fontsize=7, pad=3)
        ax.grid(True, which='major', color='#e6e6e6', lw=0.5, zorder=0)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=2, width=0.5)
for a, lab in zip(axes[:, 0], ('12 qubits', '16 qubits')):
    a.set_ylabel(lab + '\nSQD error (mHa)')
    a.set_yticks([1e-2, 1e-1, 1, 10, 100])
    a.set_yticklabels(['≤10$^{-2}$', '10$^{-1}$', '1', '10', '100'])
axes[0, 0].text(3.5, 2.1, '1.6 mHa', fontsize=6, color=MUTE)
fig.text(0.54, 0.135, 'two-qubit gates of the sampling circuit (all-to-all)', ha='center', fontsize=7.5)
h = [plt.Line2D([], [], color=c, lw=1.2, marker=m, ms=3.6, mec='white', mew=0.6) for _, _, c, m in SER]
h.append(plt.Line2D([], [], color=CTRL[0][2], lw=1.2, marker='v', ms=3.6, mec='white', mew=0.6))
h.append(plt.Line2D([], [], color=MUTE, lw=0, marker='o', ms=3.6, mfc='white', mec=MUTE, mew=0.9))
fig.legend(
    h,
    [s[1] for s in SER] + [CTRL[0][1], 'full space sampled'],
    loc='lower center',
    ncol=3,
    frameon=False,
    fontsize=6.8,
    handlelength=2.0,
    columnspacing=1.3,
    bbox_to_anchor=(0.54, -0.01),
)
fig.subplots_adjust(left=0.1, right=0.995, top=0.94, bottom=0.215, wspace=0.08, hspace=0.24)
fig.savefig(sys.argv[2], dpi=170)
print('wrote', sys.argv[2])
