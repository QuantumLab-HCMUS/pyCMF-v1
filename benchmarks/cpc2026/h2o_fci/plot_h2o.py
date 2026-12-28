'''Figure: H2O/6-31G symmetric stretch, energies and errors relative to FCI.'''
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

rows = json.load(open('h2o_631g.json'))
R = [r['R'] for r in rows]
fci = [r['FCI'] for r in rows]
series = [('RHF', 'RHF', 'k', ':'), ('OBMP2', 'OBMP2', 'C0', '--'),
          ('CASCI66', 'CASCI(6,6)', 'C7', '-.'), ('CCSD(T)', 'CCSD(T)', 'C3', ':'),
          ('OBDF4', 'OBDF(4,4)', 'C1', '-'), ('OBDF6', 'OBDF(6,6)', 'C2', '-'),
          ('OBDF8', 'OBDF(8,8)', 'C4', '-')]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
a1.plot(R, fci, 'k-', lw=2, label='FCI')
for k, lab, c, ls in series:
    x = [r['R'] for r in rows if r.get(k) is not None]
    y = [r[k] for r in rows if r.get(k) is not None]
    a1.plot(x, y, color=c, ls=ls, label=lab)
    if k != 'RHF':
        a2.plot(x, [(r[k] - r['FCI']) * 1e3 for r in rows if r.get(k) is not None],
                color=c, ls=ls, marker='o' if k.startswith('OBDF') else None, ms=3)
a1.set_ylim(min(fci) - 0.02, max(fci) + 0.12)
a1.set_xlabel('R(O–H) (Å)')
a1.set_ylabel(r'$E$ ($E_{\rm h}$)')
a2.axhline(0, color='k', lw=0.8)
a2.set_ylim(-70, 130)
a2.set_xlabel('R(O–H) (Å)')
a2.set_ylabel(r'$E - E_{\rm FCI}$ (m$E_{\rm h}$)')
a1.legend(fontsize=7, ncol=2, frameon=False)
fig.tight_layout()
fig.savefig('../../tex/figs/h2o_stretch.pdf', metadata={'Creator': None, 'Producer': None})
