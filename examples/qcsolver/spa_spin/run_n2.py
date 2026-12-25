import sys
from spa_spin_rot import study

print('%-12s %-28s %14s %12s %10s' % ('system', 'ansatz', 'E (Ha)', 'E-FCI mHa', 'Omega>0'), flush=True)
for R in (1.75, 2.40):
    atoms = [('N', (0, 0, 0)), ('N', (0, 0, R))]
    rows, pairs = study('N2 R=%.2f' % R, atoms, '6-31g', 6, 6)
    for lab, name, e, err, om in rows:
        print('%-12s %-28s %14.6f %12.3f %10.3f' % (lab, name, e, err, om), flush=True)
