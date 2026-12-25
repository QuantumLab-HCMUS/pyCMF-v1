'''Summary of <W3>_0 (w3_zero.py, dip_w3z.py) next to the published eOBDF3 and eOBDF3+<W3>:
curve MAX/NPE (all points and the nine FCI points of N2), singlet-triplet gap errors, dipole errors.
    python w3z_summary.py'''
import glob
import json
import os

import numpy

D = os.path.dirname(os.path.abspath(__file__)) + '/'
K = 627.5095
FCI9 = [0.9525, 1.0679, 1.1208, 1.1737, 1.27, 1.4288, 1.5875, 1.7463, 1.905]
KEYS = ['eOBDF3', 'eOBDF3+<W3>', 'eOBDF3+<W3>0']


def maxnpe(e):
    e = numpy.asarray(e)
    return abs(e).max(), e.max() - e.min()


def curves():
    for name, f in (('HF', 'w3z_hf.json'), ('N2', 'w3z_n2.json'), ('F2', 'w3z_f2.json')):
        if not os.path.exists(D + f):
            continue
        d = json.load(open(D + f))
        sets = [('all %d' % len(d), d)]
        if name == 'N2':
            sets.append(('FCI 9', [x for x in d if any(abs(x['R'] - r) < 1e-6 for r in FCI9)]))
        for lab, pts in sets:
            print('%-3s %-7s ' % (name, lab) + '  '.join(
                '%s %.2f/%.2f' % ((k,) + maxnpe([(x[k] - x['ref']) * 1e3 for x in pts])) for k in KEYS))
        print('    errors: ' + ' '.join('%.4g:%.2f' % (x['R'], (x['eOBDF3+<W3>0'] - x['ref']) * 1e3)
                                         for x in d))


def st():
    rows = []
    for f in sorted(glob.glob(D + 'w3z_st_*.json')):
        d = json.load(open(f))
        t = [x for x in d if x['spin'] == 2]
        s = [x for x in d if x['spin'] == 0]
        if not (t and s):
            continue
        t, s = t[0], s[0]
        rows.append((t['mol'], [((s[k] - t[k]) - (s['ref'] - t['ref'])) * K for k in KEYS]))
    if not rows:
        return
    print('\nsinglet-triplet gap errors (kcal/mol): ' + '  '.join(KEYS))
    for m, e in rows:
        print('  %-6s ' % m + ' '.join('%8.2f' % x for x in e))
    e = numpy.array([r[1] for r in rows])
    print('  %-6s ' % 'MAE' + ' '.join('%8.2f' % x for x in abs(e).mean(0)))
    print('  %-6s ' % 'max' + ' '.join('%8.2f' % x for x in abs(e).max(0)))


def dip():
    if not os.path.exists(D + 'dip_w3z.json'):
        return
    d = json.load(open(D + 'dip_w3z.json'))
    print('\ndipole errors (au): ' + '  '.join(KEYS))
    eq = []
    for x in d:
        r = x['geom'][0]
        e = [x[k] - x['FCI'] for k in KEYS]
        print('  %-4s %-8s %5.3f ' % (x['mol'], x['state'], r) + ' '.join('%+8.4f' % v for v in e)
              + '  check %.1e' % x['check'])
        if not (x['mol'] == 'HF' and r > 1.):
            eq.append(e)
    print('  MAE (eq.) ' + ' '.join('%8.4f' % v for v in abs(numpy.array(eq)).mean(0)))


if __name__ == '__main__':
    curves()
    st()
    dip()
