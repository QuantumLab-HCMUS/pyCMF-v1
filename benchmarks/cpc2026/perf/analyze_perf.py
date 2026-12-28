'''Tables of the gated benchmark of 27/12 (results/): time per cycle (s) / peak RSS (MB),
cycles, machine load (1-min, start-end), FNO 1e-4 energy error.'''
import json
import os

DZ = 'dfmp2 obmp2 fc fc_fno4 o2b o2b_fc o2b_lap'.split()
TZ = 'dfmp2 fc fc_fno4 o2b_fc o2b_fc_fno4'.split()


def load(m, v, b):
    f = 'results/%s_%s%s.json' % (m, v, '' if b == 'cc-pvdz' else '_' + b)
    return json.load(open(f)) if os.path.exists(f) else None


for b, vs, ns in (('cc-pvdz', DZ, range(1, 11)), ('cc-pvtz', TZ, range(2, 7))):
    print('\n%s: time per cycle (s) / peak RSS (MB) [cycles]; load range' % b)
    print('%-7s %4s %3s ' % ('mol', 'nao', 'o') + ''.join('%20s' % v for v in vs) + '   load')
    for n in ns:
        m = 'C%dH%d' % (n, 2 * n + 2)
        rs = [load(m, v, b) for v in vs]
        r0 = next(r for r in rs if r)
        cells, lds = [], []
        for v, r in zip(vs, rs):
            if r is None:
                cells.append('-')
                continue
            assert r.get('converged', True), (m, v, b)
            t = r.get('t_per_cycle', r.get('t_corr'))
            cells.append('%.2f/%d [%s]' % (t, r['maxrss_mb'], r.get('cycles', '-')))
            lds += [r['load1_start'], r['load1_end']]
        print('%-7s %4d %3d ' % (m, r0['nao'], r0['nocc']) + ''.join('%20s' % c for c in cells)
              + '   %.0f-%.0f' % (min(lds), max(lds)))
    print('FNO 1e-4 error (mEh): ' + ' '.join(
        '%s %s' % (m, ' '.join('%+.3f' % (1e3 * (load(m, f, b)['e_tot'] - load(m, r, b)['e_tot']))
                               for r, f in (('fc', 'fc_fno4'), ('o2b_fc', 'o2b_fc_fno4'))
                               if load(m, f, b) and load(m, r, b)))
        for m in ('C%dH%d' % (n, 2 * n + 2) for n in ns)))
