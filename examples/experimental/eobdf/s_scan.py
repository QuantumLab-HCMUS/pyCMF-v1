'''s-dependence of eOBDF3 (and eOBDF3+<W3>_0) on the published N2 and F2 curves.  s = 1 was chosen on
N2 during development, so N2 is the training curve for s; same orbitals and settings as w3_zero.py.
    python s_scan.py SYSTEM S out.json        (SYSTEM: N2fc or F2fc; S in Eh^-2)'''
import json
import sys
import time
import warnings

from pyscf import lib

import screen
import w3_zero

warnings.simplefilter('ignore')
lib.num_threads(2)


def scan(name, s, out):
    screen.S = s                                # read by screen.heff3 at call time
    pub = sorted((x for f in w3_zero.PUB[name] for x in json.load(open(w3_zero.D + f))),
                 key=lambda x: x['R'])
    res = []
    for p in pub:
        t0 = time.time()
        c = screen.ctx_pes(name, p['R'])
        x = {'R': p['R'], 's': s, 'ref': p['ref']}
        x.update(w3_zero.energies(c['make_df'](), c['asp'], c['n0'], 0.))
        res.append(x)
        json.dump(res, open(out, 'w'), indent=1)
        print('%s s=%.2f R=%.4f eOBDF3 %.3f +<W3>0 %.3f mEh %.0fs' % (
            name, s, p['R'], (x['eOBDF3'] - x['ref']) * 1e3, (x['eOBDF3+<W3>0'] - x['ref']) * 1e3,
            time.time() - t0), flush=True)
    for k in ('eOBDF3', 'eOBDF3+<W3>0'):
        e = [(x[k] - x['ref']) * 1e3 for x in res]
        print('%s s=%.2f %s MAX %.2f NPE %.2f' % (name, s, k, max(e, key=abs), max(e) - min(e)), flush=True)


if __name__ == '__main__':
    scan(sys.argv[1], float(sys.argv[2]), sys.argv[3])
