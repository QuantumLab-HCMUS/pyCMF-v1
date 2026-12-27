'''<W3>_0: the first-order <W3> evaluated with the CASCI state, whose gamma defines the ensemble normal
order (zeroth-order active state), next to the published first-order <Psi_3|W3|Psi_3> (eOBDF3 state).
Same orbitals and settings as w3_order.py (PES) and st_gap (singlet-triplet set).
    python w3_zero.py pes SYSTEM out.json        all points of the published curve (run3.SYS name)
    python w3_zero.py st NAME out.json           all states of st_<NAME>.json'''
import json
import os
import sys
import time
import warnings

from pyscf import lib

import screen

warnings.simplefilter('ignore')
lib.num_threads(2)
D = os.path.dirname(os.path.abspath(__file__)) + '/'
PUB = {'HFdz': ['hfdz_s1.0.json'], 'F2fc': ['f2_s1.0.json'],
       'N2fc': ['n2fc_k3_s1.0.json', 'n2fc_k3_s1.0b.json', 'n2fc_k3_s1.0_long.json']}


def energies(df, asp, n0, ts):
    h3, w = screen.heff3(df, n0)
    e3, vec, _ = asp.solve(*h3, None, target_s=ts)
    ecas, vec0 = screen.casci_vec(df, asp, n0, ts)
    return {'CASCI': ecas, 'eOBDF3': e3, 'eOBDF3+<W3>': e3 + screen.w3exp(asp, w, vec),
            'eOBDF3+<W3>0': e3 + screen.w3exp(asp, w, vec0), 'ovlp': abs(vec.dot(vec0))}


def pes(name, out):
    pub = sorted((x for f in PUB[name] for x in json.load(open(D + f))), key=lambda x: x['R'])
    res = []
    for p in pub:
        t0 = time.time()
        c = screen.ctx_pes(name, p['R'])          # RHF orbitals + CASCI natural orbitals (as published)
        x = {'R': p['R'], 'ref': p['ref'], 'pub': {'eOBDF3': p['eDF3' if 'eDF3' in p else 'e']}}
        x.update(energies(c['make_df'](), c['asp'], c['n0'], 0.))
        res.append(x)
        json.dump(res, open(out, 'w'), indent=1)
        report(name, p['R'], x, t0)
        print('   pub check %.1e' % abs(x['eOBDF3'] - x['pub']['eOBDF3']), flush=True)


def st(name, out):
    res = []
    for p in json.load(open(D + 'st_%s.json' % name.replace('+', 'p'))):
        t0 = time.time()
        c = screen.ctx_st(name, p['state'], tuple(p['geom']))
        x = {'mol': name, 'state': p['state'], 'spin': p['spin'], 'geom': p['geom'], 'ref': p['ref'],
             'pub': {k: p[k] for k in ('eOBDF3', 'eOBDF3+<W3>')}}
        x.update(energies(c['make_df'](), c['asp'], c['n0'], c['ts']))
        res.append(x)
        json.dump(res, open(out, 'w'), indent=1)
        report(name, p['state'], x, t0)
        print('   pub check %.1e' % max(abs(x[k] - v) for k, v in x['pub'].items()), flush=True)


def report(name, lab, x, t0):
    print('%s %s ' % (name, lab) + ' '.join('%s %.3f' % (k, (x[k] - x['ref']) * 1e3) for k in
                                           ('CASCI', 'eOBDF3', 'eOBDF3+<W3>', 'eOBDF3+<W3>0'))
          + ' |<3|0>| %.4f %.0fs' % (x['ovlp'], time.time() - t0), flush=True)


if __name__ == '__main__':
    {'pes': pes, 'st': st}[sys.argv[1]](sys.argv[2], sys.argv[3])
