'''EKT zeroth order in eOBDF2/eOBDF3 on the screening sets (see ekt.py, screen.py).
    python screen_ekt.py SETS out.json [check]
SETS as screen.py; 'st:CH2/NH' restricts the singlet-triplet molecules.  For each point:
  eOBDF2[k]            k = none (published), ekt, ipea (consistent CASPT2-type shift, 0.25 Eh)
  eOBDF3[k], eOBDF3+<W3>[k] (relaxed), eOBDF3+<W3>0[k] (<W3> with the CASCI vector), k = none, ekt
'check' also compares the unshifted pieces with screen.heff2/heff3 and [F0, A].'''
import json
import sys
import time
import warnings

import numpy
from pyscf import lib

import ekt
import screen
from ncomm import comm, normal_order

warnings.simplefilter('ignore')
lib.num_threads(2)
S = 1.


def points(spec):
    if spec.startswith('st:'):
        for mol in spec[3:].split('/'):
            for x in json.load(open(screen.D + 'st_%s.json' % mol.replace('+', 'p'))):
                yield 'st', mol, x['state'], x
        return
    yield from screen.points(spec)


def check(x, df, n0, ts):
    asp = x['asp']
    z = numpy.zeros(len(n0))
    n = df.occupations(n0)
    H = normal_order(df.enuc, df.h, df.v, n)
    A, fa, F0 = ekt.amplitudes(df, H, n, z, z, S)
    fc = comm(F0, A, n)
    out = {'d[F0,A]': max(abs(fa[k] - fc[k]).max() for k in (1, 2))}
    e_a = asp.solve(*ekt.heff2(df, n0, S, z, z), None, target_s=ts)[0]
    e_b = asp.solve(*screen.heff2(df, n0, S), None, target_s=ts)[0]
    out['d eOBDF2'] = e_a - e_b
    (h3a, wa), (h3b, wb) = ekt.heff3(df, n0, S, z, z), screen.heff3(df, n0)
    e3a, va, _ = asp.solve(*h3a, None, target_s=ts)
    e3b, vb, _ = asp.solve(*h3b, None, target_s=ts)
    out['d eOBDF3'] = e3a - e3b
    out['d <W3>'] = screen.w3exp(asp, wa, va) - screen.w3exp(asp, wb, vb)
    return out


def evaluate(x, docheck=False):
    df, asp, n0, ts = x['make_df'](), x['asp'], x['n0'], x['ts']
    r = {}
    ecas, vec0, g, lam = ekt.casci_state(df, asp, n0, ts)
    eh, ep, f0, Ds = ekt.ekt_energies(df, n0, g, lam)
    r.update({'CASCI': ecas, 'D': Ds.tolist(), 'f': f0.tolist(), 'eh': eh.tolist(), 'ep': ep.tolist()})
    if docheck:
        r['check'] = check(x, df, n0, ts)
    for k in ('none', 'ekt', 'ipea'):
        dh, dp = ekt.shifts(df, n0, g, lam, k)
        r['eOBDF2[%s]' % k] = asp.solve(*ekt.heff2(df, n0, S, dh, dp), None, target_s=ts)[0]
    for k in ('none', 'ekt'):
        dh, dp = ekt.shifts(df, n0, g, lam, k)
        h3, w = ekt.heff3(df, n0, S, dh, dp)
        e3, vec, _ = asp.solve(*h3, None, target_s=ts)
        r['eOBDF3[%s]' % k] = e3
        r['eOBDF3+<W3>[%s]' % k] = e3 + screen.w3exp(asp, w, vec)
        r['eOBDF3+<W3>0[%s]' % k] = e3 + screen.w3exp(asp, w, vec0)
    return r


def main(sets, out, docheck):
    res = []
    for spec in sets:
        for kind, sys_, lab, pub in points(spec):
            t0 = time.time()
            if kind == 'st':
                x = screen.ctx_st(sys_, lab, tuple(pub['geom']))
            else:
                x = screen.ctx_pes(sys_, lab)
            r = {'set': kind, 'sys': sys_, 'point': lab, 'ref': pub['ref'], 'spin': int(2 * x['ts'])}
            r.update(evaluate(x, docheck))
            r['pub'] = ({k: pub[k] for k in ('eOBDF2', 'eOBDF3', 'eOBDF3+<W3>')} if kind == 'st'
                        else {'eOBDF3': pub[pub['_pubkey']]})
            r['t'] = time.time() - t0
            res.append(r)
            json.dump(res, open(out, 'w'), indent=1)
            errs = ' '.join('%s %.2f' % (k, (v - r['ref']) * 1e3) for k, v in r.items()
                            if isinstance(v, float) and 'OBDF' in k)
            chk = max(abs(r[k + '[none]'] - v) for k, v in r['pub'].items())
            print('%s %s %s | %s | pub check %.1e | %.0fs' % (kind, sys_, lab, errs, chk, r['t']), flush=True)
            print('   D  %s\n   dh %s\n   dp %s' % tuple(
                ' '.join('%7.3f' % u for u in a) for a in
                (r['D'], numpy.subtract(r['eh'], r['f']), numpy.subtract(r['ep'], r['f']))), flush=True)
            if docheck:
                print('   check', ' '.join('%s %.1e' % kv for kv in r['check'].items()), flush=True)
    return res


if __name__ == '__main__':
    main(sys.argv[1].split(','), sys.argv[2], len(sys.argv) > 3 and sys.argv[3] == 'check')
