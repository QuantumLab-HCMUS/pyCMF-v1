'''Summary of screen_ekt results: singlet-triplet gap errors (kcal/mol) and PES errors (mEh, MAX and NPE)
against NEVPT2 and DSRG-MRPT3 (dsrg/*/res_sa.json, where available).
    python ekt_report.py ekt1.json [more.json ...]'''
import json
import os
import sys

import numpy

D = os.path.dirname(os.path.abspath(__file__)) + '/'
K = 627.5095
VAR = ['eOBDF2[none]', 'eOBDF2[ipea]', 'eOBDF2[ekt]', 'eOBDF3+<W3>[none]', 'eOBDF3+<W3>0[none]',
       'eOBDF3+<W3>[ekt]', 'eOBDF3+<W3>0[ekt]']
PUBF = {'HFdz': ['hfdz_s1.0.json'], 'F2fc': ['f2_s1.0.json'],
        'N2fc': ['n2fc_k3_s1.0.json', 'n2fc_k3_s1.0b.json', 'n2fc_k3_s1.0_long.json']}


def dsrg(tag):
    f = D + 'dsrg/%s/res_sa.json' % tag
    if os.path.exists(f):
        return json.load(open(f)).get('CURRENT ENERGY')
    return None


def extras_st(r):
    pub = {x['state']: x for x in json.load(open(D + 'st_%s.json' % r['sys'].replace('+', 'p')))}[r['point']]
    return {'NEVPT2': pub['NEVPT2'],
            'DSRG3': dsrg('%s_%s' % (r['sys'].replace('+', 'p'), r['point'].replace('-', 'm')))}


def extras_pes(r):
    pub = {round(x['R'], 4): x for f in PUBF[r['sys']] for x in json.load(open(D + f))}[round(r['point'], 4)]
    return {'NEVPT2': pub['NEVPT2'], 'DSRG3': dsrg('%s_R%.4f' % (r['sys'], r['point']))}


def main(files):
    res = [r for f in files for r in json.load(open(f))]
    var = [v for v in VAR if any(v in r for r in res)] + ['NEVPT2', 'DSRG3']
    for r in res:
        r.update(extras_st(r) if r['set'] == 'st' else extras_pes(r))
    st = [r for r in res if r['set'] == 'st']
    if st:
        print('singlet-triplet gap errors (kcal/mol), E_S - E_T')
        print('%-6s' % '' + ''.join('%20s' % v for v in var))
        mols = list(dict.fromkeys(r['sys'] for r in st))
        errs = {v: [] for v in var}
        for m in mols:
            t = [r for r in st if r['sys'] == m and r['spin'] == 2]
            s = [r for r in st if r['sys'] == m and r['spin'] == 0]
            if not (t and s):
                continue
            t, s = t[0], s[0]
            line = '%-6s' % m
            for v in var:
                if t.get(v) is None or s.get(v) is None:
                    line += '%20s' % '-'
                    continue
                e = ((s[v] - t[v]) - (s['ref'] - t['ref'])) * K
                errs[v].append(e)
                line += '%20.2f' % e
            print(line)
        print('%-6s' % 'MAE' + ''.join('%20.2f' % numpy.mean(numpy.abs(errs[v])) if errs[v] else '%20s' % '-'
                                        for v in var))
        print('\nstate errors (mEh)')
        for r in st:
            print('%-6s %-8s' % (r['sys'], r['point']) + ''.join(
                '%20.2f' % ((r[v] - r['ref']) * 1e3) if r.get(v) is not None else '%20s' % '-' for v in var))
    for sys_ in dict.fromkeys(r['sys'] for r in res if r['set'] != 'st'):
        pts = sorted([r for r in res if r['sys'] == sys_], key=lambda r: r['point'])
        print('\n%s errors (mEh)' % sys_)
        print('%-7s' % 'R' + ''.join('%20s' % v for v in var))
        for r in pts:
            print('%-7.4f' % r['point'] + ''.join(
                '%20.2f' % ((r[v] - r['ref']) * 1e3) if r.get(v) is not None else '%20s' % '-' for v in var))
        for lab, fn in (('MAX', lambda e: abs(e).max()), ('NPE', lambda e: e.max() - e.min())):
            line = '%-7s' % lab
            for v in var:
                e = numpy.array([(r[v] - r['ref']) * 1e3 for r in pts if r.get(v) is not None])
                line += '%20.2f' % fn(e) if len(e) == len(pts) else '%20s' % '-'
            print(line)


if __name__ == '__main__':
    main(sys.argv[1:])
