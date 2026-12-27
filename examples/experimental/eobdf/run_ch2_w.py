'''CH2 gap with eDF3 (one-shot, CASCI NOs) with/without active three-body, s scan.'''
import json
import sys

from run_ch2 import run

FCI = {'3B1': -39.04165545199782, '1A1': -39.02303588060216}
out = []
for s in [float(x) for x in sys.argv[1].split(',')]:
    r = {st: run(st, s=s, fci_ref=FCI[st], keeps=('o3d', 'o3w'), maxit=1) for st in ('3B1', '1A1')}
    for k in ('o3d', 'o3w', 'NEVPT2'):
        t, sg = r['3B1'][k], r['1A1'][k]
        print('s=%.1f %-6s errT %6.2f errS %6.2f mEh  gap %.2f kcal/mol (FCI 11.68)' % (
            s, k, (t - FCI['3B1']) * 1e3, (sg - FCI['1A1']) * 1e3, (sg - t) * 627.5095), flush=True)
    out.append({'s': s, **r})
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
