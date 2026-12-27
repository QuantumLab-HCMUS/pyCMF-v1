"""Paired bootstrap of psi - ovl_sym absolute errors vs CC3 (peer review T6).

From the frozen noci_pt report (Docs/TDMs/noci_pt/report/frozen-2026-12-16). Integrated
style-only: imports adapted to pycmf.mol.noci_pt, not re-executed here.

usage: python bootstrap_cc3.py OUT.json   (run from the noci_pt directory)
"""
import json
import sys
from pathlib import Path

import numpy as np

rows = []
for m in ['H2O', 'NH3', 'CH2O']:
    for r in json.loads(Path(f'demo/{m}-O2B/results.json').read_text())['cc3_rows']:
        rows.append((m, r))
rng = np.random.default_rng(0)
out = {}
for k in ['e', 'mu']:
    for sub in ['all', 'cc3_mu>1e-3'] if k == 'mu' else ['all']:
        sel = [(m, r) for m, r in rows if sub == 'all' or r['cc3_mu'] > 1e-3]
        d = np.array([abs(r['models']['psi'][k] - r['cc3_' + k])
                      - abs(r['models']['ovl_sym'][k] - r['cc3_' + k]) for _, r in sel])
        mols = np.array([m for m, _ in sel])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
        cb = [np.concatenate([d[mols == p] for p in rng.choice(np.unique(mols), 3)]).mean()
              for _ in range(20000)]
        out[f'{k}:{sub}'] = {
            'n': len(d),
            'mean': d.mean(),
            'ci95': list(np.percentile(bs, [2.5, 97.5])),
            'ci95_cluster_by_molecule': list(np.percentile(cb, [2.5, 97.5])),
            'psi_better': int((d < -1e-6).sum()),
            'psi_worse': int((d > 1e-6).sum()),
        }
with open(sys.argv[1], 'w') as fh:
    json.dump(out, fh, indent=1)
for k, v in out.items():
    print(k, {a: (np.round(b, 4).tolist() if not isinstance(b, int) else b) for a, b in v.items()})
