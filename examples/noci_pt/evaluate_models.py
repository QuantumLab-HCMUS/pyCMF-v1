"""Evaluate all NOCI models on oracle data (data/<system>/<orbitals>/{matrices_2N,fci_overlaps}.npz).

usage: python examples/noci_pt/evaluate_models.py data/BH-VDZ [--json out.json]
"""

import json
import sys
from pathlib import Path

import numpy as np

from pycmf.mol.noci_pt import models  # noqa: E402


def main(root, out=None):
    root = Path(root)
    res = {}
    for d in sorted(p for p in root.iterdir() if (p / 'fci_overlaps.npz').exists()):
        m = np.load(d / 'matrices_2N.npz')
        f = np.load(d / 'fci_overlaps.npz')
        res[d.name] = {}
        for name in models.MODELS:
            r = models.evaluate(
                name,
                m['S'],
                m['H'],
                m['M'],
                m['energies'][: len(m['S']) // 2],
                f['ov_fci'],
                f['fci_e_eV'],
                f['fci_mu'],
                f['fci_s2'],
                float(f['lindep']),
            )
            res[d.name][name] = r
            print(
                f'{d.name:4s} {name:9s}',
                '  '.join(
                    f'{x["fci_roots"]} dE {x["e"] - x["fci_e"]:+.3f} dmu {x["mu"] - x["fci_mu"]:+.3f} ov {x["overlap2"]:.2f}'  # noqa: E501
                    for x in r['rows']
                    if x['overlap2'] > 0.5
                ),
            )
    if out:
        Path(out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[sys.argv.index('--json') + 1] if '--json' in sys.argv else None)
