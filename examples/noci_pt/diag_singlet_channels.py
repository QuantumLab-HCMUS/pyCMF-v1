"""Correlation captured per singlet channel (companion of diag_psi_balance.py, no new integrals).

usage: diag_singlet_channels.py SET_DIR FCI_CACHE

A single excited UHF determinant is about half singlet and half triplet; the FCI roots of the oracle
are singlets only, so its reference correlation is ill-defined.  Here the channel functions
Phi_S = Phi_a +/- Phi_b (sign chosen to maximize the singlet FCI weight) and Psi_S = Psi_a +/- Psi_b
are compared with E_ref = sum_r w_r E_r / sum_r w_r, w_r = <FCI_r|Phi_S>^2 / <Phi_S|Phi_S>:
    captured fraction = (<Psi_S|H|Psi_S>/<Psi_S|Psi_S> - <Phi_S|H|Phi_S>/<Phi_S|Phi_S>)
                        / (E_ref - <Phi_S|H|Phi_S>/..)
"""

import json
import sys
from pathlib import Path

import numpy as np

set_dir, cache = Path(sys.argv[1]), Path(sys.argv[2])
m = np.load(set_dir / 'matrices_2N.npz')
f = np.load(set_dir / 'fci_overlaps.npz')
e_fci = np.load(cache)['e']
S, H, labels = m['S'], m['H'], [str(l) for l in m['labels']]
n = len(labels)
ov = f['ov_fci']


def rq(v):
    return (v @ H @ v) / (v @ S @ v)


chans = {'GS': [(0, 1.0)]}
for k, l in enumerate(labels):
    if l.endswith('_a') and l[:-2] + '_b' in labels:
        chans[l[:-2]] = [(k, 1.0), (labels.index(l[:-2] + '_b'), 1.0)]
out = []
for name, terms in chans.items():
    best = None
    for sign in (1.0,) if name == 'GS' else (1.0, -1.0):
        phi = np.zeros(2 * n)
        for j, (k, c) in enumerate(terms):
            phi[k] = c * (sign if j else 1.0)
        w = (ov @ phi) ** 2 / (phi @ S @ phi)
        if best is None or w.sum() > best[1].sum():
            best = (phi, w)
    phi, w = best
    psi = phi.copy()
    psi[n:] = phi[:n]
    e_phi, e_psi = rq(phi), rq(psi)
    e_ref = (w * e_fci).sum() / w.sum()
    out.append(
        dict(
            channel=name,
            w_singlet=float(w.sum()),
            root=int(np.argmax(w)),
            corr_psi=float(e_psi - e_phi),
            corr_ref=float(e_ref - e_phi),
            frac=float((e_psi - e_phi) / (e_ref - e_phi)),
            d_abs_eV=float((e_psi - e_ref) * 27.211386245988),
        )
    )
    print(
        f'{name:8s} w {w.sum():.2f} root {np.argmax(w)}  corr psi {e_psi - e_phi:+.4f}  ref {e_ref - e_phi:+.4f}  '  # noqa: E501
        f'frac {out[-1]["frac"]:.2f}  E_psi-E_ref {out[-1]["d_abs_eV"]:+.3f} eV'
    )
(
    set_dir.parent.parent.parent / 'demo' / 'diag_psi' / f'{set_dir.parent.name}-{set_dir.name}-channels.json'
).write_text(json.dumps(out, indent=1))
