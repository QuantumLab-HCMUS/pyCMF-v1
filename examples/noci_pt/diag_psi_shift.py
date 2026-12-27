"""Diagonal-shift variants of psi (no new integrals): psi_ovl = psi with the diagonal moved to the saved
OBMP2 state energies, H_IJ + (d_I + d_J) S_IJ / 2, d_I = E_I - H^psi_II / S^psi_II (as ovl_sym does for Phi);
psi_gs = only the GS function shifted (tests the ground-state-imbalance explanation).

usage: diag_psi_shift.py fci SET_DIR | cc3 MATRICES MATCHING
"""

import sys
from pathlib import Path

import numpy as np

from pycmf.mol.noci_pt import driver, models  # noqa: E402

H2EV = models.HARTREE2EV


def variants(S, H, M, energies):
    n = len(energies)
    emb = np.vstack([np.eye(n), np.eye(n)])
    s, h = emb.T @ S @ emb, emb.T @ H @ emb
    m = np.einsum('pi,xpq,qj->xij', emb, M, emb)
    d = energies - np.diag(h) / np.diag(s)
    out = {'psi': (h, s, m)}
    out['psi_ovl'] = (h + 0.5 * (d[:, None] + d[None, :]) * s, s, m)
    dg = np.zeros(n)
    dg[0] = d[0]
    out['psi_gs'] = (h + 0.5 * (dg[:, None] + dg[None, :]) * s, s, m)
    return out, emb


mode = sys.argv[1]
if mode == 'fci':
    d = Path(sys.argv[2])
    z, f = np.load(d / 'matrices_2N.npz'), np.load(d / 'fci_overlaps.npz')
    S, H, M, en = z['S'], z['H'], z['M'], z['energies']
    var, emb = variants(S, H, M, en)
    base = models.evaluate(
        'ovl_sym', S, H, M, en, f['ov_fci'], f['fci_e_eV'], f['fci_mu'], f['fci_s2'], float(f['lindep'])
    )
    good = [i for i, r in enumerate(base['rows']) if r['overlap2'] > 0.5]
    res = {}
    for name, (h, s, m) in var.items():
        ev = models.evaluate(
            'ext', s, h, m, en, f['ov_fci'] @ emb, f['fci_e_eV'], f['fci_mu'], f['fci_s2'], float(f['lindep'])
        )
        rows = [ev['rows'][i] for i in good]
        de = [r['e'] - r['fci_e'] for r in rows]
        dm = [r['mu'] - r['fci_mu'] for r in rows]
        res[name] = dict(de=de, dmu=dm, mae_e=float(np.mean(np.abs(de))), mae_mu=float(np.mean(np.abs(dm))))
        print(
            f'{name:8s} dE '
            + ' '.join(f'{x:+.3f}' for x in de)
            + f'  MAE {res[name]["mae_e"]:.3f}/{res[name]["mae_mu"]:.3f}'
        )
else:
    z = np.load(sys.argv[2])
    S, H, M, en = np.nan_to_num(z['S']), z['H'], z['M'], z['energies']
    groups = driver.cc3_groups(sys.argv[3])
    _, c_ref, _ = driver.model_roots('ovl_sym', S, H, M, en, 1e-7)
    var, emb = variants(S, H, M, en)
    res = {}
    for name, (h, s, m) in var.items():
        e, c = models.solve(h, s, 1e-7)
        dip = np.einsum('p,xpq,qk->xk', c[:, 0], m, c)
        de, dm = [], []
        for g in groups:
            p = driver._proj(S, c_ref[:, [r['root'] for r in g]], emb @ c)
            p[0] = 0
            ks = list(np.argsort(p)[::-1][: len(g)])
            de.append(np.mean([(e[k] - e[0]) * H2EV for k in ks]) - np.mean([r['cc3']['e'] for r in g]))
            dm.append(
                np.sqrt(np.mean([np.linalg.norm(dip[:, k]) ** 2 for k in ks]))
                - np.sqrt(np.mean([r['cc3']['mu'] ** 2 for r in g]))
            )
        res[name] = dict(
            de=[float(x) for x in de],
            dmu=[float(x) for x in dm],
            mae_e=float(np.mean(np.abs(de))),
            mae_mu=float(np.mean(np.abs(dm))),
        )
        print(
            f'{name:8s} dE '
            + ' '.join(f'{x:+.3f}' for x in de)
            + f'  MAE {res[name]["mae_e"]:.3f}/{res[name]["mae_mu"]:.3f}'
        )
