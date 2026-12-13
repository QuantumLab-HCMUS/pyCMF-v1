"""NOCI over the exact OBMP2 state functions e^{T_I - T_I^dag} Phi_I versus its truncations (FCI space).

usage: exact_exp.py NOCI_DIR CONFIG FCI_CACHE OUT

NOCI_DIR must hold fci_overlaps.npz and matrices_2N.npz from oracle_fci.py (same FCI cache), which are
used to check the vectors built here.  Models compared (all vs FCI):
    ovl_sym   current NOCI over Phi_I
    psi       Phi + T Phi                       (first order, = Wick engine 'psi')
    psi_norm  (1 - n/2) Phi + T Phi             (n = |T Phi|^2)
    psi2      (1 - n/2) Phi + T Phi + T^2 Phi/2 (e^A to second order)
    exp       e^A Phi                           (exact)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from pycmf.mol.noci_pt import driver, exp_fci, fci_check, models  # noqa: E402


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def main():
    noci_dir, config, cache, out = map(Path, sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    cfg, mol, states, scal = driver.load(config, noci_dir)
    z = np.load(cache)
    c0, v_fci = z['mo_coeff'], z['v'].reshape(len(z['v']), -1)
    f = np.load(noci_dir / 'fci_overlaps.npz')
    ref = np.load(noci_dir / 'matrices_2N.npz')
    n = len(states)
    lindep = float(f['lindep'])
    log(f'{cfg["system"]} {noci_dir.name}: {n} states, scaling {scal}, FCI dim {v_fci.shape[1]}')

    fam = {k: [] for k in ('phi', 't1', 't2', 'exp')}
    info = []
    for k, st in enumerate(states):
        v = exp_fci.state_vectors(mol, st, c0)
        for key in fam:
            fam[key].append(v[key])
        info.append(
            dict(
                label=st.label, n_t1=v['norm_t1'], norm_exp=v['norm_exp'], c_ref=v['c_ref'], nterm=v['nterm']
            )
        )
        if k % 10 == 0:
            log(
                f'state {k}: |T Phi|^2 {v["norm_t1"]:.4f}  <Phi|e^A Phi> {v["c_ref"]:.6f}  terms {v["nterm"]}'
            )
    fam = {k: np.array(x) for k, x in fam.items()}

    # checks against the oracle (independent construction of Phi and T Phi)
    V2 = np.vstack([fam['phi'], fam['t1']])
    S2 = V2 @ V2.T
    checks = dict(
        dS_2N=float(abs(S2 - ref['S']).max()),
        d_ov_fci=float(abs(v_fci @ V2.T - f['ov_fci']).max()),
        max_norm_exp_dev=float(max(abs(i['norm_exp'] - 1) for i in info)),
    )
    log('checks vs oracle:', checks)

    nq = np.diag(S2)[n:]
    funcs = {
        'psi': fam['phi'] + fam['t1'],
        'psi_norm': (1 - 0.5 * nq)[:, None] * fam['phi'] + fam['t1'],
        'psi2': (1 - 0.5 * nq)[:, None] * fam['phi'] + fam['t1'] + fam['t2'],
        'exp': fam['exp'],
    }
    res = dict(system=cfg['system'], set=noci_dir.name, scaling=scal, checks=checks, states=info, models={})
    ev = {
        'ovl_sym': models.evaluate(
            'ovl_sym',
            ref['S'],
            ref['H'],
            ref['M'],
            ref['energies'],
            f['ov_fci'],
            f['fci_e_eV'],
            f['fci_mu'],
            f['fci_s2'],
            lindep,
        )
    }
    # Wick-engine style psi_norm from the 2N matrices (must equal the FCI-space psi_norm below)
    ev['psi_norm_2N'] = models.evaluate(
        'psi_norm',
        ref['S'],
        ref['H'],
        ref['M'],
        ref['energies'],
        f['ov_fci'],
        f['fci_e_eV'],
        f['fci_mu'],
        f['fci_s2'],
        lindep,
    )
    for name, V in funcs.items():
        S, H, M = fci_check.exact_matrices(mol, V, c0)
        ev[name] = models.evaluate(
            'ext', S, H, M, ref['energies'], v_fci @ V.T, f['fci_e_eV'], f['fci_mu'], f['fci_s2'], lindep
        )
        ev[name]['model'] = name
        log(name, 'E0 %.6f' % ev[name]['e0'])
    names = list(ev)
    rows = []
    print(f'{"FCI group":14s} {"E_FCI":>7s} {"mu_FCI":>7s} ' + ' '.join(f'{m:>15s}' for m in names))
    for i, g in enumerate(models.fci_groups(f['fci_e_eV'], f['fci_s2'])):
        r = {m: ev[m]['rows'][i] for m in names}
        r0 = r[names[0]]
        rows.append(
            dict(
                fci_roots=g,
                fci_e=r0['fci_e'],
                fci_mu=r0['fci_mu'],
                models={m: dict(e=r[m]['e'], mu=r[m]['mu'], overlap2=r[m]['overlap2']) for m in names},
            )
        )
        print(
            f'{str(g):14s} {r0["fci_e"]:7.3f} {r0["fci_mu"]:7.3f} '
            + ' '.join(f'{r[m]["e"] - r0["fci_e"]:+7.3f}/{r[m]["mu"] - r0["fci_mu"]:+6.3f}' for m in names)
        )
    good = [x for x in rows if x['models']['ovl_sym']['overlap2'] > 0.5]
    mae = {
        m: dict(
            e=float(np.mean([abs(x['models'][m]['e'] - x['fci_e']) for x in good])),
            mu=float(np.mean([abs(x['models'][m]['mu'] - x['fci_mu']) for x in good])),
        )
        for m in names
    }
    print(
        f'MAE over {len(good)} groups (ovl_sym overlap > 0.5): '
        + '  '.join(f'{m} {v["e"]:.3f}/{v["mu"]:.3f}' for m, v in mae.items())
    )
    res.update(rows=rows, mae=mae, e0={m: ev[m]['e0'] for m in names})
    (out / 'exact_exp.json').write_text(json.dumps(res, indent=1))
    log('done')


if __name__ == '__main__':
    main()
