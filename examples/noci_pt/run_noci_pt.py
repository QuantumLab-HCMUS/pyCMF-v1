"""NOCI over first-order correlated state functions for one molecule.

usage:
  python examples/noci_pt/run_noci_pt.py NOCI_DIR CONFIG OUT [--no-qq] [--matching matching.json]
                                [--oracle ORACLE_DIR] [--c-os X --c-ss Y] [--reuse]

NOCI_DIR  directory with basis_orbitals.npz (pyCMF NOCI driver or examples/noci_pt/make_basis.py)
CONFIG    input.json with the pyscf molecule (and 'method', 'c_os', 'lindep')
OUT       output directory: matrices_wick.npz, results.json
--no-qq   skip the second-order QQ block: only bare, ovl_sym, pt2_half, pt2_ovl (much cheaper)
--matching  CC3 states assigned to ovl_sym roots (benchmark matcher output) -> errors vs CC3
--oracle  directory of oracle_fci.py output -> element-wise check of the matrices and errors vs FCI
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from pycmf.mol.noci_pt import driver, models, wick_pair  # noqa: E402


def circle_fraction(mol, states):
    """Fraction of pairs I<J with a singular value of the occupied overlap below 1e-2 in some spin."""
    sys_ = wick_pair.System.__new__(wick_pair.System)
    sys_.S = mol.intor_symmetric('int1e_ovlp')
    n = len(states)
    hits = [
        any(x is not None for x in wick_pair._singular_columns(sys_, states[i], states[j], 1e-2))
        for i in range(n)
        for j in range(i + 1, n)
    ]
    return float(np.mean(hits)) if hits else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('noci_dir', type=Path)
    ap.add_argument('config', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--no-qq', action='store_true')
    ap.add_argument('--matching', type=Path)
    ap.add_argument('--oracle', type=Path)
    ap.add_argument('--c-os', type=float)
    ap.add_argument('--c-ss', type=float)
    ap.add_argument('--reuse', action='store_true', help='reuse OUT/matrices_wick.npz if present')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg, mol, states, meta = driver.load(a.config, a.noci_dir, a.c_os, a.c_ss)
    n = len(states)
    lindep = cfg.get('lindep', 1e-7)
    driver.log(f'{cfg.get("system", "")}: {n} determinants, nao {mol.nao}, nelec {mol.nelec}, {meta}')
    mat = a.out / 'matrices_wick.npz'
    if a.reuse and mat.exists():
        z = np.load(mat)
        S, H, M = z['S'], z['H'], z['M']
    else:
        t0 = time.time()
        S, H, M = wick_pair.build_matrices(
            wick_pair.System(mol), states, qq=not a.no_qq, log=driver.log if n > 20 else None
        )
        driver.log(f'matrices: {time.time() - t0:.0f} s')
        np.savez_compressed(
            mat,
            S=S,
            H=H,
            M=M,
            labels=[s.label for s in states],
            energies=[s.energy for s in states],
            **{k: v for k, v in meta.items() if k != 'method'},
        )
    energies = np.array([s.energy for s in states])
    res_circle = circle_fraction(mol, states)
    driver.log(f'pairs evaluated on the circle (zero or near-zero overlap): {100 * res_circle:.0f}%')
    names = list(models.MODELS) if not a.no_qq else ['bare', 'ovl_sym', 'pt2_half', 'pt2_ovl']
    res = dict(system=cfg.get('system'), ndet=n, **meta, qq=not a.no_qq, circle_fraction=res_circle)

    if a.oracle:
        o = np.load(a.oracle / 'matrices_2N.npz')
        sl = {'P': slice(0, n), 'Q': slice(n, 2 * n)}
        chk = {}
        for x, A, B in (('S', S, o['S']), ('H', H, o['H']), ('M', M, o['M'])):
            for blk in ('PP', 'PQ', 'QP', 'QQ'):
                if a.no_qq and blk == 'QQ':
                    continue
                d = abs(A[..., sl[blk[0]], sl[blk[1]]] - B[..., sl[blk[0]], sl[blk[1]]]).max()
                chk[f'{x}{blk}'] = float(d)
        res['oracle_check'] = chk
        driver.log('max |Wick - FCI oracle| per block:', ' '.join(f'{k} {v:.1e}' for k, v in chk.items()))
        if max(chk.values()) > 1e-8:
            driver.log('WARNING: matrices differ from the oracle: wrong amplitude scaling (--c-os/--c-ss)?')
            res['oracle_mismatch'] = True
        f = np.load(a.oracle / 'fci_overlaps.npz')
        rows = []
        ev = {
            nm: models.evaluate(
                nm,
                np.nan_to_num(S),
                H,
                M,
                energies,
                f['ov_fci'],
                f['fci_e_eV'],
                f['fci_mu'],
                f['fci_s2'],
                lindep,
            )
            for nm in names
        }
        for g in models.fci_groups(f['fci_e_eV'], f['fci_s2']):
            r0 = next(r for r in ev[names[0]]['rows'] if r['fci_roots'] == g)
            row = dict(states=[f'FCI{g}'], fci_e=r0['fci_e'], fci_mu=r0['fci_mu'], models={})
            for nm in names:
                r = next(r for r in ev[nm]['rows'] if r['fci_roots'] == g)
                row['models'][nm] = dict(e=r['e'], mu=r['mu'], proj=r['overlap2'])
            if row['models']['ovl_sym']['proj'] > 0.5:  # states the determinant basis describes
                rows.append(row)
        print('\nErrors vs FCI (eV / e a0)')
        res['fci_rows'] = rows
        res['fci_mae'] = driver.print_table(rows, names, ref='fci')

    if a.matching:
        groups = driver.cc3_groups(a.matching)
        rows = driver.compare_cc3(S, H, M, energies, lindep, groups, names)
        dev = max(abs(r['models']['ovl_sym']['e'] - r['archived_ovl_sym_e']) for r in rows)
        driver.log(f'ovl_sym vs archived benchmark NOCI energies: max |dE| = {dev:.1e} eV')
        print('\nErrors vs CC3 (eV / e a0)')
        res['cc3_rows'] = rows
        res['cc3_mae'] = driver.print_table(rows, names, ref='cc3')
        res['ovl_sym_vs_archived_max_dE'] = dev
    (a.out / 'results.json').write_text(json.dumps(res, indent=1))
    driver.log('done')


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
