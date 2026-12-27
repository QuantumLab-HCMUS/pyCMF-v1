"""Excited-to-excited transition dipoles (excited-state absorption) of NOCI models vs FCI.

usage: python examples/noci_pt/esa_vs_fci.py DATA_DIR INPUT_JSON [--json out.json]
       DATA_DIR: matrices_2N.npz, fci_overlaps.npz and fci.npz (FCI cache of oracle_fci: e, v, mo_coeff).

For every pair of FCI states (ground state and the singlet groups of models.fci_groups) the model
roots with the largest projection are taken, and |<k|mu|l>| (norm over components; RMS over the
members of degenerate groups) is compared with FCI.  No new FCI run: the cached vectors are used.
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.fci import direct_spin1

from pycmf.mol.noci_pt import models

NOCI = ('bare', 'ovl_sym', 'pt2_half', 'psi', 'ext')


def fci_tdm(mol, z):
    c0, e, v = z['mo_coeff'], z['e'], z['v']
    norb, nelec = mol.nao, mol.nelec
    dip_mo = np.array([c0.T @ d @ c0 for d in -mol.intor_symmetric('int1e_r')])
    n = len(e)
    t = np.zeros((3, n, n))
    for i in range(n):
        for j in range(n):
            t[:, i, j] = np.einsum('xpq,qp->x', dip_mo, direct_spin1.trans_rdm1(v[i], v[j], norb, nelec))
    return t


def pair_norm(t, a, b):
    """RMS over members of groups a, b of |t[:, i, j]|."""
    return float(np.sqrt(np.mean([np.linalg.norm(t[:, i, j]) ** 2 for i in a for j in b])))


def main(data, inp, out=None):
    data = Path(data)
    mol = gto.M(**json.loads(Path(inp).read_text())['molecule'], verbose=0)
    m = np.load(data / 'matrices_2N.npz')
    f = np.load(data / 'fci_overlaps.npz')
    z = np.load(data / 'fci.npz')
    S, H, M = m['S'], m['H'], m['M']
    n = S.shape[0] // 2
    t_fci = fci_tdm(mol, z)
    groups = [[0]] + models.fci_groups(f['fci_e_eV'], f['fci_s2'])
    pairs = list(combinations(range(len(groups)), 2))
    res = dict(
        groups=groups,
        fci={f'{a}-{b}': pair_norm(t_fci, groups[a], groups[b]) for a, b in pairs},
        models={},
    )
    for name in NOCI:
        h, s, mm, emb = models.build(name, S, H, M, m['energies'][:n])
        e, c = models.solve(h, s, float(f['lindep']))
        ov = f['ov_fci'] @ (emb @ c)
        t = models.transition_dipole_matrix(c, mm)
        roots, projs = [], []
        for g in groups:
            p = (ov[g] ** 2).sum(axis=0)
            ks = list(np.argsort(p)[::-1][: len(g)])
            roots.append(ks)
            projs.append(float(np.mean(p[ks])))
        res['models'][name] = dict(
            proj=projs, esa={f'{a}-{b}': pair_norm(t, roots[a], roots[b]) for a, b in pairs}
        )
    print(f'{data.name}: |<k|mu|l>| (a.u.), entries: model - FCI  (* min projection < 0.5)')
    print(f'{"pair":8s} {"FCI":>7s} ' + ' '.join(f'{x:>9s}' for x in NOCI))
    for a, b in pairs:
        key = f'{a}-{b}'
        cells = []
        for name in NOCI:
            r = res['models'][name]
            star = '*' if min(r['proj'][a], r['proj'][b]) < 0.5 else ' '
            cells.append(f'{r["esa"][key] - res["fci"][key]:+8.3f}{star}')
        print(f'{key:8s} {res["fci"][key]:7.3f} ' + ' '.join(cells))
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[sys.argv.index('--json') + 1] if '--json' in sys.argv else None)
