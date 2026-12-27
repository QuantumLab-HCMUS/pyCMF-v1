"""End-to-end run: saved determinants -> 2N matrices (Wick engine) -> all NOCI models -> table.

Reference states can be given in two ways:
  * FCI oracle (small systems): fci_overlaps.npz from oracle_fci.py, matched by subspace projection;
  * CC3 states already assigned to roots of the ovl_sym (overlap_symmetric) model by the benchmark
    matcher (matching.json, rows with 'root' and 'cc3'): every model root is matched by its projection
    onto the span of the assigned ovl_sym roots (degenerate CC3 states are treated as one group).
"""

import json
import time
from pathlib import Path

import numpy as np
from pyscf import gto

from . import amplitudes, models

HARTREE2EV = models.HARTREE2EV
SCALING = {'O2BMP2': (1.2, 0.0), 'OBMP2': (1.0, 1.0), 'HF': (1.0, 1.0)}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def load(config, noci_dir, c_os=None, c_ss=None):
    cfg = json.loads(Path(config).read_text())
    mol = gto.M(**cfg['molecule'], verbose=0)
    b = np.load(Path(noci_dir) / 'basis_orbitals.npz')
    method = cfg.get('method', 'O2BMP2') if 'fock_alpha_0' in b.files else 'HF'
    # a data set with several orbital sets sharing one input.json (data/BH-VDZ) lists the scaling of
    # each set in amplitude_scaling.json next to the set directories
    scal = Path(noci_dir).parent / 'amplitude_scaling.json'
    if c_os is None and scal.exists():
        tab = json.loads(scal.read_text())
        if Path(noci_dir).name in tab:
            c_os, c_ss = tab[Path(noci_dir).name]['c_os'], tab[Path(noci_dir).name]['c_ss']
            method = {(1.2, 0.0): 'O2BMP2'}.get((c_os, c_ss), 'OBMP2' if 'fock_alpha_0' in b.files else 'HF')
    if c_os is None:
        c_os, c_ss = SCALING[method]
        if method == 'O2BMP2':
            c_os = cfg.get('c_os', c_os)
    states = amplitudes.load_state_functions(mol, Path(noci_dir) / 'basis_orbitals.npz', c_os, c_ss)
    return cfg, mol, states, dict(method=method, c_os=c_os, c_ss=c_ss)


def model_roots(name, S, H, M, energies, lindep):
    """Eigenpairs of a model, embedded in the 2N space, with transition dipoles from root 0."""
    h, s, m, emb = models.build(name, S, H, M, energies)
    e, c = models.solve(h, s, lindep)
    dip = np.einsum('p,xpq,qk->xk', c[:, 0], m, c)
    return e, emb @ c, dip


def _proj(S, ref, vec):
    """Projection of each column of vec onto span(ref) in the S metric (ref S-orthonormalized)."""
    Sr = np.nan_to_num(S)
    g = ref.T @ Sr @ ref
    w, u = np.linalg.eigh(g)
    ref = ref @ u @ np.diag(w**-0.5) @ u.T
    ov = ref.T @ Sr @ vec
    nrm = np.einsum('pk,pq,qk->k', vec, Sr, vec)
    return (ov**2).sum(axis=0) / nrm


def cc3_groups(matching, tol_eV=5e-3):
    rows = [r for r in json.loads(Path(matching).read_text())['rows'] if r.get('root') is not None]
    rows.sort(key=lambda r: r['cc3']['e'])
    groups = []
    for r in rows:
        if groups and abs(r['cc3']['e'] - groups[-1][-1]['cc3']['e']) < tol_eV:
            groups[-1].append(r)
        else:
            groups.append([r])
    return groups


def compare_cc3(S, H, M, energies, lindep, groups, names):
    """Rows: one per CC3 group, model E (mean) and |mu| (rms) of the matched roots."""
    e_ref, c_ref, _ = model_roots('ovl_sym', S, H, M, energies, lindep)
    out = []
    res = {n: model_roots(n, S, H, M, energies, lindep) for n in names}
    for g in groups:
        ref = c_ref[:, [r['root'] for r in g]]
        row = dict(
            states=[r['state'] for r in g],
            cc3_e=float(np.mean([r['cc3']['e'] for r in g])),
            cc3_mu=float(np.sqrt(np.mean([r['cc3']['mu'] ** 2 for r in g]))),
            archived_ovl_sym_e=float(np.mean([r['noci']['e'] for r in g])),
            models={},
        )
        for n, (e, c, dip) in res.items():
            p = _proj(S, ref, c)
            p[0] = 0
            ks = list(np.argsort(p)[::-1][: len(g)])
            row['models'][n] = dict(
                roots=[int(k) for k in ks],
                proj=float(np.mean(p[ks])),
                e=float(np.mean([(e[k] - e[0]) * HARTREE2EV for k in ks])),
                mu=float(np.sqrt(np.mean([np.linalg.norm(dip[:, k]) ** 2 for k in ks]))),
            )
        out.append(row)
    return out


def print_table(rows, names, ref='cc3'):
    head = f'{"state":22} {"ref E":>7} {"ref|mu|":>7} ' + ' '.join(f'{n:>15}' for n in names)
    print(head)
    print(f'{"":38} ' + ' '.join(f'{"dE / dmu":>15}' for _ in names))
    err = {n: [] for n in names}
    for r in rows:
        cells = []
        for n in names:
            m = r['models'][n]
            de, dm = m['e'] - r[f'{ref}_e'], m['mu'] - r[f'{ref}_mu']
            err[n].append((de, dm))
            cells.append(f'{de:+7.3f}/{dm:+6.3f}' + ('*' if m['proj'] < 0.5 else ' '))
        print(
            f'{",".join(r["states"]):22} {r[f"{ref}_e"]:7.3f} {r[f"{ref}_mu"]:7.3f} '
            + ' '.join(f'{c:>15}' for c in cells)
        )
    print(
        f'{"MAE":38} '
        + ' '.join(
            f'{np.mean([abs(a) for a, _ in err[n]]):7.3f}/{np.mean([abs(b) for _, b in err[n]]):6.3f} '
            for n in names
        )
    )
    print('(* projection of the model root on the reference span < 0.5)')
    return {
        n: dict(mae_e=float(np.mean([abs(a) for a, _ in v])), mae_mu=float(np.mean([abs(b) for _, b in v])))
        for n, v in err.items()
    }
