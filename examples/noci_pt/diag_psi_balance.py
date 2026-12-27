"""Diagnostic: is the excitation-energy bias of the 'psi' model a ground/excited correlation imbalance?

usage:
  diag_psi_balance.py fci SET_DIR CONFIG FCI_CACHE OUT [--kappa 1.45,3,6]
  diag_psi_balance.py cc3 MATRICES_NPZ MATCHING CONFIG SET_DIR OUT

fci: SET_DIR holds matrices_2N.npz and fci_overlaps.npz from oracle_fci.py (same FCI cache).
  1. absolute errors E_model - E_FCI of the ground state and of every matched excited group;
  2. per basis function I: correlation of Psi_I = Phi_I + T_I Phi_I on the diagonal,
     <Psi|H|Psi>/<Psi|Psi> - <Phi|H|Phi>, |T_I Phi_I|^2, smallest orbital gaps of fbar_I, the saved
     OBMP2 correlation E_I - <Phi|H|Phi>, and a reference correlation E_ref - <Phi|H|Phi> with
     E_ref = sum_r w_r E_r / sum_r w_r, w_r = <FCI_r|Phi_I>^2 over the computed FCI roots;
  3. scaling T_I -> lambda T_I for all I or only for excited channels (block algebra on the 2N
     matrices: PQ, QP * lambda, QQ * lambda^2), and T_I scaled so that |T_I Phi_I|^2 equals that of GS;
  4. kappa regularization t -> t (1 - exp(-kappa |Delta|))^2 (orbitals unchanged): vectors rebuilt in
     the FCI space (fci_check.embed), first with kappa = inf to check against matrices_2N.npz.
cc3: lambda scans only, errors of excitation energies vs CC3 (matching.json of the benchmark matcher).
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

from pycmf.mol.noci_pt import driver, fci_check, models  # noqa: E402

H2EV = models.HARTREE2EV
LAMBDAS = (0.8, 0.9, 1.0, 1.1)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def psi_emb(n, lam):
    return np.vstack([np.eye(n), np.diag(lam)])


def project(S, H, M, emb):
    return emb.T @ S @ emb, emb.T @ H @ emb, np.einsum('pi,xpq,qj->xij', emb, M, emb)


def variants(labels, nq):
    """name -> per-function lambda vector."""
    n = len(labels)
    exc = np.array([l != 'GS' for l in labels])
    out = {}
    for lam in LAMBDAS:
        out[f'all {lam:.1f}'] = np.full(n, lam)
    for lam in LAMBDAS:
        if lam != 1.0:
            out[f'exc {lam:.1f}'] = np.where(exc, lam, 1.0)
    out['norm=GS'] = np.sqrt(nq[0] / nq)  # |T_I Phi_I|^2 = |T_GS Phi_GS|^2
    return out


# ------------------------------------------------------------------ FCI systems
def fci_eval(S, H, M, energies, ov_fci, f, lindep, emb=None, name='ext'):
    if emb is not None:
        s, h, m = project(S, H, M, emb)
        return models.evaluate(
            'ext', s, h, m, energies, ov_fci @ emb, f['fci_e_eV'], f['fci_mu'], f['fci_s2'], lindep
        )
    return models.evaluate(name, S, H, M, energies, ov_fci, f['fci_e_eV'], f['fci_mu'], f['fci_s2'], lindep)


def summarize(ev, e_fci0, good):
    """Absolute errors (eV) of ground and matched excited groups, plus excitation MAE."""
    d0 = (ev['e0'] - e_fci0) * H2EV
    rows = [ev['rows'][i] for i in good]
    exc = [d0 + r['e'] - r['fci_e'] for r in rows]
    return dict(
        d_gs=d0,
        d_exc=exc,
        mae_e=float(np.mean([abs(r['e'] - r['fci_e']) for r in rows])),
        mae_mu=float(np.mean([abs(r['mu'] - r['fci_mu']) for r in rows])),
        de=[r['e'] - r['fci_e'] for r in rows],
        dmu=[r['mu'] - r['fci_mu'] for r in rows],
        overlap2=[r['overlap2'] for r in rows],
    )


def gaps(st):
    """Smallest single gap per spin and smallest opposite-spin double denominator (Eh)."""
    g = [st.mo_energy[s][st.nocc[s]] - st.mo_energy[s][st.nocc[s] - 1] for s in (0, 1)]
    return min(g), g[0] + g[1]


def regularize(st, kappa):
    s2 = copy.copy(st)
    e = st.mo_energy
    nb = []
    for x, y, t, same in st.blocks:
        no_x, no_y = st.nocc[x], st.nocc[y]
        ei, ea = e[x][:no_x], e[x][no_x:]
        ej, eb = e[y][:no_y], e[y][no_y:]
        d = (
            ea[None, :, None, None]
            + eb[None, None, None, :]
            - ei[:, None, None, None]
            - ej[None, None, :, None]
        )
        nb.append((x, y, t * (1 - np.exp(-kappa * np.abs(d))) ** 2, same))
    s2.blocks = nb
    return s2


def run_fci(a):
    cfg, mol, states, scal = driver.load(a.config, a.set_dir)
    z = np.load(a.cache)
    e_fci, c0, v_fci = z['e'], z['mo_coeff'], z['v'].reshape(len(z['v']), -1)
    f = np.load(a.set_dir / 'fci_overlaps.npz')
    ref = np.load(a.set_dir / 'matrices_2N.npz')
    S, H, M, energies = ref['S'], ref['H'], ref['M'], ref['energies']
    labels = [str(l) for l in ref['labels']]
    n, lindep = len(labels), float(f['lindep'])
    ov = f['ov_fci']
    P, Q = slice(0, n), slice(n, 2 * n)
    log(f'{cfg["system"]} {a.set_dir.name}: N={n}, scaling {scal}')
    res = dict(system=cfg['system'], set=a.set_dir.name, scaling=scal)

    base = fci_eval(S, H, M, energies, ov, f, lindep, name='ovl_sym')
    good = [i for i, r in enumerate(base['rows']) if r['overlap2'] > 0.5]
    res['groups'] = [base['rows'][i]['fci_roots'] for i in good]
    res['fci_e_eV'] = [base['rows'][i]['fci_e'] for i in good]

    # 1. absolute errors
    ev = {'ovl_sym': base, 'psi': fci_eval(S, H, M, energies, ov, f, lindep, emb=psi_emb(n, np.ones(n)))}
    res['absolute'] = {k: summarize(v, e_fci[0], good) for k, v in ev.items()}

    # 2. per-function correlation
    nq = np.diag(S)[Q]
    hpp = np.diag(H)[P]
    hpsi = np.diag(H[P, P] + H[P, Q] + H[Q, P] + H[Q, Q])
    spsi = np.diag(S[P, P] + S[P, Q] + S[Q, P] + S[Q, Q])
    w = ov[:, P] ** 2
    wsum = w.sum(axis=0)
    e_ref = (w * e_fci[:, None]).sum(axis=0) / wsum
    per = []
    for k, st in enumerate(states):
        g1, g2 = gaps(st)
        per.append(
            dict(
                label=labels[k],
                n_t=float(nq[k]),
                gap1=float(g1),
                gap2=float(g2),
                corr_psi=float(hpsi[k] / spsi[k] - hpp[k]),
                corr_obmp2=float(energies[k] - hpp[k]),
                corr_ref=float(e_ref[k] - hpp[k]),
                w_fci=float(wsum[k]),
                root=int(np.argmax(w[:, k])),
            )
        )
    res['per_function'] = per

    # 3. lambda scans
    res['lambda'] = {}
    for name, lam in variants(labels, nq).items():
        r = summarize(fci_eval(S, H, M, energies, ov, f, lindep, emb=psi_emb(n, lam)), e_fci[0], good)
        res['lambda'][name] = r
        log(
            f'{name:10s} dGS {r["d_gs"]:+.3f}  dE '
            + ' '.join(f'{x:+.3f}' for x in r['de'])
            + f'  MAE {r["mae_e"]:.3f}/{r["mae_mu"]:.3f}'
        )

    # 4. kappa regularization (vectors rebuilt in the FCI space)
    res['kappa'] = {}
    for kappa in [np.inf] + a.kappa:
        sts = states if np.isinf(kappa) else [regularize(st, kappa) for st in states]
        V = fci_check.embed(mol, sts, c0)
        Sk, Hk, Mk = fci_check.exact_matrices(mol, V, c0)
        ovk = v_fci @ V.T
        del V
        if np.isinf(kappa):
            chk = dict(dS=float(abs(Sk - S).max()), dH=float(abs(Hk - H).max()), dM=float(abs(Mk - M).max()))
            log('rebuild check vs matrices_2N:', chk)
            res['kappa_check'] = chk
            continue
        r = summarize(
            fci_eval(Sk, Hk, Mk, energies, ovk, f, lindep, emb=psi_emb(n, np.ones(n))), e_fci[0], good
        )
        r['n_t_gs'] = float(np.diag(Sk)[n])
        r['n_t_exc_mean'] = float(np.mean(np.diag(Sk)[n + 1 :]))
        res['kappa'][f'{kappa:g}'] = r
        log(
            f'kappa {kappa:g}: dGS {r["d_gs"]:+.3f}  dE '
            + ' '.join(f'{x:+.3f}' for x in r['de'])
            + f'  MAE {r["mae_e"]:.3f}/{r["mae_mu"]:.3f}  nT GS {r["n_t_gs"]:.3f} exc {r["n_t_exc_mean"]:.3f}'
        )
    return res


# ------------------------------------------------------------------ CC3 systems
def run_cc3(a):
    cfg = json.loads(Path(a.config).read_text())
    z = np.load(a.matrices)
    S, H, M, energies = np.nan_to_num(z['S']), z['H'], z['M'], z['energies']
    labels = [str(l) for l in z['labels']]
    n, lindep = len(labels), cfg.get('lindep', 1e-7)
    groups = driver.cc3_groups(a.matching)
    _, c_ref, _ = driver.model_roots('ovl_sym', S, H, M, energies, lindep)
    nq = np.diag(S)[n:]
    np.load(Path(a.set_dir) / 'basis_orbitals.npz')
    res = dict(system=cfg.get('system'), labels=labels, n_t=nq.tolist(), lambda_={})

    def errors(h, s, m, emb):
        e, c = models.solve(h, s, lindep)
        dip = np.einsum('p,xpq,qk->xk', c[:, 0], m, c)
        vec = emb @ c
        de, dmu, states = [], [], []
        for g in groups:
            p = driver._proj(S, c_ref[:, [r['root'] for r in g]], vec)
            p[0] = 0
            ks = list(np.argsort(p)[::-1][: len(g)])
            de.append(np.mean([(e[k] - e[0]) * H2EV for k in ks]) - np.mean([r['cc3']['e'] for r in g]))
            dmu.append(
                np.sqrt(np.mean([np.linalg.norm(dip[:, k]) ** 2 for k in ks]))
                - np.sqrt(np.mean([r['cc3']['mu'] ** 2 for r in g]))
            )
            states.append(','.join(r['state'] for r in g))
        return dict(
            states=states,
            de=[float(x) for x in de],
            dmu=[float(x) for x in dmu],
            mae_e=float(np.mean(np.abs(de))),
            mae_mu=float(np.mean(np.abs(dmu))),
        )

    h, s, m, emb = models.build('ovl_sym', S, H, M, energies)
    res['ovl_sym'] = errors(h, s, m, emb)
    log(f'ovl_sym    MAE {res["ovl_sym"]["mae_e"]:.3f}/{res["ovl_sym"]["mae_mu"]:.3f}')
    for name, lam in variants(labels, nq).items():
        emb = psi_emb(n, lam)
        s_, h_, m_ = project(S, H, M, emb)
        r = errors(h_, s_, m_, emb)
        res['lambda_'][name] = r
        log(
            f'{name:10s} dE '
            + ' '.join(f'{x:+.3f}' for x in r['de'])
            + f'  MAE {r["mae_e"]:.3f}/{r["mae_mu"]:.3f}'
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('fci')
    p.add_argument('set_dir', type=Path)
    p.add_argument('config', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--kappa', type=lambda s: [float(x) for x in s.split(',')], default=[1.45, 3.0, 6.0])
    p = sub.add_parser('cc3')
    p.add_argument('matrices', type=Path)
    p.add_argument('matching', type=Path)
    p.add_argument('config', type=Path)
    p.add_argument('set_dir', type=Path)
    p.add_argument('out', type=Path)
    a = ap.parse_args()
    res = run_fci(a) if a.mode == 'fci' else run_cc3(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    log('written', a.out)


if __name__ == '__main__':
    main()
