"""Excited-state (permanent) dipoles vs FCI on oracle data: one-configuration RDM1 levels and NOCI models.

usage: python examples/noci_pt/state_dipoles_vs_fci.py DATA_DIR INPUT_JSON [--json out.json]
       DATA_DIR holds matrices_2N.npz (exact S, H, M over [P | Q]), fci_overlaps.npz, basis_orbitals.npz.

Levels (all are mu_k = Tr(D_k mu) for the stated wavefunction of state k, total dipole, a.u., origin 0):
  1c          one determinant Phi_k (largest projection on the FCI state): its determinant density
  1c-SA       spin-adapted pair {Phi_k(a), Phi_k(b)} (same orbital pair, spins exchanged): 2x2 NOCI root
              with the largest FCI projection (open-shell singlet without spin contamination)
  1c+T        Psi_k = Phi_k + T_k Phi_k alone (correlated one-configuration density, no state mixing)
  1c-SA+T     spin-adapted pair of Psi functions
  NOCI models bare, ovl_sym, pt2_half, pt2_ovl, psi, ext (models.evaluate)
FCI permanent dipoles are recomputed with the oracle's setup (RHF orbitals, direct_spin1 with fix_spin
ss=0, conv_tol 1e-9); their excitation energies are checked against fci_overlaps.npz.
"""

import json
import sys
from pathlib import Path

import numpy as np
from pyscf import ao2mo, fci, gto, scf

from pycmf.mol.noci_pt import models

HARTREE2EV = models.HARTREE2EV
NOCI = ('bare', 'ovl_sym', 'pt2_half', 'pt2_ovl', 'psi', 'ext')


def fci_state_dipoles(mol, nroots):
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    c0, norb, nelec = mf.mo_coeff, mol.nao, mol.nelec
    h1 = c0.T @ mf.get_hcore() @ c0
    eri = ao2mo.restore(1, ao2mo.kernel(mol, c0), norb)
    cis = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=0, shift=0.5)
    cis.nroots, cis.conv_tol, cis.max_cycle = nroots, 1e-9, 300
    e, v = cis.kernel(h1, eri, norb, nelec, ecore=mol.energy_nuc())
    dip_mo = np.array([c0.T @ d @ c0 for d in -mol.intor_symmetric('int1e_r')])
    nuc = np.einsum('i,ix->x', mol.atom_charges(), mol.atom_coords())
    mu = np.array([np.einsum('xpq,qp->x', dip_mo, cis.make_rdm1(x, norb, nelec)) + nuc for x in v])
    return np.asarray(e), mu, nuc


def one_config(S, H, M, idx, nuc, ov, with_t):
    """NOCI over the functions idx (Phi_I, or Phi_I + T_I Phi_I with with_t): roots, S-normalized
    coefficients, total state dipoles and overlaps with the FCI roots (ov: raw basis overlaps)."""
    n = S.shape[0] // 2
    cols = list(idx) + ([n + i for i in idx] if with_t else [])
    if with_t:  # Psi_I = Phi_I + T_I Phi_I: combine P and Q columns
        k = len(idx)
        emb = np.vstack([np.eye(k), np.eye(k)])
        sub = lambda X: emb.T @ X[np.ix_(cols, cols)] @ emb
        s, h = sub(S), sub(H)
        m = np.array([sub(x) for x in M])
        ovs = ov[:, cols] @ emb
    else:
        s, h = S[np.ix_(cols, cols)], H[np.ix_(cols, cols)]
        m = M[:, cols][:, :, cols]
        ovs = ov[:, cols]
    e, c = models.solve(h, s, 1e-10)
    return e, c, models.state_dipoles(c, m, nuc), ovs @ c


def main(data, inp, out=None):
    data = Path(data)
    cfg = json.loads(Path(inp).read_text())
    mol = gto.M(**cfg['molecule'], verbose=0)
    m = np.load(data / 'matrices_2N.npz')
    f = np.load(data / 'fci_overlaps.npz')
    S, H, M = m['S'], m['H'], m['M']
    n = S.shape[0] // 2
    labels = [str(x) for x in m['labels']][:n]
    energies = m['energies'][:n]
    lindep = float(f['lindep'])
    e_fci, mu_fci, nuc = fci_state_dipoles(mol, len(f['fci_e_eV']))
    de_fci = (e_fci - e_fci[0]) * HARTREE2EV
    assert np.allclose(de_fci, f['fci_e_eV'], atol=1e-4), (de_fci, f['fci_e_eV'])
    groups = models.fci_groups(f['fci_e_eV'], f['fci_s2'])
    axis = int(np.argmax(abs(mu_fci[0])))
    ov = f['ov_fci']  # <FCI_r | basis function>, basis functions not normalized
    nrm = np.sqrt(np.diag(S))
    ovn = ov / nrm[None, :]
    res = dict(system=cfg.get('system'), data=str(data), axis='xyz'[axis], fci=[], levels={})
    res['fci'] = [dict(roots=[0], e=0.0, dip=mu_fci[0].tolist())] + [
        dict(roots=g, e=float(np.mean(de_fci[g])), dip=mu_fci[g].mean(axis=0).tolist()) for g in groups
    ]
    # one-configuration levels: per FCI state (ground + groups) pick the dominant P function
    for lev, sa, wt in (
        ('1c', False, False),
        ('1c-SA', True, False),
        ('1c+T', False, True),
        ('1c-SA+T', True, True),
    ):
        rows = []
        for st in res['fci']:
            g = st['roots']
            k = int(np.argmax((ovn[g, :n] ** 2).sum(axis=0)))
            idx = [k]
            if sa and labels[k][-2:] in ('_a', '_b'):
                mate = labels[k][:-1] + ('b' if labels[k][-1] == 'a' else 'a')
                if mate in labels:
                    idx.append(labels.index(mate))
            e, c, dip, ovc = one_config(S, H, M, idx, nuc, ov, wt)
            j = int(np.argmax((ovc[g] ** 2).sum(axis=0)))
            rows.append(
                dict(
                    roots=g,
                    basis=[labels[i] for i in idx],
                    dip=dip[:, j].tolist(),
                    proj=float((ovc[g, j] ** 2).sum()),
                )
            )
        res['levels'][lev] = rows
    for name in NOCI:
        r = models.evaluate(
            name,
            S,
            H,
            M,
            energies,
            ov,
            f['fci_e_eV'],
            f['fci_mu'],
            f['fci_s2'],
            lindep,
            nuc_dip=nuc,
            fci_dip=mu_fci,
        )
        rows = [dict(roots=[0], dip=r['dip0'], proj=1.0)] + [
            dict(roots=x['fci_roots'], dip=x['dip'], proj=x['overlap2'], e=x['e']) for x in r['rows']
        ]
        res['levels'][name] = rows
    # table: signed component along the ground-state FCI dipole axis, error vs FCI
    head = f'{"state":10s} {"E_FCI":>6s} {"mu_FCI":>7s} ' + ' '.join(f'{lv:>8s}' for lv in res['levels'])
    print(f'{res["system"]} ({data.name}); dipole component {res["axis"]} (a.u.); entries: model - FCI')
    print(head)
    for i, st in enumerate(res['fci']):
        ref = st['dip'][axis]
        cells = []
        for lv, rows in res['levels'].items():
            x = rows[i]
            cells.append(f'{x["dip"][axis] - ref:+7.3f}' + ('*' if x.get('proj', 1) < 0.5 else ' '))
        print(f'{str(st["roots"]):10s} {st["e"]:6.2f} {ref:+7.3f} ' + ' '.join(f'{c:>8s}' for c in cells))
    print('(* projection of the model state on the FCI state < 0.5)')
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[sys.argv.index('--json') + 1] if '--json' in sys.argv else None)
