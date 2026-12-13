"""Prototype: NOCI between first-order correlated state-specific wavefunctions, tested exactly in FCI space.

For a small system (BH/cc-pVDZ: 19 orbitals, 3a+3b electrons, ~9.4e5 determinants) every NOCI basis
determinant Phi_I (saved in basis_orbitals.npz) and its first-order OBMP2 wavefunction
Psi1_I = T2^(I) Phi_I (amplitudes from pyCMF's own make_amplitudes, canonical orbitals of the saved
correlated Fock operator) are expanded exactly in one common orthonormal FCI space.  H, S and mu are
then exact, no nonorthogonal Wick theorem is needed.

Models (all solved with pyCMF's canonical-orthogonalization solver, lindep from input.json):
  bare        NOCI over {Phi_I}, physical H                       (validates against pyCMF H_bare)
  ovl_sym     NOCI over {Phi_I}, H_bare + (D_I + D_J) S_IJ / 2     (= the paper's overlap_symmetric)
  psi         NOCI over {Phi_I + Psi1_I}, exact H, S, mu           (variational "NOCI of MP1 states")
  ext         NOCI over {Phi_I} U {Psi1_I} (2N functions)          (flexibility bound of this space)
  1c / 1c+T2  single state-specific function vs ground function (no mixing)
  FCI         exact singlet roots (reference), CC3 from the eT log if given

usage: fci_noci_pt2.py NOCI_DIR CONFIG_JSON OUT_DIR --c-os X --c-ss Y [--fci-cache FILE] [--nroots N]
NOCI_DIR: basis_orbitals.npz (occ_*, optional fock_*), energies_Eh; if fock_* are missing the
          determinants are treated as HF determinants (UHF Fock of each determinant, MP1 amplitudes).
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from pyscf import ao2mo, fci, gto, lib, scf
from pyscf.fci import cistring, direct_spin1

from pycmf.mol import noci, obmp2

HARTREE2EV = 27.211386245988


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def canonical(mol, occ, fock_ao):
    """Full orbital set [occ | vir] that diagonalizes fock_ao inside the occupied and virtual spaces."""
    s = mol.intor_symmetric('int1e_ovlp')
    nao, nocc = occ.shape[0], occ.shape[1]
    occ_saved = occ
    # orthonormalize occupied, build S-orthogonal complement
    w, v = np.linalg.eigh(occ.T @ s @ occ)
    occ = occ @ v @ np.diag(w**-0.5) @ v.T
    proj = np.eye(nao) - occ @ occ.T @ s
    x = proj @ np.linalg.eigh(s)[1] @ np.diag(np.linalg.eigh(s)[0] ** -0.5)
    u, sv, _ = np.linalg.svd(x.T @ s @ x)
    vir = x @ u[:, : nao - nocc] / np.sqrt(sv[: nao - nocc])
    vir = vir @ np.linalg.inv(np.linalg.cholesky(vir.T @ s @ vir)).T
    blocks, energies = [], []
    for c in (occ, vir):
        e, r = np.linalg.eigh(c.T @ fock_ao @ c)
        blocks.append(c @ r)
        energies.append(e)
    # keep the phase of the saved determinant: det(<canonical occ|saved occ>) > 0
    if np.linalg.det(blocks[0].T @ s @ occ_saved) < 0:
        blocks[0][:, 0] *= -1
    c = np.hstack(blocks)
    assert abs(c.T @ s @ c - np.eye(nao)).max() < 1e-8
    off = abs(blocks[0].T @ fock_ao @ blocks[1]).max()
    return c, np.concatenate(energies), off


def string_vectors(x, cols_list, occlst):
    """x: (norb_common, norb_det) overlap.

    For each column set, return the vector over FCI strings of det(x[K, cols]).
    """
    out = np.empty((len(cols_list), len(occlst)))
    for n, cols in enumerate(cols_list):
        sub = x[:, cols][occlst]  # (nstr, nel, nel)
        out[n] = np.linalg.det(sub)
    return out


def correlated_vectors(c_det, nocc, t_blocks, x_of, occlst, with_t2=True):
    """FCI matrices (na_str, nb_str) for Phi and T2 Phi of one UHF-like determinant.

    c_det: [C_alpha, C_beta] canonical [occ|vir]; t_blocks: pyCMF blocks (x, y, t[i,a,j,b], same_spin)."""
    vec = {}
    for s in (0, 1):
        x = x_of(c_det[s])
        no, nv = nocc[s], c_det[s].shape[1] - nocc[s]
        ref = list(range(no))
        cols = [ref]
        singles = [(i, a) for i in range(no) for a in range(nv)]
        for i, a in singles:
            cc = ref.copy()
            cc[i] = no + a
            cols.append(cc)
        doubles = [
            (i, j, a, b)
            for i, j in itertools.combinations(range(no), 2)
            for a, b in itertools.combinations(range(nv), 2)
        ]
        for i, j, a, b in doubles:
            cc = ref.copy()
            cc[i] = no + a
            cc[j] = no + b
            cols.append(cc)
        v = string_vectors(x, cols, occlst[s])
        vec[s] = dict(ref=v[0], singles=v[1 : 1 + len(singles)], doubles=v[1 + len(singles) :], dbl=doubles)
    phi = np.outer(vec[0]['ref'], vec[1]['ref'])
    if not with_t2:
        return phi, None
    psi1 = np.zeros_like(phi)
    for xs, ys, t, same in t_blocks:
        if same:
            tb = t - t.transpose(0, 3, 2, 1)
            amp = np.array([tb[i, a, j, b] for i, j, a, b in vec[xs]['dbl']])
            d = amp @ vec[xs]['doubles']
            psi1 += np.outer(d, vec[1]['ref']) if xs == 0 else np.outer(vec[0]['ref'], d)
        elif xs == 0 and ys == 1:  # (1,0) is the transpose of the same pairs: count once
            no_a, nv_a = t.shape[0], t.shape[1]
            no_b, nv_b = t.shape[2], t.shape[3]
            tm = t.reshape(no_a * nv_a, no_b * nv_b)
            psi1 += vec[0]['singles'].T @ tm @ vec[1]['singles']
    return phi, psi1


def solve(h, s, lindep):
    e, c, nlin = noci.solve(h, s, lindep)
    return e, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('noci_dir', type=Path)
    ap.add_argument('config', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--c-os', type=float, required=True)
    ap.add_argument('--c-ss', type=float, required=True)
    ap.add_argument('--fci-cache', type=Path)
    ap.add_argument('--nroots', type=int, default=10)
    ap.add_argument('--max-dets', type=int, default=0, help='debug: use only the first N determinants')
    ap.add_argument('--h-bare', type=Path, help='noci_matrices.npz with H_bare for validation')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(a.config.read_text())
    mol = gto.M(**cfg['molecule'], verbose=0)
    norb, nelec = mol.nao, mol.nelec
    enuc = mol.energy_nuc()

    # common orthonormal basis: RHF canonical orbitals
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    c0 = mf.mo_coeff
    # the FCI cache is only valid in the orbital basis it was computed in (degenerate pi orbitals of the
    # RHF solution can rotate between runs): reuse the cached basis
    if a.fci_cache and a.fci_cache.exists():
        c_cached = np.load(a.fci_cache).get('mo_coeff')
        if c_cached is None:
            raise RuntimeError('FCI cache without mo_coeff: delete it and recompute')
        c0 = c_cached
    s_ao = mol.intor_symmetric('int1e_ovlp')
    x_of = lambda c: c0.T @ s_ao @ c
    h1 = c0.T @ mf.get_hcore() @ c0
    eri = ao2mo.restore(1, ao2mo.kernel(mol, c0), norb)
    h2 = direct_spin1.absorb_h1e(h1, eri, norb, nelec, 0.5)
    dip_ao = -mol.intor_symmetric('int1e_r')  # electronic dipole operator (origin 0)
    dip_mo = [c0.T @ d @ c0 for d in dip_ao]
    nuc_dip = np.einsum('i,ix->x', mol.atom_charges(), mol.atom_coords())
    occlst = [cistring.gen_occslst(range(norb), n) for n in nelec]
    na, nb = len(occlst[0]), len(occlst[1])
    log(f'{cfg["system"]}: norb {norb}, nelec {nelec}, FCI dim {na}x{nb} = {na * nb}')

    # ---- FCI reference (cached)
    if a.fci_cache and a.fci_cache.exists():
        z = np.load(a.fci_cache)
        e_fci, v_fci = z['e'], z['v']
    else:
        cis = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=0, shift=0.5)
        cis.nroots, cis.conv_tol, cis.max_cycle = a.nroots, 1e-9, 300
        e_fci, v_fci = cis.kernel(h1, eri, norb, nelec, ecore=enuc)
        v_fci = np.array(v_fci).reshape(a.nroots, na, nb)
        if a.fci_cache:
            np.savez(a.fci_cache, e=e_fci, v=v_fci, mo_coeff=c0)
    # consistency of (cached) FCI vectors with the current integrals
    for k, v in enumerate(v_fci):
        ek = v.ravel() @ direct_spin1.contract_2e(h2, v, norb, nelec).ravel() + enuc
        if abs(ek - e_fci[k]) > 1e-7:
            raise RuntimeError(f'FCI root {k}: <v|H|v> = {ek:.10f} differs from stored {e_fci[k]:.10f}')
    ss = [fci.spin_op.spin_square0(v, norb, nelec)[0] for v in v_fci]
    log('FCI roots (eV):', np.round((np.array(e_fci) - e_fci[0]) * HARTREE2EV, 3), 'S2', np.round(ss, 3))

    # ---- determinants and first-order wavefunctions
    b = np.load(a.noci_dir / 'basis_orbitals.npz')
    labels = [str(l) for l in b['labels']]
    energies = b['energies_Eh']
    if a.max_dets:
        labels = labels[: a.max_dets]
        energies = energies[: a.max_dets]
    has_fock = 'fock_alpha_0' in b.files
    uhf = scf.UHF(mol)
    mp = obmp2.UOBMP2(uhf)
    mp.c_os, mp.c_ss = a.c_os, a.c_ss
    phis, psi1s, diag = [], [], []
    for k, lab in enumerate(labels):
        occ = [b[f'occ_alpha_{k}'], b[f'occ_beta_{k}']]
        if has_fock:
            fock = [b[f'fock_alpha_{k}'], b[f'fock_beta_{k}']]
        else:
            dm = np.array([o @ o.T for o in occ])
            fock = list(uhf.get_fock(dm=dm))
        cs, es, offs = zip(*[canonical(mol, occ[s], fock[s]) for s in (0, 1)])
        nocc = [occ[0].shape[1], occ[1].shape[1]]
        mp.mo_coeff = list(cs)
        blocks = mp.make_amplitudes(list(es), list(cs), nocc)
        phi, psi1 = correlated_vectors(list(cs), nocc, blocks, x_of, occlst)
        phis.append(phi.ravel())
        psi1s.append(psi1.ravel())
        diag.append(
            dict(
                label=lab,
                max_fock_ov=float(max(offs)),
                norm_phi=float(phi.ravel() @ phi.ravel()),
                norm_psi1=float(psi1.ravel() @ psi1.ravel()),
            )
        )
        if k % 10 == 0:
            log(
                f'det {k}/{len(labels)} {lab}: |Phi|^2={diag[-1]["norm_phi"]:.6f} '
                f'|T2Phi|^2={diag[-1]["norm_psi1"]:.4f}'
            )
    nd = len(labels)
    V = np.array(phis + psi1s)  # (2N, dim)
    del phis, psi1s

    # ---- exact matrices in the 2N space
    log('H and mu matrices')
    HV = np.empty_like(V)
    for k in range(len(V)):
        HV[k] = direct_spin1.contract_2e(h2, V[k], norb, nelec).ravel()
    S2N = V @ V.T
    H2N = V @ HV.T + enuc * S2N
    H2N = 0.5 * (H2N + H2N.T)
    del HV
    M2N = np.empty((3, len(V), len(V)))
    for x in range(3):
        MV = np.array([direct_spin1.contract_1e(dip_mo[x], V[k], norb, nelec).ravel() for k in range(len(V))])
        M2N[x] = 0.5 * (V @ MV.T + MV @ V.T)
    del MV
    np.savez_compressed(
        a.out / 'matrices_2N.npz', S=S2N, H=H2N, M=M2N, labels=np.array(labels), energies=energies
    )

    P = slice(0, nd)
    Q = slice(nd, 2 * nd)
    S_phi, H_phi, M_phi = S2N[P, P], H2N[P, P], M2N[:, P, P]
    checks = {}
    if a.h_bare and a.h_bare.exists():
        z = np.load(a.h_bare)
        n = len(labels)
        checks['max_dH_bare_vs_pycmf'] = float(abs(z['H_bare'][:n, :n] - H_phi).max())
        checks['max_dS_vs_pycmf'] = float(abs(z['S'][:n, :n] - S_phi).max())
        checks['max_dmu_vs_pycmf'] = float(
            abs(z['dipole'][:, :n, :n] - (M_phi + nuc_dip[:, None, None] * S_phi[None])).max()
        )
        log('validation vs pyCMF:', checks)

    # psi basis: Phi + Psi1
    T = np.vstack([np.eye(nd), np.eye(nd)])  # (2N, N)
    S_psi, H_psi = T.T @ S2N @ T, T.T @ H2N @ T
    M_psi = np.einsum('ip,xij,jq->xpq', T, M2N, T)
    shift = energies - np.diag(H_phi)
    H_os = H_phi + 0.5 * (shift[:, None] + shift[None, :]) * S_phi
    lindep = cfg.get('lindep', 1e-7)

    models = {
        'bare': (H_phi, S_phi, M_phi, P),
        'ovl_sym': (H_os, S_phi, M_phi, P),
        'psi': (H_psi, S_psi, M_psi, T),
        'ext': (H2N, S2N, M2N, None),
    }
    fci_mat = v_fci.reshape(len(v_fci), -1)
    ov_fci = fci_mat @ V.T  # (nroots, 2N)
    res = dict(
        system=cfg['system'],
        c_os=a.c_os,
        c_ss=a.c_ss,
        has_fock=has_fock,
        checks=checks,
        fci=dict(e_eV=((np.array(e_fci) - e_fci[0]) * HARTREE2EV).tolist(), s2=[float(x) for x in ss]),
        determinants=diag,
        models={},
    )
    # FCI transition dipoles from the ground root
    mu_fci = []
    for k in range(len(v_fci)):
        d = [
            v_fci[0].ravel() @ direct_spin1.contract_1e(dip_mo[x], v_fci[k], norb, nelec).ravel()
            for x in range(3)
        ]
        mu_fci.append(float(np.linalg.norm(d)))
    res['fci']['mu'] = mu_fci
    res['fci']['f'] = [2 / 3 * e / HARTREE2EV * m**2 for e, m in zip(res['fci']['e_eV'], mu_fci)]

    groups = []
    for r in range(1, len(v_fci)):
        if ss[r] > 0.1:
            continue
        if groups and abs(res['fci']['e_eV'][r] - res['fci']['e_eV'][groups[-1][-1]]) < 1e-3:
            groups[-1].append(r)
        else:
            groups.append([r])
    res['fci']['groups'] = groups
    np.savez_compressed(
        a.out / 'fci_overlaps.npz',
        ov_fci=ov_fci,
        fci_e_eV=np.array(res['fci']['e_eV']),
        fci_mu=np.array(mu_fci),
        fci_s2=np.array(ss),
        nd=nd,
        lindep=lindep,
    )
    for name, (h, s, m, emb) in models.items():
        e, c = solve(h, s, lindep)
        coef = c if name == 'ext' else (c if emb is P else emb @ c)
        if name in ('bare', 'ovl_sym'):
            coef = np.vstack([c, np.zeros_like(c)])
        ov = ov_fci @ coef  # overlap of FCI roots with model roots
        nrm = np.sqrt(np.einsum('pk,pq,qk->k', coef, S2N, coef))
        ov = ov / nrm
        dip = np.einsum('p,xpq,qk->xk', coef[:, 0], M2N, coef) / (nrm[0] * nrm[None, :])
        rows = []
        for g in groups:
            proj = (ov[g] ** 2).sum(axis=0)
            proj[0] = 0
            ks = list(np.argsort(proj)[::-1][: len(g)])
            de = [(e[k] - e[0]) * HARTREE2EV for k in ks]
            mus = [float(np.linalg.norm(dip[:, k])) for k in ks]
            rows.append(
                dict(
                    fci_roots=g,
                    model_roots=[int(k) for k in ks],
                    overlap2=float(np.mean(proj[ks])),
                    gs_overlap2=float(ov[0, 0] ** 2),
                    e=float(np.mean(de)),
                    mu=float(np.sqrt(np.mean(np.square(mus)))),
                    f=float(np.sum([2 / 3 * x / HARTREE2EV * m**2 for x, m in zip(de, mus)])),
                    fci_e=float(np.mean([res['fci']['e_eV'][r] for r in g])),
                    fci_mu=float(np.sqrt(np.mean([mu_fci[r] ** 2 for r in g]))),
                    fci_f=float(np.sum([res['fci']['f'][r] for r in g])),
                )
            )
        res['models'][name] = dict(e_gs=float(e[0]), rows=rows)
        log(
            name,
            'E0 %.6f' % e[0],
            ' '.join(f'[{x["fci_roots"]}:{x["e"]:.3f}/{x["mu"]:.3f} ov{x["overlap2"]:.2f}]' for x in rows),
        )

    # 1c with and without T2: singlet channel function (Phi_a + Phi_b) vs the ground function,
    # Lowdin-orthogonalized 2x2 problem; energies as Rayleigh quotients and as saved state energies
    one_c = {}
    pairs = {}
    for k, lab in enumerate(labels):
        if lab.endswith(('_a', '_b')):
            pairs.setdefault(lab[:-2], {})[lab[-1]] = k
    for name, (S, H, M, ovb) in {
        '1c': (S_phi, H_phi, M_phi, ov_fci[:, P]),
        '1c+T2': (S_psi, H_psi, M_psi, ov_fci[:, P] + ov_fci[:, Q]),
    }.items():
        rows = []
        for ch, ab in pairs.items():
            if set(ab) != {'a', 'b'}:
                continue
            B = np.zeros((nd, 2))
            B[0, 0] = 1
            B[ab['a'], 1] = B[ab['b'], 1] = 1
            sb, hb = B.T @ S @ B, B.T @ H @ B
            w, u = np.linalg.eigh(sb)
            xo = u @ np.diag(w**-0.5) @ u.T
            mu = np.array([(xo @ (B.T @ M[x] @ B) @ xo)[0, 1] for x in range(3)])
            ovs = (ovb @ B[:, 1]) ** 2 / sb[1, 1]
            r = int(np.argmax(ovs))
            rows.append(
                dict(
                    channel=ch,
                    mu=float(np.linalg.norm(mu)),
                    e_rq=float((hb[1, 1] / sb[1, 1] - hb[0, 0] / sb[0, 0]) * HARTREE2EV),
                    e_state=float((energies[ab['a']] - energies[0]) * HARTREE2EV),
                    best_fci_root=r,
                    best_fci_overlap2=float(ovs[r]),
                )
            )
        one_c[name] = rows
    res['one_c'] = one_c
    (a.out / 'result.json').write_text(json.dumps(res, indent=1))
    log('done')


if __name__ == '__main__':
    lib.num_threads(int(__import__('os').environ.get('OMP_NUM_THREADS', '1')))
    main()
