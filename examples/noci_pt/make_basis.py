"""Build a NOCI determinant basis for a new molecule with pyCMF (ground state + alpha/beta pairs).

usage:
  python examples/noci_pt/make_basis.py OUT --atom "O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469" \
         --basis 6-31g [--unit Angstrom] [--method O2B|OB|HF] [--nchannels 6]

Writes OUT/basis_orbitals.npz (labels, energies_Eh, occ_alpha_k, occ_beta_k and, for correlated
methods, fock_alpha_k, fock_beta_k: the same format as the benchmark NOCI driver) and OUT/input.json.
Channels are the lowest HF orbital-gap single excitations (pycmf.mol.excited.select_channels); only
channels whose alpha and beta determinants both converged are kept.
"""

import argparse
import functools
import json
import os
from pathlib import Path

import numpy as np
from pyscf import gto, scf

import pycmf
from pycmf.mol import excited, noci

C = {'O2B': (1.2, 0.0), 'OB': (1.0, 1.0), 'HF': (1.0, 1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--atom', required=True)
    ap.add_argument('--basis', required=True)
    ap.add_argument('--unit', default='Angstrom')
    ap.add_argument('--method', default='O2B', choices=list(C))
    ap.add_argument('--nchannels', type=int, default=6)
    ap.add_argument('--lindep', type=float, default=1e-7)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    molkw = dict(atom=a.atom, basis=a.basis, unit=a.unit, charge=0, spin=0, symmetry=False, cart=False)
    mol = gto.M(**molkw, verbose=0)
    mf = scf.UHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-10, 1e-7, 1000
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('ground-state UHF not converged')
    channels = excited.select_channels(mf, a.nchannels)
    if a.method == 'HF':
        labels, dets = (
            ['GS'],
            [noci.Determinant([mf.mo_coeff[s][:, mf.mo_occ[s] > 0.5] for s in (0, 1)], mf.e_tot, 'GS')],
        )
        for h, p, _ in channels:
            pair = []
            for s in (0, 1):
                m = excited.mom_excitation(mf, h, p, s)
                if m.converged:
                    pair.append(
                        (
                            excited.channel_label(h, p, s),
                            noci.Determinant([m.mo_coeff[x][:, m.mo_occ[x] > 0.5] for x in (0, 1)], m.e_tot),
                        )
                    )
            if len(pair) == 2:
                for lab, d in pair:
                    d.label = lab
                    labels.append(lab)
                    dets.append(d)
    else:
        method = functools.partial(pycmf.O2BMP2, c_os=1.2) if a.method == 'O2B' else pycmf.OBMP2
        labs, states = noci.make_basis(
            mf,
            channels,
            method=method,
            spins=(0, 1),
            skip_unconverged=True,
            accept_grad=1e-5,
            conv_tol=1e-10,
            conv_tol_grad=1e-7,
            max_cycle=1000,
        )
        avail = set(labs)
        keep = {'GS'} | {
            excited.channel_label(h, p, s)
            for h, p, _ in channels
            for s in (0, 1)
            if {excited.channel_label(h, p, 0), excited.channel_label(h, p, 1)} <= avail
        }
        sel = [(l, s) for l, s in zip(labs, states) if l in keep]
        labels = [l for l, _ in sel]
        dets = noci.NOCI([s for _, s in sel], labels).determinants
    data = {'labels': np.array(labels), 'energies_Eh': np.array([d.e_tot for d in dets])}
    for k, d in enumerate(dets):
        data[f'occ_alpha_{k}'], data[f'occ_beta_{k}'] = d.occ_coeff
        if d.fock_ao is not None:
            data[f'fock_alpha_{k}'], data[f'fock_beta_{k}'] = d.fock_ao
    np.savez_compressed(a.out / 'basis_orbitals.npz', **data)
    c_os, c_ss = C[a.method]
    cfg = dict(
        system=a.out.name,
        molecule=molkw,
        method={'O2B': 'O2BMP2', 'OB': 'OBMP2', 'HF': 'HF'}[a.method],
        c_os=c_os,
        c_ss=c_ss,
        lindep=a.lindep,
        channels=[[h, p] for h, p, _ in channels],
    )
    (a.out / 'input.json').write_text(json.dumps(cfg, indent=1))
    print(f'{len(labels)} determinants: {labels}')


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
