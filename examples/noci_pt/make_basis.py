"""Build a NOCI determinant basis for a new molecule with pyCMF.

usage:
  python examples/noci_pt/make_basis.py OUT --atom "O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469" \
         --basis 6-31g [--unit Angstrom] [--method O2B|OB|HF] [--nchannels 6] [state types]

State types (default: valence singles, ground state + alpha/beta determinant of every channel):
  --doubles N         add the closed-shell doubles i^2 -> a^2 of the first N channels
  --open-doubles      with --doubles, also the open-shell doubles (i -> a, j -> b) of those channels
                      (four Ms = 0 determinants per pair)
  --core O,C          core excitations (XAS): channels from the 1s hole of these elements (or atom
                      indices) to the lowest --core-virtuals virtuals instead of the valence channels
  --ct D1,D2 A1,A2    charge-transfer channels: hole on the donor atoms, particle on the acceptor atoms
                      (element symbols or atom indices); --ct-both adds acceptor -> donor
  --triplet           Ms = 1 triplets (beta hole -> alpha particle) of the channels, without the ground
                      state; input.json then has spin 2.  Excitation energies are measured from the
                      ground state of a separate Ms = 0 run.

Writes OUT/basis_orbitals.npz (labels, energies_Eh, occ_alpha_k, occ_beta_k and, for correlated
methods, fock_alpha_k, fock_beta_k: the same format as the benchmark NOCI driver) and OUT/input.json.
Valence channels are the lowest HF orbital-gap single excitations (pycmf.mol.excited.select_channels).
Single excitations are kept only when the alpha and the beta determinant both converged.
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


def _atoms(spec):
    return [int(x) if x.lstrip('-').isdigit() else x for x in spec.split(',') if x]


def select(mf, a):
    """Singles channels, extra configurations (label, moves) and all channels of the state types."""
    if a.core:
        channels = excited.select_core_channels(mf, _atoms(a.core), nvirt=a.core_virtuals)
    elif a.ct:
        channels = excited.select_ct_channels(
            mf, _atoms(a.ct[0]), _atoms(a.ct[1]), a.nchannels, both_directions=a.ct_both
        )
    else:
        channels = excited.select_channels(mf, a.nchannels)
    if not channels:
        raise RuntimeError('no channel selected')
    if a.triplet:
        return [], excited.triplet_configurations(channels), channels
    configs = []
    if a.doubles:
        configs = [c[:2] for c in excited.double_configurations(mf, channels[: a.doubles], a.open_doubles)]
    return channels, configs, channels


def paired_singles(labels, channels):
    """Single-excitation labels whose alpha and beta partners are both present."""
    avail = set(labels)
    out = set()
    for h, p, *_ in channels:
        pair = {excited.channel_label(h, p, 0), excited.channel_label(h, p, 1)}
        if pair <= avail:
            out |= pair
    return out


def build_hf(mf, channels, configs, with_gs):
    """MOM-UHF determinants (no correlation)."""
    labels, dets = [], []
    if with_gs:
        labels.append('GS')
        dets.append(noci.Determinant([mf.mo_coeff[s][:, mf.mo_occ[s] > 0.5] for s in (0, 1)], mf.e_tot, 'GS'))
    for lab, moves in excited.single_configurations(channels) + list(configs):
        moves = excited._moves(moves)
        if len(moves) == 1 and moves[0][1] == moves[0][3]:
            m = excited.mom_excitation(mf, moves[0][0], moves[0][2], moves[0][1])
        else:
            m = excited.mom_configuration(mf, moves)
        if m.converged:
            labels.append(lab)
            dets.append(noci.Determinant([m.mo_coeff[x][:, m.mo_occ[x] > 0.5] for x in (0, 1)], m.e_tot, lab))
    return labels, dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--atom', required=True)
    ap.add_argument('--basis', required=True)
    ap.add_argument('--unit', default='Angstrom')
    ap.add_argument('--method', default='O2B', choices=list(C))
    ap.add_argument('--nchannels', type=int, default=6)
    ap.add_argument('--lindep', type=float, default=1e-7)
    ap.add_argument('--doubles', type=int, default=0)
    ap.add_argument('--open-doubles', action='store_true')
    ap.add_argument('--core')
    ap.add_argument('--core-virtuals', type=int, default=8)
    ap.add_argument('--ct', nargs=2, metavar=('DONOR', 'ACCEPTOR'))
    ap.add_argument('--ct-both', action='store_true')
    ap.add_argument('--triplet', action='store_true')
    a = ap.parse_args()
    if a.core and a.ct:
        ap.error('--core and --ct exclude each other')
    a.out.mkdir(parents=True, exist_ok=True)
    molkw = dict(atom=a.atom, basis=a.basis, unit=a.unit, charge=0, spin=0, symmetry=False, cart=False)
    mol = gto.M(**molkw, verbose=0)
    mf = scf.UHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-10, 1e-7, 1000
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('ground-state UHF not converged')
    singles, configs, channels = select(mf, a)
    with_gs = not a.triplet
    if a.method == 'HF':
        labels, dets = build_hf(mf, singles, configs, with_gs)
    else:
        method = functools.partial(pycmf.O2BMP2, c_os=1.2) if a.method == 'O2B' else pycmf.OBMP2
        labels, dets = noci.make_basis(
            mf,
            singles,
            method=method,
            spins=(0, 1),
            skip_unconverged=True,
            accept_grad=1e-5,
            configurations=configs,
            include_gs=with_gs,
            conv_tol=1e-10,
            conv_tol_grad=1e-7,
            max_cycle=1000,
        )
    single_labels = {lab for lab, _ in excited.single_configurations(singles)}
    keep = paired_singles(labels, singles) | {'GS'} | {lab for lab in labels if lab not in single_labels}
    sel = [(lab, d) for lab, d in zip(labels, dets) if lab in keep]
    labels = [lab for lab, _ in sel]
    dets = noci.NOCI([d for _, d in sel], labels).determinants
    data = {'labels': np.array(labels), 'energies_Eh': np.array([d.e_tot for d in dets])}
    for k, d in enumerate(dets):
        data[f'occ_alpha_{k}'], data[f'occ_beta_{k}'] = d.occ_coeff
        if d.fock_ao is not None:
            data[f'fock_alpha_{k}'], data[f'fock_beta_{k}'] = d.fock_ao
    np.savez_compressed(a.out / 'basis_orbitals.npz', **data)
    c_os, c_ss = C[a.method]
    if a.triplet:
        molkw['spin'] = 2
    cfg = dict(
        system=a.out.name,
        molecule=molkw,
        method={'O2B': 'O2BMP2', 'OB': 'OBMP2', 'HF': 'HF'}[a.method],
        c_os=c_os,
        c_ss=c_ss,
        lindep=a.lindep,
        channels=[[h, p] for h, p, *_ in channels],
        state_types=dict(
            core=a.core,
            ct=a.ct,
            ct_both=a.ct_both,
            doubles=a.doubles,
            open_doubles=a.open_doubles,
            triplet=a.triplet,
        ),
    )
    (a.out / 'input.json').write_text(json.dumps(cfg, indent=1))
    print(f'{len(labels)} determinants: {labels}')


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
