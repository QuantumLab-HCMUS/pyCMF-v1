# Copyright 2021-2026 The pyCMF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''
Wannier90 interface and k-to-R Fourier transforms for KOBDF.
EXPERIMENTAL.

Provides:
    - ``run_wannier90``: run pyWannier90 to localise the active orbitals
    - ``k_to_r_one_body``: Fourier transform H(k) → H(R) in the Wannier basis
    - ``k_to_r_two_body``: same for two-body integrals (small active spaces)
    - ``interpolate_bands``: Slater-Koster interpolation H(R) → H(k') on a
      dense k-path, chunked for memory efficiency

The Fourier convention is H(R) = (1/Nk) sum_k exp(-ik·R) H(k) and
H(k') = sum_R exp(ik'·R) H(R), so that back-transforming on the mesh
recovers the input.  The phases use 2π·k·R with k in fractional
coordinates and R in direct lattice vectors.

Ported from pyCMF/OBDF/KROBDF/wannier.py (Thai branch) with adaptations
for the DF 3-index integral architecture of pyCMF-v1.
'''

from __future__ import annotations

import contextlib
import io
import os
import re
import tempfile
from typing import Iterable

import numpy
from pyscf.lib import logger

BOHR_TO_ANG = 0.529177210903

_ANG_MTM_ORBITALS: dict[str, list[str]] = {
    's': ['s'],
    'p': ['pz', 'px', 'py'],
    'd': ['dz2', 'dxz', 'dyz', 'dx2-y2', 'dxy'],
    'f': ['fz3', 'fxz2', 'fyz2', 'fz(x2-y2)', 'fxyz', 'fx(x2-3y2)', 'fy(3x2-y2)'],
    'sp3': ['sp3-1', 'sp3-2', 'sp3-3', 'sp3-4'],
}


# ---------------------------------------------------------------------------
# Wannier90 runner
# ---------------------------------------------------------------------------

def compute_exclude_bands(nmo_total, active_indices):
    '''Band indices (1-based) to exclude from Wannier90.'''
    active_set = {int(i) for i in active_indices}
    return [b + 1 for b in range(int(nmo_total)) if b not in active_set]


def build_w90_keywords(projections=None, exclude_bands=None, num_iter=500,
                       guiding_centres=True, conv_tol=1e-10, conv_window=5,
                       extra_keywords=None):
    '''Assemble the keywords string for Wannier90 input.'''
    lines = [
        f'num_iter : {int(num_iter)}',
        f'guiding_centres : {"true" if guiding_centres else "false"}',
        f'conv_tol : {conv_tol:.1e}',
        f'conv_window : {int(conv_window)}',
    ]
    excl = list(exclude_bands) if exclude_bands is not None else []
    if excl:
        lines.append('exclude_bands : ' + ','.join(str(int(b)) for b in excl))
    if extra_keywords:
        lines.append(extra_keywords.strip())

    if projections is None:
        proj_block = 'random'
    elif isinstance(projections, str):
        stripped = projections.strip()
        if 'begin projections' in stripped.lower():
            return '\n'.join(lines) + '\n' + stripped + '\n'
        parts = [p.strip() for p in re.split(r'[;\n]+', stripped) if p.strip()]
        proj_block = '\n'.join(parts) if parts else 'random'
    else:
        parts = [str(p).strip() for p in projections if str(p).strip()]
        proj_block = '\n'.join(parts) if parts else 'random'

    return '\n'.join(lines) + '\nbegin projections\n' + proj_block + '\nend projections\n'


def run_wannier90(kmf, cell, nk, num_wann, projections=None,
                  exclude_bands=None, workdir=None, num_iter=500,
                  guiding_centres=True, conv_tol=1e-10, conv_window=5,
                  extra_keywords=None, quiet=True):
    '''Run pyWannier90 to find the unitary rotation from Bloch to Wannier
    orbitals.

    Args:
        kmf : PySCF k-point mean-field object (or the ``as_scf()`` object
            of :class:`pycmf.pbc.kobdf.KOBDF`)
        cell : PySCF Cell object
        nk : k-mesh, e.g. [2, 2, 2]
        num_wann : number of Wannier functions
        projections : initial projections for Wannier90, e.g. 'C:sp3'
        exclude_bands : 1-based band indices to exclude
        workdir : directory for Wannier90 files (temporary if None)
        quiet : suppress Wannier90 output

    Returns:
        pywannier90.W90 object with U_matrix, wann_centres, spread
    '''
    import pywannier90

    nk_list = [int(x) for x in nk]
    keywords = build_w90_keywords(projections=projections,
                                  exclude_bands=exclude_bands,
                                  num_iter=num_iter,
                                  guiding_centres=guiding_centres,
                                  conv_tol=conv_tol,
                                  conv_window=conv_window,
                                  extra_keywords=extra_keywords)

    tmp_ctx = tempfile.TemporaryDirectory(prefix='pycmf_w90_') if workdir is None else None
    run_dir = tmp_ctx.name if tmp_ctx is not None else workdir
    os.makedirs(run_dir, exist_ok=True)
    prev_cwd = os.getcwd()
    try:
        os.chdir(run_dir)
        w90 = pywannier90.W90(kmf, cell, nk_list, int(num_wann),
                              other_keywords=keywords)
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                w90.kernel()
        else:
            w90.kernel()
    finally:
        os.chdir(prev_cwd)
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return w90


def bloch_to_wannier_matrix(U_matrix):
    '''Convert U_matrix from Wannier90 (nk, nbands, nwann) to the rotation
    V(k) that transforms from Bloch eigenstates to Wannier functions:
    V(k) = U(k)^T.'''
    U_arr = numpy.asarray(U_matrix, dtype=numpy.complex128)
    return numpy.transpose(U_arr, (0, 2, 1)).copy()


# ---------------------------------------------------------------------------
# Fourier transforms k ↔ R
# ---------------------------------------------------------------------------

def generate_r_grid(nk):
    '''Wigner-Seitz R-vectors for the Born-von Karman supercell.'''
    nkx, nky, nkz = (int(x) for x in nk)
    return [(ix if ix <= nkx // 2 else ix - nkx,
             iy if iy <= nky // 2 else iy - nky,
             iz if iz <= nkz // 2 else iz - nkz)
            for ix in range(nkx)
            for iy in range(nky)
            for iz in range(nkz)]


def k_to_r_one_body(op_k, V_k, kpts, R_phys, lattice_bohr):
    '''Transform a one-body operator from k-space to Wannier R-space.

    Args:
        op_k : (nk, n, n) operator in Bloch eigenstates (e.g. Fock matrix)
        V_k : (nk, n, n) rotation from Bloch to Wannier
        kpts : (nk, 3) Cartesian k-points in 1/Bohr (as ``cell.make_kpts``);
            the phase is exp(i k.R) with R in Bohr
        R_phys : list of (R1, R2, R3) in direct lattice vector units
        lattice_bohr : (3, 3) lattice vectors in Bohr

    Returns:
        op_W_k : (nk, n, n) Wannier-gauge operator at the mesh k-points
        op_R : (nR, n, n) operator in R-space
    '''
    nkpts = len(kpts)
    op_W_k = numpy.array([V_k[k].conj().T @ op_k[k] @ V_k[k]
                          for k in range(nkpts)], dtype=numpy.complex128)
    R_cart = numpy.array([rx * lattice_bohr[0] + ry * lattice_bohr[1] + rz * lattice_bohr[2]
                          for rx, ry, rz in R_phys], dtype=numpy.float64)
    phase = numpy.exp(1j * (numpy.asarray(kpts, dtype=numpy.float64) @ R_cart.T))
    op_R = numpy.einsum('kr,kpq->rpq', phase.conj(), op_W_k) / float(nkpts)
    return op_W_k, op_R


def k_to_r_two_body(h2_k, V_k, kpts, kconserv, R_phys, lattice_bohr):
    '''Transform two-body integrals from k-space to Wannier R-space.

    Args:
        h2_k : (nk, nk, nk, n, n, n, n) active two-electron integrals
        V_k : (nk, n, n) Wannier rotation
        kpts : (nk, 3) Cartesian k-points (1/Bohr), as in k_to_r_one_body
        kconserv : (nk, nk, nk) momentum conservation array
        R_phys, lattice_bohr : as in k_to_r_one_body

    Returns:
        h2_W_k, h2_R
    '''
    nkpts = len(kpts)
    h2_W_k = numpy.zeros_like(h2_k, dtype=numpy.complex128)
    for kp in range(nkpts):
        Vp_c = V_k[kp].conj()
        for kq in range(nkpts):
            Vq = V_k[kq]
            for kr in range(nkpts):
                ks = int(kconserv[kp, kq, kr])
                Vr_c = V_k[kr].conj()
                Vs = V_k[ks]
                h2_W_k[kp, kq, kr] = numpy.einsum(
                    'ai,bj,abcd,ck,dl->ijkl',
                    Vp_c, Vq, h2_k[kp, kq, kr], Vr_c, Vs,
                    optimize=True)

    R_cart = numpy.array([rx * lattice_bohr[0] + ry * lattice_bohr[1] + rz * lattice_bohr[2]
                          for rx, ry, rz in R_phys], dtype=numpy.float64)
    phase = numpy.exp(1j * (numpy.asarray(kpts, dtype=numpy.float64) @ R_cart.T))
    h2_R = numpy.einsum('pa,qb,rc,pqrijkl->abcijkl',
                        phase, phase.conj(), phase, h2_W_k,
                        optimize=True) / float(nkpts**2)
    return h2_W_k, h2_R


# ---------------------------------------------------------------------------
# Band interpolation
# ---------------------------------------------------------------------------

def interpolate_bands(w90, frac_kpts, ham_kpts=None, use_ws_distance=True,
                      ws_search_size=(2, 2, 2), ws_distance_tol=1e-6,
                      max_chunk=256):
    '''Interpolate bands on a dense k-path using the Slater-Koster method.

    Args:
        w90 : pywannier90.W90 object (from ``run_wannier90`` or
            ``attach_w90_interpolator``)
        frac_kpts : (npath, 3) fractional k-points on the path
        ham_kpts : optional pre-computed Hamiltonian at mesh k-points
        use_ws_distance : use Wigner-Seitz distance for better accuracy
        max_chunk : process at most this many k-points at once

    Returns:
        eigvals : (npath, nwann) eigenvalues in Hartree
        eigvecs : (npath, nwann, nwann) eigenvectors
    '''
    k_arr = numpy.asarray(frac_kpts, dtype=numpy.float64)
    nk_tot = len(k_arr)
    nw = int(w90.num_wann)
    if nk_tot == 0:
        return (numpy.empty((0, nw), dtype=numpy.float64),
                numpy.empty((0, nw, nw), dtype=numpy.complex128))

    ndegen, Rs, _ = w90.get_wigner_seitz_supercell(list(ws_search_size),
                                                    ws_distance_tol)
    ham_R0 = w90.get_hamiltonian_Rs(Rs, ham_kpts)
    ndegen_inv = 1.0 / numpy.asarray(ndegen, dtype=numpy.float64)

    if use_ws_distance:
        wdist_ndeg, wdist_ndeg_, irdist_ws, _ = w90.ws_translate_dist(
            Rs, list(ws_search_size), ws_distance_tol)
        eff_hR = (ham_R0 * ndegen_inv[:, None, None]
                  * (1.0 / numpy.asarray(wdist_ndeg, dtype=numpy.float64)))
        ndegenx, nrpts = wdist_ndeg_.shape[0], wdist_ndeg_.shape[1]
        safe_elems = max(1, ndegenx * nrpts * nw * nw)
        chunk = max(16, min(int(max_chunk), int(1e7 // safe_elems)))
    else:
        eff_hR = ham_R0 * ndegen_inv[:, None, None]
        chunk = max(16, int(max_chunk))

    eigvals = numpy.empty((nk_tot, nw), dtype=numpy.float64)
    eigvecs = numpy.empty((nk_tot, nw, nw), dtype=numpy.complex128)

    for start in range(0, nk_tot, chunk):
        end = min(nk_tot, start + chunk)
        k_blk = k_arr[start:end]
        if use_ws_distance:
            temp = numpy.tensordot(irdist_ws, k_blk, axes=([4], [1]))
            phase = numpy.einsum('iRstk,iRst->Rstk',
                                 numpy.exp(-2j * numpy.pi * temp), wdist_ndeg_)
            ham_blk = numpy.einsum('Rst,Rstk->kst', eff_hR, phase)
        else:
            phase = numpy.exp(-2j * numpy.pi * numpy.dot(Rs, k_blk.T))
            ham_blk = numpy.einsum('Rst,Rk->kst', eff_hR, phase)

        ham_blk = 0.5 * (ham_blk + ham_blk.conj().transpose(0, 2, 1))
        ev, evec = numpy.linalg.eigh(ham_blk)
        eigvals[start:end] = ev
        eigvecs[start:end] = evec

    return eigvals, eigvecs


def attach_w90_interpolator(cell, nk, kpts, mo_energy, U_matrix,
                            wann_centres=None, spread=None,
                            U_matrix_opt=None, lwindow=None,
                            band_included_list=None, nmo_total=None):
    '''Create a lightweight W90 object for interpolation without re-running
    Wannier90.  Useful when restoring from a checkpoint.

    Args:
        cell : PySCF Cell
        nk : k-mesh [nx, ny, nz]
        kpts : (nk, 3) k-points
        mo_energy : (nk, nmo) orbital energies
        U_matrix : (nk, nbands, nwann) rotation matrix from Wannier90
        wann_centres : (nwann, 3) Wannier centres in Angstrom
        spread : (nwann,) spreads

    Returns:
        pywannier90.W90 object ready for interpolation
    '''
    import pywannier90

    nk_list = [int(x) for x in nk]
    kpts_arr = numpy.asarray(kpts, dtype=numpy.float64)
    nkpts = len(kpts_arr)
    U_arr = numpy.asarray(U_matrix, dtype=numpy.complex128)
    num_wann = U_arr.shape[2]
    num_bands_loc = U_matrix_opt.shape[2] if U_matrix_opt is not None else num_wann
    mo_e_arr = numpy.asarray(mo_energy, dtype=numpy.float64)
    if nmo_total is None:
        nmo_total = mo_e_arr.shape[1]

    class _MinimalKmf:
        pass

    dk = _MinimalKmf()
    dk.kpts = kpts_arr
    dk.mo_energy_kpts = [mo_e_arr[k] for k in range(nkpts)]
    dk.mo_coeff_kpts = [numpy.zeros((1, nmo_total), dtype=numpy.complex128)
                        for _ in range(nkpts)]

    w = pywannier90.W90(dk, cell, nk_list, int(num_wann))
    w.num_bands_loc = int(num_bands_loc)
    w.num_wann_loc = int(num_wann)
    w.band_included_list = (list(band_included_list) if band_included_list is not None
                            else list(range(num_bands_loc)))
    w.lwindow = (numpy.asarray(lwindow, dtype=bool) if lwindow is not None
                 else numpy.ones((nkpts, num_bands_loc), dtype=bool))
    w.U_matrix_opt = (numpy.asarray(U_matrix_opt, dtype=numpy.complex128)
                      if U_matrix_opt is not None
                      else numpy.array([numpy.eye(num_wann, num_bands_loc,
                                                  dtype=numpy.complex128)
                                        for _ in range(nkpts)]))
    w.U_matrix = U_arr
    w.wann_centres = (numpy.asarray(wann_centres, dtype=numpy.float64)
                      if wann_centres is not None
                      else numpy.zeros((num_wann, 3), dtype=numpy.float64))
    w.spread = (numpy.asarray(spread, dtype=numpy.float64) if spread is not None
                else numpy.zeros(num_wann, dtype=numpy.float64))
    return w


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def assign_wannier_to_atoms(cell, wann_centres):
    '''Assign each Wannier centre to the nearest atom (periodic boundary
    conditions).  Returns a list of atom indices.'''
    lat_ang = numpy.asarray(cell.lattice_vectors(), dtype=numpy.float64) * BOHR_TO_ANG
    inv_lat = numpy.linalg.inv(lat_ang)
    atom_ang = numpy.asarray(cell.atom_coords(), dtype=numpy.float64) * BOHR_TO_ANG
    centres = numpy.asarray(wann_centres, dtype=numpy.float64)

    atom_indices = []
    for c in centres:
        best_idx = 0
        best_dist = float('inf')
        for ia, a_pos in enumerate(atom_ang):
            diff = c - a_pos
            frac = diff @ inv_lat
            frac -= numpy.round(frac)
            min_cart = frac @ lat_ang
            dist = float(numpy.linalg.norm(min_cart))
            if dist < best_dist:
                best_dist = dist
                best_idx = ia
        atom_indices.append(best_idx)
    return atom_indices


def parse_projection_labels(cell, projections, num_wann, wann_centres=None):
    '''Parse Wannier90 projection strings into orbital labels for PDOS.

    Returns a dict with 'atom_indices', 'atom_labels', 'species_labels',
    'shell_labels', 'orbital_labels'.
    '''
    natm = int(getattr(cell, 'natm', 0))
    if natm <= 0:
        return {
            'atom_indices': [0] * num_wann,
            'atom_labels': ['X1'] * num_wann,
            'species_labels': ['X'] * num_wann,
            'shell_labels': ['X:wf'] * num_wann,
            'orbital_labels': [f'wf{i + 1}' for i in range(num_wann)],
        }

    symbols = [cell.atom_symbol(i) for i in range(natm)]
    atom_tags = [f'{sym}{i + 1}' for i, sym in enumerate(symbols)]

    if wann_centres is not None and len(wann_centres) == num_wann:
        atom_idx_from_pos = assign_wannier_to_atoms(cell, wann_centres)
    else:
        atom_idx_from_pos = None

    proj_lines = []
    if isinstance(projections, str):
        in_block = 'begin projections' not in projections.lower()
        for raw_ln in re.split(r'[;\n]+', projections):
            ln = raw_ln.strip()
            if not ln or ln.startswith('#') or ln.startswith('!'):
                continue
            low = ln.lower()
            if low.startswith('begin projections'):
                in_block = True
                continue
            if low.startswith('end projections'):
                in_block = False
                continue
            if in_block:
                proj_lines.append(ln)
    elif projections is not None:
        proj_lines = [str(x).strip() for x in projections if str(x).strip()]

    parsed_orbitals = []
    for ln in proj_lines:
        if ':' not in ln:
            continue
        site_part, orb_part = [p.strip() for p in ln.split(':', 1)]
        orb_main = orb_part.split(':')[0].strip().lower()
        orb_tokens = [t.strip() for t in orb_main.split(',') if t.strip()]
        tok_expansions = []
        for tok in orb_tokens:
            if tok in _ANG_MTM_ORBITALS:
                for oname in _ANG_MTM_ORBITALS[tok]:
                    tok_expansions.append((tok, oname))
            elif tok.startswith('l='):
                try:
                    l_val = int(tok.split('=', 1)[1].split()[0])
                except ValueError:
                    tok_expansions.append((tok, tok))
                else:
                    for k in range(2 * l_val + 1):
                        tok_expansions.append((tok, f'l{l_val}-{k + 1}'))
            else:
                tok_expansions.append((tok, tok))

        matched_atoms = []
        if site_part.lower().startswith(('f=', 'c=')):
            matched_atoms = [-1]
        else:
            for ia, sym in enumerate(symbols):
                if site_part == sym or site_part == atom_tags[ia]:
                    matched_atoms.append(ia)

        for ia in matched_atoms:
            site_idx = None if ia < 0 else ia
            for shell_tag, oname in tok_expansions:
                parsed_orbitals.append((site_idx, shell_tag, oname))

    if len(parsed_orbitals) == num_wann:
        atom_indices, species_labels, atom_labels = [], [], []
        shell_labels, orbital_labels = [], []
        for idx, (ia_parsed, shell_tag, oname) in enumerate(parsed_orbitals):
            ia = (atom_idx_from_pos[idx] if atom_idx_from_pos is not None
                  else (0 if ia_parsed is None else ia_parsed))
            sym = symbols[ia]
            atom_indices.append(ia)
            species_labels.append(sym)
            atom_labels.append(atom_tags[ia])
            shell_labels.append(f'{sym}:{shell_tag}')
            orbital_labels.append(f'{atom_tags[ia]}({oname})')
        return {
            'atom_indices': atom_indices,
            'atom_labels': atom_labels,
            'species_labels': species_labels,
            'shell_labels': shell_labels,
            'orbital_labels': orbital_labels,
        }

    atom_indices = atom_idx_from_pos if atom_idx_from_pos is not None else [0] * num_wann
    species_labels = [symbols[ia] for ia in atom_indices]
    atom_labels = [atom_tags[ia] for ia in atom_indices]
    shell_labels = [f'{symbols[ia]}:wf' for ia in atom_indices]
    orbital_labels = [f'{atom_tags[ia]}(wf{i + 1})' for i, ia in enumerate(atom_indices)]
    return {
        'atom_indices': atom_indices,
        'atom_labels': atom_labels,
        'species_labels': species_labels,
        'shell_labels': shell_labels,
        'orbital_labels': orbital_labels,
    }
