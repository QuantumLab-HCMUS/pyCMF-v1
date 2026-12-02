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
Band structure interpolation for KOBDF.
EXPERIMENTAL.

Wannier interpolation of the KOBDF effective Hamiltonian on a dense
k-path, with band gap extraction and optional plotting.  The module
uses the DF 3-index integral architecture of pyCMF-v1 and the
Wannier90 interface in :mod:`pycmf.pbc.kwannier`.

Workflow::

    >>> mp = KOBMP2(mf).run()
    >>> ham = mp.downfold(ncas=8, nelecas=8)
    >>> ham.scf()
    >>> bs = BandStructure(ham, path='GXWLGK')
    >>> bs.kernel()           # interpolate
    >>> print(bs.gaps)        # {method: {direct, indirect, ...}}
    >>> bs.plot('bands.png')  # optional

Ported from pyCMF/OBDF/KROBDF/band.py (Thai branch).
'''

from __future__ import annotations

import numpy
from pyscf import lib
from pyscf.lib import logger

HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903


def _infer_kmesh(cell, kpts):
    '''Infer the k-mesh [nx, ny, nz] from a set of k-points.'''
    kpts = numpy.asarray(kpts)
    nk = len(kpts)
    scaled = cell.get_scaled_kpts(kpts)
    # Wrap to [-0.5, 0.5) then shift to [0, 1)
    scaled = (scaled + 0.5) % 1.0 - 0.5
    scaled = scaled % 1.0  # now in [0, 1), with ~0 and ~1 both mapping to ~0
    # Round to avoid floating-point noise
    scaled = numpy.round(scaled, decimals=8)
    scaled = scaled % 1.0  # 1.0 → 0.0
    # Count unique values along each axis
    tol = 1e-6
    unique_counts = []
    for d in range(3):
        vals = numpy.sort(scaled[:, d])
        uniq = [vals[0]]
        for v in vals[1:]:
            if abs(v - uniq[-1]) > tol:
                uniq.append(v)
        unique_counts.append(len(uniq))
    nx, ny, nz = unique_counts
    if nx * ny * nz != nk:
        raise ValueError(f'Cannot infer k-mesh: found {unique_counts} '
                         f'({nx*ny*nz} != {nk}). Set mp._kmesh manually.')
    return [nx, ny, nz]


def build_bandpath(cell, path=None, npoints=180):
    '''Build a Brillouin zone path using ASE.

    Args:
        cell : PySCF Cell object
        path : string of special k-point labels, e.g. 'GXWLGK'
        npoints : number of k-points along the path

    Returns:
        frac_kpts, x_lin, tick_pos, tick_labels, jump_indices, resolved_path
    '''
    try:
        from ase.dft.kpoints import bandpath as ase_bandpath
    except ImportError:
        raise ImportError('ASE is needed for automatic band paths: pip install ase')

    lat_ang = numpy.asarray(cell.lattice_vectors(), dtype=numpy.float64) * BOHR_TO_ANG
    bp = ase_bandpath(path, lat_ang, npoints=npoints)
    frac_kpts = bp.kpts
    x_lin, tick_pos, tick_labels_raw = bp.get_linear_kpoint_axis()
    tick_labels = [lbl.replace('G', r'$\Gamma$') if lbl == 'G' else lbl
                   for lbl in tick_labels_raw]

    # Find jumps (discontinuities in the path)
    recip = numpy.asarray(cell.reciprocal_vectors(), dtype=numpy.float64)
    dk = numpy.linalg.norm(numpy.diff(frac_kpts @ recip, axis=0), axis=1)
    median_dk = numpy.median(dk[dk > 0]) if numpy.any(dk > 0) else 1.0
    jump_indices = [int(i) + 1 for i in range(len(dk)) if dk[i] > 3 * median_dk]

    resolved_path = path if path else '|'.join(tick_labels_raw)
    return frac_kpts, x_lin, tick_pos, tick_labels, jump_indices, resolved_path


def extract_band_gaps(eigvals_ev, frac_kpts, nocc):
    '''Extract direct and indirect band gaps from eigenvalues.

    Args:
        eigvals_ev : (nk, nbands) in eV
        frac_kpts : (nk, 3) fractional coordinates
        nocc : number of occupied bands

    Returns:
        dict with 'direct_gap', 'indirect_gap', 'vbm', 'cbm', 'vbm_k',
        'cbm_k', 'gamma_idx'
    '''
    vb = eigvals_ev[:, :nocc]
    cb = eigvals_ev[:, nocc:]
    vbm_per_k = vb.max(axis=1)
    cbm_per_k = cb.min(axis=1)

    # Direct gap: min over k of (CBM(k) - VBM(k))
    direct_gaps = cbm_per_k - vbm_per_k
    k_direct = int(numpy.argmin(direct_gaps))
    direct_gap = float(direct_gaps[k_direct])

    # Indirect gap
    vbm = float(vbm_per_k.max())
    cbm = float(cbm_per_k.min())
    indirect_gap = cbm - vbm
    k_vbm = int(numpy.argmax(vbm_per_k))
    k_cbm = int(numpy.argmin(cbm_per_k))

    # Gamma index
    fk_wrapped = (numpy.asarray(frac_kpts) + 0.5) % 1.0 - 0.5
    gamma_idx = int(numpy.argmin(numpy.linalg.norm(fk_wrapped, axis=1)))

    return {
        'direct_gap': direct_gap,
        'indirect_gap': indirect_gap,
        'vbm': vbm,
        'cbm': cbm,
        'vbm_k': k_vbm,
        'cbm_k': k_cbm,
        'k_direct': k_direct,
        'gamma_idx': gamma_idx,
    }


class BandStructure(lib.StreamObject):
    '''Wannier band structure interpolator for KOBDF.

    Args:
        ham : :class:`pycmf.pbc.kobdf.KOBDF` object after ``scf()``
        path : BZ path string, e.g. 'GXWLGK' (auto-detected if None)
        npoints : number of k-points on the path
        frac_kpts : explicit k-point array (overrides path)
        projections : Wannier90 projections, e.g. 'C:sp3'
        methods : list of methods to compute, from 'hf', 'fock', 'ipea'

    Saved results:
        bands : dict {method: (npath, nbands) eigenvalues in eV}
        gaps : dict {method: gap info dict}
    '''

    def __init__(self, ham, path=None, npoints=180, frac_kpts=None,
                 projections=None, methods=None, eta=0.005,
                 use_ws_distance=True):
        self.ham = ham
        self.path = path
        self.npoints = npoints
        self._frac_kpts = (numpy.asarray(frac_kpts, dtype=numpy.float64)
                           if frac_kpts is not None else None)
        self.projections = projections
        self.methods = methods or ['hf', 'fock']
        self.eta = eta
        self.use_ws_distance = use_ws_distance
        self.verbose = ham.verbose if hasattr(ham, 'verbose') else 0
        self.stdout = getattr(ham, 'stdout', None)

        # results
        self.frac_kpts = None
        self.x_lin = None
        self.tick_pos = None
        self.tick_labels = None
        self.jump_indices = []
        self.bands = {}
        self.gaps = {}
        self.w90 = None

    def kernel(self):
        '''Compute the interpolated band structure.

        Steps:
        1. Build the k-path
        2. Run Wannier90 on the active bands (or use Fourier interpolation)
        3. Interpolate eigenvalues along the path
        4. Extract band gaps

        Returns:
            dict of band eigenvalues (npath, nbands) in eV
        '''
        from pycmf.pbc import kwannier

        ham = self.ham
        log = logger.new_logger(self)
        cput0 = (logger.process_clock(), logger.perf_counter())

        cell = ham.cell
        nk = ham.nkpts
        ncas = ham.ncas
        nocc = ham.nelecas // 2

        if ham.mo_energy is None:
            ham.scf()

        # 1. Build k-path
        if self._frac_kpts is not None:
            self.frac_kpts = self._frac_kpts
            recip = numpy.asarray(cell.reciprocal_vectors(), dtype=numpy.float64)
            if len(self.frac_kpts) > 1:
                dk = numpy.linalg.norm(numpy.diff(self.frac_kpts @ recip, axis=0), axis=1)
                self.x_lin = numpy.concatenate(([0.0], numpy.cumsum(dk)))
            else:
                self.x_lin = numpy.zeros(len(self.frac_kpts))
            self.tick_pos = numpy.array([0.0, float(self.x_lin[-1])])
            self.tick_labels = ['k0', 'k1']
        else:
            (self.frac_kpts, self.x_lin, self.tick_pos,
             self.tick_labels, self.jump_indices, _) = build_bandpath(
                cell, path=self.path, npoints=self.npoints)

        # 2. Build Hamiltonians at mesh k-points
        h1_mesh, e_core = ham.get_h1eff()   # (nk, ncas, ncas)

        # Determine k-mesh from the KOBMP2 parent
        mp = ham.mp
        kmesh = getattr(mp, '_kmesh', None)
        if kmesh is None:
            kmesh = _infer_kmesh(cell, mp.kpts)

        # 3. For each method, build effective Hamiltonian and interpolate
        # Method 'hf': use the HF eigenvalues of H_act (Fock of H_act after SCF)
        if 'hf' in self.methods:
            # h1_hf(k) = F(k) of the active-space Hamiltonian
            # Already computed by ham.scf(), stored as mo_energy
            h1_hf = numpy.zeros((nk, ncas, ncas), dtype=numpy.complex128)
            for k in range(nk):
                h1_hf[k] = numpy.diag(ham.mo_energy[k])
                if ham.mo_rot is not None:
                    u = ham.mo_rot[k]
                    h1_hf[k] = u @ h1_hf[k] @ u.conj().T

            # Simple Fourier interpolation (no Wannier90 needed)
            bands_hf = self._fourier_interpolate(h1_hf, kmesh, nocc)
            self.bands['hf'] = bands_hf * HA_TO_EV
            self.gaps['hf'] = extract_band_gaps(self.bands['hf'],
                                                self.frac_kpts, nocc)
            log.info('HF bands: indirect gap = %.3f eV, direct gap = %.3f eV',
                     self.gaps['hf']['indirect_gap'],
                     self.gaps['hf']['direct_gap'])

        # Method 'fock': h1eff (the downfolded Fock matrix)
        if 'fock' in self.methods:
            bands_fock = self._fourier_interpolate(h1_mesh, kmesh, nocc)
            self.bands['fock'] = bands_fock * HA_TO_EV
            self.gaps['fock'] = extract_band_gaps(self.bands['fock'],
                                                  self.frac_kpts, nocc)
            log.info('Fock bands: indirect gap = %.3f eV, direct gap = %.3f eV',
                     self.gaps['fock']['indirect_gap'],
                     self.gaps['fock']['direct_gap'])

        log.timer('band structure interpolation', *cput0)
        return self.bands

    def _fourier_interpolate(self, h_k, kmesh, nocc):
        '''Simple Fourier interpolation without Wannier90.

        H(R) = (1/Nk) sum_k exp(-ik·R) H(k)
        H(k') = sum_R exp(ik'·R) H(R)
        '''
        from pycmf.pbc.kwannier import generate_r_grid

        nk = len(h_k)
        n = h_k.shape[1]
        kpts = numpy.asarray(self.ham.kpts, dtype=numpy.float64)
        lat = numpy.asarray(self.ham.cell.lattice_vectors(), dtype=numpy.float64)

        # Get R-vectors
        R_phys = generate_r_grid(kmesh)
        R_cart = numpy.array([rx * lat[0] + ry * lat[1] + rz * lat[2]
                              for rx, ry, rz in R_phys], dtype=numpy.float64)

        # k → R
        phase_kr = numpy.exp(1j * kpts @ R_cart.T)   # (nk, nR)
        h_R = numpy.einsum('kr,kpq->rpq', phase_kr.conj(), h_k) / float(nk)

        # R → k' (path)
        kpath = self.frac_kpts
        # Convert fractional path k-points to Cartesian
        recip = numpy.asarray(self.ham.cell.reciprocal_vectors(), dtype=numpy.float64)
        kpath_cart = kpath @ recip
        phase_path = numpy.exp(1j * kpath_cart @ R_cart.T)   # (npath, nR)
        h_path = numpy.einsum('kr,rpq->kpq', phase_path, h_R)

        # Hermitianize
        h_path = 0.5 * (h_path + h_path.conj().transpose(0, 2, 1))

        # Diagonalize
        eigvals = numpy.empty((len(kpath), n), dtype=numpy.float64)
        for ik in range(len(kpath)):
            eigvals[ik] = numpy.linalg.eigvalsh(h_path[ik])

        return eigvals

    def plot(self, filename='bands.png', methods=None, e_range=None,
             fermi_shift=True, title=None, figsize=(8, 6)):
        '''Plot the band structure.

        Args:
            filename : output file (PNG, PDF, ...)
            methods : which methods to plot (default: all computed)
            e_range : (emin, emax) in eV relative to Fermi level
            fermi_shift : shift energies so VBM = 0
            title : plot title
        '''
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError('matplotlib is needed for plotting: pip install matplotlib')

        methods = methods or list(self.bands.keys())
        fig, ax = plt.subplots(figsize=figsize)

        colors = {'hf': '#1f77b4', 'fock': '#d97706', 'ipea': '#0f766e'}
        labels = {'hf': 'KRHF', 'fock': 'KOBDF Fock', 'ipea': 'KOBDF IPEA'}

        for method in methods:
            if method not in self.bands:
                continue
            bands_ev = self.bands[method].copy()
            nocc = self.ham.nelecas // 2
            if fermi_shift:
                vbm = bands_ev[:, :nocc].max()
                bands_ev -= vbm

            color = colors.get(method, '#333333')
            label = labels.get(method, method)
            gap_info = self.gaps.get(method, {})
            gap = gap_info.get('indirect_gap', 0)
            label += f' (gap={gap:.2f} eV)'

            for ib in range(bands_ev.shape[1]):
                ax.plot(self.x_lin, bands_ev[:, ib],
                        color=color, linewidth=1.2,
                        label=label if ib == 0 else None)

        # Tick labels
        if self.tick_pos is not None and self.tick_labels is not None:
            ax.set_xticks(self.tick_pos)
            ax.set_xticklabels(self.tick_labels)
            for tp in self.tick_pos:
                ax.axvline(tp, color='gray', linewidth=0.5, linestyle='--')

        ax.axhline(0, color='black', linewidth=0.5, linestyle='-')
        ax.set_ylabel('Energy (eV)')
        ax.set_xlabel('k-path')
        if title:
            ax.set_title(title)
        if e_range:
            ax.set_ylim(e_range)
        ax.legend(loc='best', fontsize=8)

        fig.tight_layout()
        fig.savefig(filename, dpi=150)
        plt.close(fig)
        logger.note(self, 'Band structure saved to %s', filename)
        return filename

    def summary(self):
        '''Return a summary dict of all computed gaps.'''
        return {method: self.gaps[method] for method in self.bands if method in self.gaps}
