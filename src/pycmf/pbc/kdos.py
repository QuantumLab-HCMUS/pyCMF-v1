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
Density of states for KOBDF.
EXPERIMENTAL.

Total DOS and optional projected DOS (PDOS) of the active bands from
:class:`pycmf.pbc.kobdf.KOBDF`, computed on a uniform k-mesh with Gaussian
or Lorentzian smearing.

Workflow::

    >>> mp = KOBMP2(mf).run()
    >>> ham = mp.downfold(ncas=8, nelecas=8)
    >>> ham.scf()
    >>> dos = DOS(ham, kmesh=[8, 8, 8])
    >>> dos.kernel()
    >>> dos.plot('dos.png')

Ported from pyCMF/OBDF/KROBDF/dos.py (Thai branch) with DF 3-index
integral architecture.
'''

from __future__ import annotations

import numpy
from pyscf import lib
from pyscf.lib import logger

HA_TO_EV = 27.211386245988


def make_uniform_kmesh(kmesh, shift=(0., 0., 0.)):
    '''Generate a uniform Monkhorst-Pack k-mesh in fractional coordinates.'''
    nx, ny, nz = (int(x) for x in kmesh)
    sx, sy, sz = (float(s) for s in shift)
    gx = (numpy.arange(nx, dtype=numpy.float64) + sx) / float(nx)
    gy = (numpy.arange(ny, dtype=numpy.float64) + sy) / float(ny)
    gz = (numpy.arange(nz, dtype=numpy.float64) + sz) / float(nz)
    mx, my, mz = numpy.meshgrid(gx, gy, gz, indexing='ij')
    return numpy.column_stack((mx.ravel(), my.ravel(), mz.ravel()))


def compute_dos(eigvals_ev, eigvecs=None, kmesh_weights=None,
                sigma_ev=0.15, ngrid=1200, e_window=None,
                smearing='gaussian', spin_degeneracy=2.0, chunk_k=512):
    '''Compute total DOS and optionally orbital-projected DOS.

    Args:
        eigvals_ev : (nk, nbands) eigenvalues in eV
        eigvecs : (nk, nbands, nbands) eigenvectors (for PDOS)
        kmesh_weights : (nk,) weights (uniform if None)
        sigma_ev : smearing width in eV
        ngrid : number of energy grid points
        e_window : (emin, emax) energy range in eV
        smearing : 'gaussian' or 'lorentzian'
        spin_degeneracy : 2.0 for closed shell

    Returns:
        egrid : (ngrid,) energy grid in eV
        dos_tot : (ngrid,) total DOS
        pdos_orb : (nbands, ngrid) orbital PDOS (None if no eigvecs)
        integrated : (ngrid,) integrated DOS
    '''
    ev = numpy.asarray(eigvals_ev, dtype=numpy.float64)
    nkpts, nbands = ev.shape
    sig = float(sigma_ev)

    if kmesh_weights is None:
        weights = numpy.full(nkpts, 1.0 / float(nkpts), dtype=numpy.float64)
    else:
        weights = numpy.asarray(kmesh_weights, dtype=numpy.float64)
        weights = weights / numpy.sum(weights)

    if e_window is None:
        pad = 6.0 * sig if smearing == 'gaussian' else 12.0 * sig
        e_min = float(numpy.min(ev) - pad)
        e_max = float(numpy.max(ev) + pad)
    else:
        e_min, e_max = float(e_window[0]), float(e_window[1])

    egrid = numpy.linspace(e_min, e_max, int(ngrid), dtype=numpy.float64)
    dos_tot = numpy.zeros(len(egrid), dtype=numpy.float64)
    pdos_orb = (numpy.zeros((nbands, len(egrid)), dtype=numpy.float64)
                if eigvecs is not None else None)

    if smearing == 'gaussian':
        norm = 1.0 / (sig * numpy.sqrt(2.0 * numpy.pi))
        inv_2s2 = 0.5 / (sig * sig)
    elif smearing == 'lorentzian':
        norm = sig / numpy.pi
        sig2 = sig * sig
    else:
        raise ValueError(f'Unknown smearing: {smearing!r}')

    step = max(1, int(chunk_k))
    for k0 in range(0, nkpts, step):
        k1 = min(nkpts, k0 + step)
        de = egrid[None, None, :] - ev[k0:k1, :, None]
        if smearing == 'gaussian':
            delta = norm * numpy.exp(-inv_2s2 * (de * de))
        else:
            delta = norm / (de * de + sig2)
        weighted = float(spin_degeneracy) * weights[k0:k1, None, None] * delta
        dos_tot += numpy.sum(weighted, axis=(0, 1))
        if pdos_orb is not None and eigvecs is not None:
            orb_w = numpy.abs(eigvecs[k0:k1]) ** 2
            pdos_orb += numpy.einsum('kmn,kng->mg', orb_w, weighted, optimize=True)

    dE = float(egrid[1] - egrid[0]) if len(egrid) > 1 else 0.0
    integrated = numpy.cumsum(dos_tot) * dE
    return egrid, dos_tot, pdos_orb, integrated


class DOS(lib.StreamObject):
    '''Density of states for KOBDF active bands.

    Args:
        ham : :class:`pycmf.pbc.kobdf.KOBDF` object after ``scf()``
        kmesh : dense k-mesh for DOS, e.g. [8, 8, 8]
        sigma : smearing width in eV (default 0.15)
        ngrid : energy grid points (default 1200)

    Saved results:
        egrid : energy grid in eV
        dos_tot : total DOS
        gaps : dict with gap info
    '''

    def __init__(self, ham, kmesh=None, sigma=0.15, ngrid=1200,
                 smearing='gaussian', e_window=None):
        self.ham = ham
        self.kmesh = kmesh
        self.sigma = sigma
        self.ngrid = ngrid
        self.smearing = smearing
        self.e_window = e_window
        self.verbose = getattr(ham, 'verbose', 0)
        self.stdout = getattr(ham, 'stdout', None)

        self.egrid = None
        self.dos_tot = None
        self.pdos_orb = None
        self.integrated = None
        self.eigvals_ev = None
        self.gaps = None

    def kernel(self):
        '''Compute the DOS on a dense k-mesh using Fourier interpolation.'''
        from pycmf.pbc.kband import extract_band_gaps
        from pycmf.pbc.kwannier import generate_r_grid

        ham = self.ham
        log = logger.new_logger(self)
        cput0 = (logger.process_clock(), logger.perf_counter())

        if ham.mo_energy is None:
            ham.scf()

        cell = ham.cell
        nk = ham.nkpts
        ncas = ham.ncas
        nocc = ham.nelecas // 2

        # Infer original k-mesh
        from pycmf.pbc.kband import _infer_kmesh
        mp = ham.mp
        kmesh_orig = getattr(mp, '_kmesh', None)
        if kmesh_orig is None:
            kmesh_orig = _infer_kmesh(cell, mp.kpts)

        # DOS k-mesh
        dos_kmesh = self.kmesh or [k * 2 for k in kmesh_orig]
        dos_kpts = make_uniform_kmesh(dos_kmesh)
        log.info('DOS on %s k-mesh (%d points)', dos_kmesh, len(dos_kpts))

        # Get h1eff at the original mesh
        h1_mesh, _ = ham.get_h1eff()
        kpts = numpy.asarray(ham.kpts, dtype=numpy.float64)
        lat = numpy.asarray(cell.lattice_vectors(), dtype=numpy.float64)
        recip = numpy.asarray(cell.reciprocal_vectors(), dtype=numpy.float64)

        # Fourier transform k → R
        R_phys = generate_r_grid(kmesh_orig)
        R_cart = numpy.array([rx * lat[0] + ry * lat[1] + rz * lat[2]
                              for rx, ry, rz in R_phys], dtype=numpy.float64)
        phase_kr = numpy.exp(1j * kpts @ R_cart.T)
        h_R = numpy.einsum('kr,kpq->rpq', phase_kr.conj(), h1_mesh) / float(nk)

        # R → k' (DOS mesh)
        dos_kpts_cart = dos_kpts @ recip
        phase_dos = numpy.exp(1j * dos_kpts_cart @ R_cart.T)
        h_dos = numpy.einsum('kr,rpq->kpq', phase_dos, h_R)
        h_dos = 0.5 * (h_dos + h_dos.conj().transpose(0, 2, 1))

        # Diagonalize
        nk_dos = len(dos_kpts)
        eigvals = numpy.empty((nk_dos, ncas), dtype=numpy.float64)
        eigvecs = numpy.empty((nk_dos, ncas, ncas), dtype=numpy.complex128)
        for ik in range(nk_dos):
            w, v = numpy.linalg.eigh(h_dos[ik])
            eigvals[ik] = w
            eigvecs[ik] = v

        self.eigvals_ev = eigvals * HA_TO_EV

        # Compute DOS
        self.egrid, self.dos_tot, self.pdos_orb, self.integrated = compute_dos(
            self.eigvals_ev, eigvecs=eigvecs, sigma_ev=self.sigma,
            ngrid=self.ngrid, e_window=self.e_window, smearing=self.smearing)

        self.gaps = extract_band_gaps(self.eigvals_ev, dos_kpts, nocc)
        log.info('DOS: indirect gap = %.3f eV', self.gaps['indirect_gap'])
        log.timer('DOS calculation', *cput0)
        return self.egrid, self.dos_tot

    def plot(self, filename='dos.png', e_range=None, fermi_shift=True,
             show_pdos=False, title=None, figsize=(6, 5)):
        '''Plot the DOS.'''
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError('matplotlib needed: pip install matplotlib')

        fig, ax = plt.subplots(figsize=figsize)
        egrid = self.egrid.copy()
        if fermi_shift:
            nocc = self.ham.nelecas // 2
            vbm = self.eigvals_ev[:, :nocc].max()
            egrid -= vbm

        ax.plot(egrid, self.dos_tot, 'k-', linewidth=1.2, label='Total DOS')
        ax.fill_between(egrid, self.dos_tot, alpha=0.15, color='steelblue')

        ax.axvline(0, color='gray', linewidth=0.5, linestyle='--')
        ax.set_xlabel('Energy (eV)')
        ax.set_ylabel('DOS (states/eV/cell)')
        if e_range:
            ax.set_xlim(e_range)
        if title:
            ax.set_title(title)
        ax.legend(loc='best', fontsize=8)

        fig.tight_layout()
        fig.savefig(filename, dpi=150)
        plt.close(fig)
        logger.note(self, 'DOS saved to %s', filename)
        return filename

    def summary(self):
        '''Summary dict.'''
        return {
            'indirect_gap_eV': self.gaps['indirect_gap'] if self.gaps else None,
            'direct_gap_eV': self.gaps['direct_gap'] if self.gaps else None,
            'sigma_eV': self.sigma,
            'kmesh': self.kmesh,
        }
