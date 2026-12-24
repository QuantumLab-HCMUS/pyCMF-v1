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
Self-consistent driver shared by the one-body correlated methods.

At every cycle the method object builds a correlated Fock matrix from the
current orbitals and orbital energies (``mp.build``); the Fock matrix is
extrapolated by DIIS and diagonalised, and the new orbitals are occupied
according to ``mp.occupation``.  The driver only handles lists of channels.
A channel is a spin channel for molecules and an (irreducible) k-point for
periodic systems, so the same loop serves restricted, unrestricted and k-point
references.
'''

import numpy
import scipy.linalg
from pyscf import lib
from pyscf.lib import logger

from pycmf.core import occupation


def _diagonalize(fock_ao, mo_coeff, nocc=None, shift=0.):
    '''Eigenvectors of the Fock matrices in the space of the current orbitals.

    With ``shift`` > 0 the virtual orbitals of the current determinant are
    raised by ``shift`` before the diagonalisation (level shifting), which
    damps large occupied-virtual rotations.  The returned orbital energies
    are then the expectation values of the unshifted Fock matrix; at
    self-consistency (f_ov = 0) the shift changes neither the orbitals nor
    the energies.
    '''
    mo_energy, mo_new = [], []
    for s, (f, c) in enumerate(zip(fock_ao, mo_coeff)):
        fmo = c.conj().T.dot(f).dot(c)
        if shift and nocc is not None:
            fs = fmo.copy()
            n = nocc[s]
            fs[n:, n:] += shift * numpy.eye(fs.shape[0] - n)
            _, u = scipy.linalg.eigh(fs)
            e = numpy.einsum('pi,pq,qi->i', u.conj(), fmo, u).real
            order = numpy.argsort(e, kind='stable')
            e, u = e[order], u[:, order]
        else:
            e, u = scipy.linalg.eigh(fmo)
        mo_energy.append(e)
        mo_new.append(c.dot(u))
    return mo_energy, mo_new


def _diis_error(fock_ao, dm, s1e, mo_basis):
    '''Commutator [F, D] projected on the space of the orbitals.'''
    errs = []
    for f, d, s, c in zip(fock_ao, dm, s1e, mo_basis):
        sdf = c.conj().T.dot(s).dot(d).dot(f).dot(c)
        errs.append((sdf.conj().T - sdf).ravel())
    return numpy.hstack(errs)


def kernel(mp, mo_energy, mo_coeff, nocc, verbose=None):
    '''Iterate the correlated Fock equations to self-consistency.

    Args:
        mp : method object providing ``build`` and the convergence attributes
        mo_energy, mo_coeff : lists (one entry per channel) of orbital
            energies and coefficients, occupied orbitals first
        nocc : list of occupation numbers

    Returns:
        converged, e_tot, mo_energy, mo_coeff, last intermediates
    '''
    log = logger.new_logger(mp, verbose)
    cput0 = cput1 = (logger.process_clock(), logger.perf_counter())
    nchan = len(mo_coeff)
    # one overlap matrix per channel (k-point methods provide their own list)
    s1e = getattr(mp, 'get_ovlp', mp._scf.get_ovlp)()
    if isinstance(s1e, numpy.ndarray) and s1e.ndim == 2:
        s1e = [s1e] * nchan
    conv_tol = mp.conv_tol
    conv_tol_grad = mp.conv_tol_grad
    if conv_tol_grad is None:
        conv_tol_grad = numpy.sqrt(conv_tol)

    adiis = None
    if mp.diis:
        adiis = lib.diis.DIIS()
        adiis.space = mp.diis_space
        adiis.verbose = log.verbose
        adiis.stdout = mp.stdout
    # fixed orthonormal basis for the DIIS error vectors
    mo_diis = [c.copy() for c in mo_coeff]
    scheme = mp.occupation
    ref_occ = [c[:, :n].copy() for c, n in zip(mo_coeff, nocc)]

    diis_start_grad = getattr(mp, 'diis_start_grad', None)
    if diis_start_grad is None:
        diis_start_grad = numpy.inf
    diis_on = False

    converged = False
    e_tot = 0.
    im = None
    for cycle in range(mp.max_cycle):
        if im is not None:
            # the amplitudes of the previous cycle are not needed any more;
            # dropping them before the build lowers the peak memory by one
            # set of amplitudes
            im.blocks = None
        im = mp.build(mo_energy, mo_coeff, nocc)
        e_last, e_tot = e_tot, im.e_tot
        de = e_tot - e_last
        norm_g = max(numpy.linalg.norm(f[:n, n:]) for f, n in zip(im.fock_mo, nocc))
        log.info('cycle= %d E= %.15g  delta_E= %4.3g  |f_ov|= %4.3g',
                 cycle + 1, e_tot, de, norm_g)
        if scheme != 'aufbau':
            lost = sum(occupation.lost_overlap(c, n, r, s)
                       for c, n, r, s in zip(mo_coeff, nocc, ref_occ, s1e))
            log.debug('  electrons outside the reference occupied space: %.4f', lost)
        cput1 = log.timer_debug1('cycle %d' % (cycle + 1), *cput1)
        if cycle > 0 and abs(de) < conv_tol and norm_g < conv_tol_grad:
            converged = True
            break
        if cycle == mp.max_cycle - 1:
            # keep the orbitals that belong to the last energy evaluation
            break

        fock = im.fock_ao
        use_diis = (adiis is not None and cycle >= mp.diis_start_cycle
                    and (diis_on or norm_g < diis_start_grad))
        if use_diis:
            diis_on = True
            fock = list(adiis.update(numpy.array(fock),
                                     xerr=_diis_error(fock, im.dm_chan, s1e, mo_diis)))
        if scheme == 'mom':
            ref_occ = [c[:, :n].copy() for c, n in zip(mo_coeff, nocc)]
        # Diagonalise in the space spanned by the current orbitals, so that
        # truncated or linearly dependent orbital spaces are preserved.
        # the level shift acts in the cycles without DIIS extrapolation
        shift = 0. if use_diis else getattr(mp, 'fock_shift', 0.)
        mo_energy, mo_coeff = _diagonalize(fock, mo_coeff, nocc, shift)
        for s in range(nchan):
            mo_energy[s], mo_coeff[s] = occupation.select(
                mo_energy[s], mo_coeff[s], nocc[s], scheme, ref_occ[s], s1e[s])

    finish = getattr(mp, '_fno_finish', None)
    if finish is not None:
        im = finish(mo_energy, mo_coeff, nocc, im)
        e_tot = im.e_tot
    log.timer(mp.__class__.__name__, *cput0)
    return converged, e_tot, mo_energy, mo_coeff, im
