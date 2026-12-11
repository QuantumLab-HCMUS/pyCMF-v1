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
Starting determinants for state-specific excited states, and the sum rule of
Ziegler, Rauk and Baerends for open-shell singlets.

A single excitation hole -> particle of one spin is converged at the
Hartree-Fock level with PySCF's maximum overlap method (Gilbert, Besley and
Gill, J. Phys. Chem. A 112, 13164 (2008)) and then re-optimized with a
correlated Fock operator using ``occupation='imom'``::

    mf_es = excited.mom_excitation(mf_gs, hole=4, particle=5, spin=1)
    es = pycmf.OBMP2(mf_es, occupation='imom').run()

Orbital indices count from 0 in the orbital order of ``mf_gs``.

Spin purification.  From a closed-shell reference, the Ms = 0 determinant of
a single excitation i -> a is an equal mixture of the open-shell singlet and
the Ms = 0 component of the triplet, E_mix = (E_S + E_T) / 2.  The triplet is
a single determinant at Ms = 1 (beta electron removed from i, alpha electron
added to a, :func:`mom_triplet`), so that

    E_S = 2 E_mix - E_T

(T. Ziegler, A. Rauk and E. J. Baerends, Theor. Chim. Acta 43, 261 (1977)).
:func:`ziegler` applies it with state-specific OBMP2 (or any pyCMF method) for
a list of channels.  The rule gives energies only, no singlet wavefunction,
and treats every channel separately; for wavefunctions, transition moments and
couplings between channels use :mod:`pycmf.mol.noci`.
'''

import numpy
from pyscf import scf
from pyscf.lib import logger


def _uhf(mf):
    if isinstance(mf, scf.uhf.UHF):
        return mf
    return scf.addons.convert_to_uhf(mf)


def mom_excitation(mf_gs, hole, particle, spin=0, conv_tol=None, max_cycle=None):
    '''MOM-UHF solution with one electron of ``spin`` (0 alpha, 1 beta) moved
    from orbital ``hole`` to orbital ``particle`` of ``mf_gs``.

    ``mf_gs`` is not modified.  The convergence settings are those of
    ``mf_gs`` unless given.  A warning is printed if MOM-UHF does not converge.
    '''
    mf_gs = _uhf(mf_gs)
    mo_coeff = numpy.asarray(mf_gs.mo_coeff)
    occ = numpy.array(mf_gs.mo_occ, copy=True)
    nmo = occ.shape[1]
    if spin not in (0, 1):
        raise ValueError('spin must be 0 (alpha) or 1 (beta)')
    if not (0 <= hole < nmo and 0 <= particle < nmo):
        raise ValueError('Orbital index outside 0..%d' % (nmo - 1))
    if occ[spin, hole] < .5 or occ[spin, particle] > .5:
        raise ValueError('hole must be occupied and particle empty in the reference '
                         '(spin %d: occ[%d] = %g, occ[%d] = %g)'
                         % (spin, hole, occ[spin, hole], particle, occ[spin, particle]))
    occ[spin, hole], occ[spin, particle] = 0, 1
    mf = scf.addons.mom_occ(scf.UHF(mf_gs.mol), mo_coeff, occ)
    mf.conv_tol = mf_gs.conv_tol if conv_tol is None else conv_tol
    mf.max_cycle = mf_gs.max_cycle if max_cycle is None else max_cycle
    mf.verbose = mf_gs.verbose
    mf.kernel(mf.make_rdm1(mo_coeff, occ))
    if not mf.converged:
        logger.warn(mf, 'MOM-UHF for %d -> %d (spin %d) not converged', hole, particle, spin)
    return mf


def mom_triplet(mf_gs, hole, particle, conv_tol=None, max_cycle=None):
    '''MOM-UHF solution of the Ms = S + 1 determinant obtained from ``mf_gs`` by
    removing a beta electron from orbital ``hole`` and adding an alpha electron
    to orbital ``particle``.  For a closed-shell ``mf_gs`` this is the Ms = 1
    component of the triplet of the channel hole -> particle.

    The molecule of the result is a copy of ``mf_gs.mol`` with ``spin`` + 2;
    ``mf_gs`` is not modified.  A warning is printed if MOM-UHF does not converge.
    '''
    mf_gs = _uhf(mf_gs)
    mo_coeff = numpy.asarray(mf_gs.mo_coeff)
    occ = numpy.array(mf_gs.mo_occ, copy=True)
    nmo = occ.shape[1]
    if not (0 <= hole < nmo and 0 <= particle < nmo):
        raise ValueError('Orbital index outside 0..%d' % (nmo - 1))
    if occ[1, hole] < .5 or occ[0, particle] > .5:
        raise ValueError('hole must be occupied for beta and particle empty for alpha in '
                         'the reference (occ_beta[%d] = %g, occ_alpha[%d] = %g)'
                         % (hole, occ[1, hole], particle, occ[0, particle]))
    occ[1, hole], occ[0, particle] = 0, 1
    mol = mf_gs.mol.copy()
    mol.spin = mf_gs.mol.spin + 2
    mol.build(False, False)
    mf = scf.addons.mom_occ(scf.UHF(mol), mo_coeff, occ)
    mf.conv_tol = mf_gs.conv_tol if conv_tol is None else conv_tol
    mf.max_cycle = mf_gs.max_cycle if max_cycle is None else max_cycle
    mf.verbose = mf_gs.verbose
    mf.kernel(mf.make_rdm1(mo_coeff, occ))
    if not mf.converged:
        logger.warn(mf, 'MOM-UHF for the triplet %d -> %d not converged', hole, particle)
    return mf


def select_channels(mf_gs, nchannels=None):
    '''Single excitations hole -> particle of a closed-shell reference ordered
    by the Hartree-Fock orbital gap.

    The gap is averaged over the two spins; the hole must be occupied and the
    particle empty in both.  Ordering by the gap is a way to choose a trial
    space, not a prediction of the excitation energies.

    Returns:
        list of (hole, particle, gap in Hartree), at most ``nchannels`` long
    '''
    mf_gs = _uhf(mf_gs)
    e = numpy.asarray(mf_gs.mo_energy)
    occ = numpy.asarray(mf_gs.mo_occ)
    occidx = numpy.where(numpy.all(occ > .5, axis=0))[0]
    viridx = numpy.where(numpy.all(occ < .5, axis=0))[0]
    channels = [(int(i), int(a), float(numpy.mean(e[:, a] - e[:, i])))
                for i in occidx for a in viridx]
    channels = [c for c in channels if c[2] > 0]
    channels.sort(key=lambda c: (c[2], c[0], c[1]))
    if nchannels is not None:
        if nchannels < 1:
            raise ValueError('nchannels must be positive')
        channels = channels[:nchannels]
    return channels


def channel_label(hole, particle, spin):
    '''Label used by :class:`pycmf.mol.noci.NOCI`, e.g. ``h4_p5_b``.'''
    return 'h%d_p%d_%s' % (hole, particle, 'ab'[spin])


def ziegler_singlet(e_mix, e_triplet):
    '''Open-shell singlet energy from the sum rule, E_S = 2 E_mix - E_T.'''
    return 2 * numpy.asarray(e_mix) - numpy.asarray(e_triplet)


def _residual(state):
    '''Largest norm of the occupied-virtual block of the correlated Fock matrix.'''
    _, _, nocc = state._channels()
    fock = state.get_intermediates().fock_mo
    return float(max(numpy.linalg.norm(f[:n, n:]) for f, n in zip(fock, nocc)))


def ziegler(mf_gs, channels, method=None, gs=None, **kwargs):
    '''Spin-purified open-shell singlets and triplets of single excitations.
    EXPERIMENTAL.

    For every channel hole -> particle of the closed-shell reference ``mf_gs``
    the Ms = 0 determinant (alpha excitation, :func:`mom_excitation`) and the
    Ms = 1 triplet (:func:`mom_triplet`) are optimized state-specifically with
    ``method`` and ``occupation='imom'``; the singlet follows from
    E_S = 2 E_mix - E_T (see the module docstring).

    The rule assumes that the Ms = 0 determinant is an equal mixture of one
    singlet and one triplet.  It does not hold for states with more than one
    important configuration, and it is meant for a closed-shell ground state:
    if the ground state itself has static correlation (several important
    closed-shell configurations), the excitation energies are measured from a
    single-determinant ground state and are too low.

    Args:
        mf_gs : converged closed-shell HF (RHF or UHF) of the ground state
        channels : list of (hole, particle) or (hole, particle, gap), e.g. from
            :func:`select_channels`; indices of ``mf_gs``
        method : callable ``method(mf, **kwargs)`` returning an unconverged
            pyCMF object; default ``pycmf.OBMP2``
        gs : converged ground state of ``method``; computed if not given
        kwargs : attributes of the correlated objects; defaults as in
            :func:`pycmf.mol.noci.make_basis` (``conv_tol=1e-10``,
            ``conv_tol_grad=1e-7``, ``max_cycle=1000``)

    Returns:
        gs, records : the ground state and one dict per channel with ``hole``,
        ``particle``, the total energies ``e_mix``, ``e_triplet``, ``e_singlet``
        and the excitation energies ``exc_triplet``, ``exc_singlet`` (Hartree),
        ``spin_square_mix`` and ``spin_square_triplet`` of the two determinants,
        ``grad`` (largest |F_ov| of the two), ``converged`` (both converged) and
        ``error`` (non-empty if a calculation failed; the energies are then NaN)
    '''
    from pycmf.core import status
    status.experimental('Ziegler sum rule')
    if method is None:
        from pycmf.mol.obmp2 import OBMP2 as method
    kwargs = dict(dict(conv_tol=1e-10, conv_tol_grad=1e-7, max_cycle=1000), **kwargs)
    mf = _uhf(mf_gs)
    occ = numpy.asarray(mf.mo_occ)
    if mf.mol.spin != 0 or abs(occ[0] - occ[1]).max() > 1e-8:
        raise ValueError('The Ziegler sum rule needs a closed-shell reference.')
    log = logger.new_logger(mf_gs)
    if gs is None:
        gs = method(mf_gs, **kwargs).run()
    if not gs.converged:
        raise RuntimeError('The ground state did not converge.')
    records = []
    for ch in channels:
        hole, particle = int(ch[0]), int(ch[1])
        rec = dict(hole=hole, particle=particle, e_mix=numpy.nan, e_triplet=numpy.nan,
                   e_singlet=numpy.nan, exc_triplet=numpy.nan, exc_singlet=numpy.nan,
                   spin_square_mix=numpy.nan, spin_square_triplet=numpy.nan, grad=numpy.nan,
                   converged=False, error='')
        try:
            mix = method(mom_excitation(mf_gs, hole, particle, 0), occupation='imom',
                         **kwargs).run()
            trip = method(mom_triplet(mf_gs, hole, particle), occupation='imom',
                          **kwargs).run()
        except (ValueError, numpy.linalg.LinAlgError, FloatingPointError) as err:
            rec['error'] = str(err)
            log.warn('Ziegler %d -> %d: failed (%s)', hole, particle, err)
            records.append(rec)
            continue
        rec['e_mix'], rec['e_triplet'] = float(mix.e_tot), float(trip.e_tot)
        rec['e_singlet'] = float(ziegler_singlet(mix.e_tot, trip.e_tot))
        rec['exc_triplet'] = rec['e_triplet'] - gs.e_tot
        rec['exc_singlet'] = rec['e_singlet'] - gs.e_tot
        rec['spin_square_mix'] = float(mix.spin_square()[0])
        rec['spin_square_triplet'] = float(trip.spin_square()[0])
        rec['grad'] = max(_residual(mix), _residual(trip))
        rec['converged'] = bool(mix.converged and trip.converged)
        if not rec['converged']:
            log.warn('Ziegler %d -> %d: not converged (|F_ov| = %.1e)', hole, particle, rec['grad'])
        if abs(rec['spin_square_triplet'] - 2) > .1:
            log.warn('Ziegler %d -> %d: the Ms = 1 determinant is spin contaminated '
                     '(<S^2> = %.3f)', hole, particle, rec['spin_square_triplet'])
        records.append(rec)
    return gs, records
