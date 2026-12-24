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


def _new_uhf(mf_gs, mol):
    '''A UHF object for ``mol`` with the integrals of ``mf_gs``: with density
    fitting, the DF object (and its tensor) of the reference is shared, so
    that the excited determinants see the same Hamiltonian as the ground
    state and the DF tensor is not built again (it does not depend on Ms).'''
    mf = scf.UHF(mol)
    with_df = getattr(mf_gs, 'with_df', None)
    if with_df is not None:
        mf = mf.density_fit()
        mf.with_df = with_df
    return mf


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
    mf = scf.addons.mom_occ(_new_uhf(mf_gs, mf_gs.mol), mo_coeff, occ)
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
    mf = scf.addons.mom_occ(_new_uhf(mf_gs, mol), mo_coeff, occ)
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


# ---------------------------------------------------------------------------
# General configurations: doubles, spin flips, core holes, charge transfer
# ---------------------------------------------------------------------------

_SPIN = {'a': 0, 'b': 1, 0: 0, 1: 1}


def _moves(moves):
    '''Normalize ``moves`` to a tuple of (hole, hole_spin, particle, particle_spin).

    Each move is (hole, particle, spin) for a same-spin excitation or
    (hole, hole_spin, particle, particle_spin); spins are 0/1 or 'a'/'b'.'''
    out = []
    for m in moves:
        if len(m) == 3:
            h, p, s = m
            hs = ps = s
        elif len(m) == 4:
            h, hs, p, ps = m
        else:
            raise ValueError('A move is (hole, particle, spin) or '
                             '(hole, hole_spin, particle, particle_spin): %r' % (m,))
        if hs not in _SPIN or ps not in _SPIN:
            raise ValueError('Spin must be 0, 1, "a" or "b": %r' % (m,))
        out.append((int(h), _SPIN[hs], int(p), _SPIN[ps]))
    if not out:
        raise ValueError('No moves given.')
    return tuple(out)


def configuration_label(moves):
    '''Label of a configuration.  A single same-spin excitation keeps the label
    of :func:`channel_label` (``h4_p5_a``); any other configuration is labelled
    by its holes and particles with their spins, e.g. ``h4a_h4b_p5a_p5b`` for
    the closed-shell double 4^2 -> 5^2 and ``h4b_p5a`` for the Ms = 1 triplet.'''
    mv = _moves(moves)
    if len(mv) == 1 and mv[0][1] == mv[0][3]:
        return channel_label(mv[0][0], mv[0][2], mv[0][1])
    holes = sorted((h, hs) for h, hs, _, _ in mv)
    parts = sorted((p, ps) for _, _, p, ps in mv)
    return '_'.join(['h%d%s' % (h, 'ab'[s]) for h, s in holes]
                    + ['p%d%s' % (p, 'ab'[s]) for p, s in parts])


def configuration_occupation(mf_gs, moves):
    '''Occupation numbers (2, nmo) of ``mf_gs`` after the ``moves`` and the
    change of 2 Ms.  Raises ValueError if a hole is empty or a particle is
    already occupied at the time of its move.'''
    mf_gs = _uhf(mf_gs)
    occ = numpy.array(mf_gs.mo_occ, copy=True)
    nmo = occ.shape[1]
    dspin = 0
    for h, hs, p, ps in _moves(moves):
        if not (0 <= h < nmo and 0 <= p < nmo):
            raise ValueError('Orbital index outside 0..%d' % (nmo - 1))
        if occ[hs, h] < .5:
            raise ValueError('hole %d (spin %d) is empty' % (h, hs))
        occ[hs, h] = 0
        if occ[ps, p] > .5:
            raise ValueError('particle %d (spin %d) is already occupied' % (p, ps))
        occ[ps, p] = 1
        dspin += (1 - 2 * ps) - (1 - 2 * hs)
    return occ, dspin


def mom_configuration(mf_gs, moves, conv_tol=None, max_cycle=None):
    '''MOM-UHF solution of an arbitrary configuration of ``mf_gs``.

    Generalizes :func:`mom_excitation` (one same-spin move) and
    :func:`mom_triplet` (one beta -> alpha move) to several moves, e.g. the
    closed-shell double excitation i^2 -> a^2::

        mom_configuration(mf_gs, [(i, a, 0), (i, a, 1)])

    Args:
        mf_gs : converged HF of the reference (RHF or UHF); not modified
        moves : list of (hole, particle, spin) or
            (hole, hole_spin, particle, particle_spin); applied in order,
            spins 0/1 or 'a'/'b'
    Returns:
        the MOM-UHF object; its molecule is a copy of ``mf_gs.mol`` with the
        new spin when Ms changes.  A warning is printed if it did not converge.
    '''
    mf_gs = _uhf(mf_gs)
    mo_coeff = numpy.asarray(mf_gs.mo_coeff)
    occ, dspin = configuration_occupation(mf_gs, moves)
    mol = mf_gs.mol
    if dspin:
        mol = mol.copy()
        mol.spin = mf_gs.mol.spin + dspin
        mol.build(False, False)
    mf = scf.addons.mom_occ(_new_uhf(mf_gs, mol), mo_coeff, occ)
    mf.conv_tol = mf_gs.conv_tol if conv_tol is None else conv_tol
    mf.max_cycle = mf_gs.max_cycle if max_cycle is None else max_cycle
    mf.verbose = mf_gs.verbose
    mf.kernel(mf.make_rdm1(mo_coeff, occ))
    if not mf.converged:
        logger.warn(mf, 'MOM-UHF for %s not converged', configuration_label(moves))
    return mf


def single_configurations(channels, spins=(0, 1)):
    '''Same-spin single excitations of ``channels`` (from :func:`select_channels`)
    as configurations (label, moves); labels as :func:`channel_label`.'''
    return [(channel_label(int(c[0]), int(c[1]), s), ((int(c[0]), s, int(c[1]), s),))
            for c in channels for s in spins]


def triplet_configurations(channels):
    '''Ms = 1 triplets (beta electron of the hole -> alpha particle) of
    ``channels`` as configurations (label, moves).  All have Ms = 1: they form
    a NOCI basis of their own, without the ground state.'''
    out = []
    for c in channels:
        mv = ((int(c[0]), 1, int(c[1]), 0),)
        out.append((configuration_label(mv), mv))
    return out


def double_configurations(mf_gs, channels, open_shell=False):
    '''Double excitations of a closed-shell reference built from ``channels``.

    Every channel i -> a gives the closed-shell double i^2 -> a^2 (one
    determinant, a singlet).  With ``open_shell=True`` every pair of channels
    (i -> a, j -> b) with i != j and a != b also gives the four Ms = 0
    determinants (i->a alpha, j->b beta), (i->a beta, j->b alpha),
    (i->b alpha, j->a beta), (i->b beta, j->a alpha); NOCI combines them into
    the singlets, triplets and quintet of the open-shell double.  Pairs that
    share a hole or a particle give the doubles i^2 -> a b and i j -> a^2 (two
    determinants each).

    Args:
        mf_gs : closed-shell HF of the reference (for the orbital energies)
        channels : list of (hole, particle) or (hole, particle, gap)
    Returns:
        list of (label, moves, gap): gap = sum of HF orbital gaps (Hartree);
        sorted by gap.  Duplicates are removed.
    '''
    mf = _uhf(mf_gs)
    e = numpy.asarray(mf.mo_energy).mean(axis=0)
    chans = [(int(c[0]), int(c[1])) for c in channels]
    configs = {}

    def add(mv):
        lab = configuration_label(mv)
        if lab not in configs:
            gap = sum(e[p] - e[h] for h, _, p, _ in _moves(mv))
            configs[lab] = (lab, _moves(mv), float(gap))

    for i, a in chans:
        add([(i, a, 0), (i, a, 1)])
    if open_shell:
        for n, (i, a) in enumerate(chans):
            for j, b in chans[n + 1:]:
                if (i, a) == (j, b):
                    continue
                if i == j and a == b:
                    continue
                if i == j:      # i^2 -> a b
                    add([(i, a, 0), (i, b, 1)])
                    add([(i, b, 0), (i, a, 1)])
                elif a == b:    # i j -> a^2
                    add([(i, a, 0), (j, a, 1)])
                    add([(j, a, 0), (i, a, 1)])
                else:
                    add([(i, a, 0), (j, b, 1)])
                    add([(i, a, 1), (j, b, 0)])
                    add([(i, b, 0), (j, a, 1)])
                    add([(i, b, 1), (j, a, 0)])
    return sorted(configs.values(), key=lambda c: (c[2], c[0]))


def _ao_weights(mol, coeff, atoms):
    '''Lowdin weight of each column of ``coeff`` on the AOs of ``atoms``.'''
    import scipy.linalg
    s = mol.intor_symmetric('int1e_ovlp')
    x = scipy.linalg.sqrtm(s).real.dot(coeff)
    idx = [i for i, lab in enumerate(mol.ao_labels(fmt=False)) if lab[0] in set(atoms)]
    return numpy.einsum('pi,pi->i', x[idx], x[idx])


def _atom_ids(mol, atoms):
    '''Atom indices from indices or element symbols (all atoms of that element).'''
    out = []
    for a in atoms:
        if isinstance(a, str):
            ids = [k for k in range(mol.natm) if mol.atom_pure_symbol(k).lower() == a.lower()]
            if not ids:
                raise ValueError('No atom %r in the molecule' % a)
            out.extend(ids)
        else:
            out.append(int(a))
    return sorted(set(out))


def select_core_channels(mf_gs, atoms, nvirt=8, ncore_per_atom=1, min_weight=.9):
    '''Core excitations (XAS channels): core hole on ``atoms`` -> low virtuals.

    The core orbitals of each atom are the ``ncore_per_atom`` lowest occupied
    orbitals with Lowdin weight >= ``min_weight`` on that atom (1s for
    ncore_per_atom = 1; for symmetry-equivalent atoms the canonical core
    orbitals are delocalized and are then taken from the combined weight).

    MOM keeps the hole at the HF level; the correlated re-optimization uses
    IMOM in :func:`pycmf.mol.noci.make_basis`.  The valence excitations are
    left out (core-valence separation): a NOCI basis of the ground state and
    these channels gives the core-excited states and their transition moments
    from the ground state.

    Returns:
        list of (hole, particle, gap in Hartree) sorted by gap, as
        :func:`select_channels`
    '''
    mf = _uhf(mf_gs)
    mol = mf.mol
    e = numpy.asarray(mf.mo_energy)
    occ = numpy.asarray(mf.mo_occ)
    occidx = numpy.where(numpy.all(occ > .5, axis=0))[0]
    viridx = numpy.where(numpy.all(occ < .5, axis=0))[0]
    ids = _atom_ids(mol, atoms)
    c = numpy.asarray(mf.mo_coeff)[0]
    w = _ao_weights(mol, c[:, occidx], ids)
    core = [int(i) for i, wi in zip(occidx, w) if wi >= min_weight]
    core = sorted(core, key=lambda i: e[0, i])[:ncore_per_atom * len(ids)]
    if not core:
        raise ValueError('No occupied orbital with weight >= %g on atoms %s'
                         % (min_weight, ids))
    chans = [(i, int(a), float(numpy.mean(e[:, a] - e[:, i])))
             for i in core for a in viridx[:nvirt]]
    chans.sort(key=lambda ch: (ch[2], ch[0], ch[1]))
    return chans


def select_ct_channels(mf_gs, donor, acceptor, nchannels=None, min_weight=.8,
                       both_directions=False):
    '''Charge-transfer single excitations: hole on ``donor``, particle on
    ``acceptor``.

    ``donor`` and ``acceptor`` are lists of atom indices or element symbols.
    A channel i -> a is kept if the Lowdin weight of i on the donor and of a
    on the acceptor are both >= ``min_weight``.  With ``both_directions`` the
    acceptor -> donor channels are added.  Ordered by the HF orbital gap as
    :func:`select_channels`.

    Returns:
        list of (hole, particle, gap in Hartree)
    '''
    mf = _uhf(mf_gs)
    mol = mf.mol
    d, a = _atom_ids(mol, donor), _atom_ids(mol, acceptor)
    if set(d) & set(a):
        raise ValueError('donor and acceptor share atoms %s' % sorted(set(d) & set(a)))
    c = numpy.asarray(mf.mo_coeff)[0]
    wd, wa = _ao_weights(mol, c, d), _ao_weights(mol, c, a)
    keep = []
    for h, p, gap in select_channels(mf_gs):
        if wd[h] >= min_weight and wa[p] >= min_weight:
            keep.append((h, p, gap))
        elif both_directions and wa[h] >= min_weight and wd[p] >= min_weight:
            keep.append((h, p, gap))
    if nchannels is not None:
        keep = keep[:nchannels]
    return keep
