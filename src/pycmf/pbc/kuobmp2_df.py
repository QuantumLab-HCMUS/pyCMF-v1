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
OBMP2 with k-point sampling, unrestricted reference, density-fitted integrals.
EXPERIMENTAL.

    >>> from pyscf.pbc import gto, scf
    >>> from pycmf.pbc import KUOBMP2
    >>> mf = scf.KUHF(cell, cell.make_kpts([2, 2, 2])).density_fit().run()
    >>> mp = KUOBMP2(mf).run()
    >>> mp.e_tot, mp.band_gap(), mp.ipea()

Exported as ``pycmf.pbc.KUOBMP2``.  Rewrite of :mod:`pycmf.pbc.kuobmp2`
(the deprecated four-index code of version 0.2, ``pycmf.pbc.KUOBMP2_v02``) on
the three-index integrals of :mod:`pycmf.pbc.kintegrals` and the correlation
potential of :mod:`pycmf.pbc.kubch`.  The interface is that of
:class:`pycmf.pbc.kobmp2.KOBMP2`: BCH order 1 or 2 (default), spin-component
scaling (``c_os``, ``c_ss``), frozen orbitals, k-point symmetry with the
little-group reduction, and the second-order IP/EA corrections
(:meth:`KUOBMP2.ipea`, :mod:`pycmf.pbc.kuipea`).  For a closed-shell
reference it reproduces KOBMP2.

The channels of the self-consistent loop are the irreducible k-points of the
alpha spin followed by those of the beta spin.
'''

import warnings

import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc import scf as pbc_scf
from pyscf.pbc.lib import kpts as libkpts
from pyscf.pbc.lib import kpts_helper

from pycmf.core import mpi, occupation, scf_loop, status
from pycmf.mol.obmp2 import Intermediates
from pycmf.pbc import kintegrals, kubch
from pycmf.pbc.ksymm import KSymmetry


def _as_kuhf(mf):
    '''Unrestricted k-point Hartree-Fock object on the full k-mesh.'''
    if isinstance(getattr(mf, 'kpts', None), libkpts.KPoints):
        mf = mf.to_khf()
    if hasattr(mf, 'xc'):
        raise NotImplementedError('KUOBMP2 needs a k-point Hartree-Fock reference; '
                                  'got %s' % mf.__class__.__name__)
    if isinstance(mf, pbc_scf.khf.KRHF):
        mf = mf.to_uhf()
    if not isinstance(mf, pbc_scf.kuhf.KUHF):
        raise TypeError('KUOBMP2 requires a KUHF (or KRHF) object, got %s'
                        % mf.__class__.__name__)
    return mf


class KUOBMP2(lib.StreamObject):
    '''Self-consistent one-body MP2 for periodic systems, unrestricted
    reference, density-fitted integrals.

    Args:
        mf : converged KUHF object (a KRHF object is converted)
        frozen : int or list of int
            Orbitals excluded from the amplitudes, in both spin channels and
            at every k-point: the lowest ``frozen`` orbitals, or the orbitals
            with the given (energy-ordered) indices.  As in KOBMP2 they are
            still relaxed by the correlated Fock operator.
        kpt_symmetry : overrides the class attribute (True, 'time_reversal'
            or False)
        mo_coeff, mo_occ : starting orbitals and occupations (pairs (alpha,
            beta) of lists over the k-points); default: those of ``mf``.
            Keyword arguments; the third positional argument is
            ``kpt_symmetry``, unlike the 0.2 class.

    Attributes:
        as for :class:`pycmf.pbc.kobmp2.KOBMP2`: conv_tol, conv_tol_grad,
        max_cycle, diis, diis_space, diis_start_cycle, bch_order (2 by
        default, or 1), c_os, c_ss, level_shift, kpt_symmetry, little_group,
        single_precision, with_df

    Saved results:
        converged, e_tot, e_corr (e_tot - E(KUHF)), e_ref (HF energy of the
        OBMP2 determinant), mo_energy, mo_coeff, mo_occ (pairs (alpha, beta)
        of lists over all k-points of the mesh, occupied orbitals first),
        ip, ea (after :meth:`ipea`)
    '''

    conv_tol = 1e-8
    conv_tol_grad = None
    max_cycle = 100
    bch_order = 2
    c_os = 1.
    c_ss = 1.
    level_shift = 0.
    occupation = 'aufbau'
    diis = True
    diis_space = 8
    diis_start_cycle = 1
    kpt_symmetry = True
    #: store the three-index (ov) tensors in single precision
    single_precision = False
    #: reduce the sum over kb by the little group of kj (see pycmf.pbc.kbch)
    little_group = True

    _keys = {'conv_tol', 'conv_tol_grad', 'max_cycle', 'bch_order', 'c_os', 'c_ss',
             'level_shift', 'occupation', 'diis', 'diis_space', 'diis_start_cycle',
             'kpt_symmetry', 'cell', 'mol', 'kpts', 'nkpts', 'max_memory', 'frozen',
             'with_df', 'mo_energy', 'mo_coeff', 'mo_occ', 'converged', 'e_tot',
             'e_corr', 'e_ref', 'e_hf', 'fock_hf', 'ip', 'ea', 'single_precision',
             'little_group'}

    def __init__(self, mf, frozen=None, kpt_symmetry=None, mo_coeff=None, mo_occ=None):
        status.experimental('KUOBMP2 (DF)')
        mf = _as_kuhf(mf)
        self._scf = mf
        self.cell = self.mol = mf.cell
        self.kpts = numpy.asarray(mf.kpts).reshape(-1, 3)
        self.nkpts = len(self.kpts)
        self.verbose = self.cell.verbose
        self.stdout = self.cell.stdout
        self.max_memory = mf.max_memory
        self.frozen = frozen
        if kpt_symmetry is not None:
            self.kpt_symmetry = kpt_symmetry
        self.with_df = None

        self.mo_energy = None
        # starting orbitals (pairs (alpha, beta) of lists over the k-points);
        # default: those of the mean field
        self.mo_coeff = mf.mo_coeff if mo_coeff is None else mo_coeff
        self.mo_occ = mf.mo_occ if mo_occ is None else mo_occ
        self.converged = False
        self.e_hf = getattr(mf, 'e_tot', None)
        self.e_tot = None
        self.e_corr = None
        self.e_ref = None
        self.fock_hf = None
        self.ip = None
        self.ea = None
        self._se = None
        self._sym = None
        self._ints = None
        self._cache = {}
        self._last = None

    # ---- setup
    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('')
        log.info('******** %s ********', self.__class__)
        log.info('nkpts = %d', self.nkpts)
        log.info('bch_order = %d', self.bch_order)
        log.info('c_os = %g  c_ss = %g', self.c_os, self.c_ss)
        log.info('level_shift = %g', self.level_shift)
        log.info('frozen = %s', self.frozen)
        log.info('conv_tol = %g', self.conv_tol)
        log.info('max_cycle = %d', self.max_cycle)
        log.info('DIIS = %s, space = %d', self.diis, self.diis_space)
        log.info('kpt_symmetry = %s', self.kpt_symmetry)
        log.info('MPI processes = %d', mpi.size)
        log.info('max_memory %d MB (current use %d MB)', self.max_memory, lib.current_memory()[0])
        return self

    def density_fit(self, auxbasis=None, with_df=None):
        '''Choose the density fitting of the correlation potential: a GDF
        object, or an auxiliary basis for a new one.'''
        self.with_df = kintegrals.as_gdf(self._scf, auxbasis, with_df)
        self._ints = None
        return self

    def get_ovlp(self):
        '''Overlap matrices of the channels of the self-consistent loop
        (irreducible k-points, alpha then beta).'''
        s1e = self._overlap()
        return [s1e[k] for k in self._sym.ibz2bz] * 2

    def _overlap(self):
        if 's1e' not in self._cache:
            self._cache['s1e'] = numpy.asarray(self._scf.get_ovlp())
        return self._cache['s1e']

    def _hcore(self):
        if 'h1e' not in self._cache:
            self._cache['h1e'] = numpy.asarray(mpi.root_call(self._scf.get_hcore))
        return self._cache['h1e']

    def _kconserv(self):
        if 'kconserv' not in self._cache:
            self._cache['kconserv'] = kpts_helper.get_kconserv(self.cell, self.kpts)
        return self._cache['kconserv']

    def _init_orbitals(self):
        '''Orbitals of the mean field at all k-points, occupied first.

        Returns:
            mo_energy, mo_coeff, nocc : pairs (alpha, beta) of lists over the
            k-points of the mesh
        '''
        s1e = self._overlap()
        mo_e = self._scf.mo_energy if self.mo_energy is None else self.mo_energy
        out = ([], []), ([], []), ([], [])
        for s in (0, 1):
            for k, (e, c, o) in enumerate(zip(mo_e[s], self.mo_coeff[s], self.mo_occ[s])):
                e, c, o = numpy.asarray(e), numpy.asarray(c), numpy.asarray(o)
                if abs(o[o > 1e-8] - 1).max(initial=0.) > 1e-8:
                    raise NotImplementedError('fractional occupations')
                keep = numpy.einsum('pi,pi->i', c.conj(), s1e[k].dot(c)).real > .5
                e, c, n = occupation.sort_by_occupation(e[keep], c[:, keep], o[keep])
                out[0][s].append(e)
                out[1][s].append(c)
                out[2][s].append(int(n))
        return out

    def _init_symmetry(self, mo_energy, mo_coeff, nocc, log):
        '''Irreducible k-points; fall back to the full mesh if one of the
        spin channels of the mean field does not have the symmetry of the
        crystal.'''
        mode = self.kpt_symmetry
        if mode not in (True, False, 'time_reversal'):
            raise ValueError("kpt_symmetry must be True, False or 'time_reversal'")
        sym = KSymmetry(self.cell, self.kpts, space_group=(mode is True), time_reversal=bool(mode))
        if not sym.trivial:
            err = 0.
            for s in (0, 1):
                mo_bz = sym.expand([mo_coeff[s][k] for k in sym.ibz2bz])
                for k, i in enumerate(sym.bz2ibz):
                    kr = sym.ibz2bz[i]
                    n = nocc[s][k]
                    if n != nocc[s][kr] or mo_energy[s][k].size != mo_energy[s][kr].size:
                        err = numpy.inf
                        break
                    err = max(err, abs(mo_energy[s][k] - mo_energy[s][kr]).max())
                    d0 = mo_coeff[s][k][:, :n].dot(mo_coeff[s][k][:, :n].conj().T)
                    d1 = mo_bz[k][:, :n].dot(mo_bz[k][:, :n].conj().T)
                    err = max(err, abs(d0 - d1).max())
            if err > 1e-4:
                log.warn('The mean-field solution does not have the symmetry of the '
                         'k-point mesh (deviation %.2g); k-point symmetry is not used.', err)
                sym = KSymmetry(self.cell, self.kpts, space_group=False, time_reversal=False)
        log.info('k-points: %d in the mesh, %d irreducible (%d symmetry operations)',
                 sym.nkpts, sym.nibz, sym.nops)
        return sym

    def _active(self, nocc, nmo, mo_energy=None):
        '''Index arrays of the correlated occupied and virtual orbitals of one
        spin channel.'''
        frozen = self.frozen
        if frozen is None:
            frozen = []
        elif isinstance(frozen, (int, numpy.integer)):
            frozen = range(frozen)
        frozen = set(int(x) for x in frozen)
        occ = [numpy.array([i for i in range(n) if i not in frozen], dtype=int) for n in nocc]
        vir = [numpy.array([a for a in range(n, m) if a not in frozen], dtype=int)
               for n, m in zip(nocc, nmo)]
        if frozen and mo_energy is not None and not self._cache.get('frozen_cuts_level'):
            for k, e in enumerate(mo_energy):
                for p in range(len(e) - 1):
                    if ((p in frozen) != (p + 1 in frozen)) and abs(e[p + 1] - e[p]) < 1e-6:
                        warnings.warn('KUOBMP2: the frozen orbitals cut the degenerate level '
                                      '%d/%d at k-point %d; the energy then depends on the '
                                      'arbitrary rotation of the degenerate orbitals.'
                                      % (p, p + 1, k))
                        self._cache['frozen_cuts_level'] = True
                        return occ, vir
        return occ, vir

    def _make_ints(self):
        '''One KDFInts object per spin channel; they share the cache of the
        AO three-index tensors, so that each tensor is read once per cycle.'''
        if self.with_df is None:
            self.with_df = kintegrals.as_gdf(self._scf)
        ints = tuple(kintegrals.KDFInts(self.with_df, self.kpts, self.max_memory // 2,
                                        self.verbose, self.stdout) for s in (0, 1))
        ints[1]._ao = ints[0]._ao
        return ints

    # ---- one cycle
    def _hf_part(self, dm, h1e):
        '''UHF potential (alpha, beta) and energy of the density matrices ``dm``
        (2, nk, nao, nao).'''
        mf = self._scf
        vhf = numpy.asarray(mf.get_veff(self.cell, dm))
        e_hf = mf.energy_elec(dm, h1e, vhf)[0].real + mf.energy_nuc()
        return vhf, float(e_hf)

    def build(self, mo_energy, mo_coeff, nocc):
        '''Correlated Fock matrices and energy for a given set of orbitals.

        All arguments are lists over the channels (irreducible k-points of
        the alpha spin, then of the beta spin); orbitals are ordered as
        [occupied | virtual].
        '''
        log = logger.new_logger(self)
        cput0 = (logger.process_clock(), logger.perf_counter())
        sym = self._sym
        nk = sym.nkpts
        nibz = sym.nibz
        if mpi.comm is not None:
            mo_energy, mo_coeff = mpi.bcast((mo_energy, mo_coeff))
        s1e = self._overlap()
        h1e = self._hcore()

        # orbitals of the full zone in a symmetry-consistent gauge
        spins = (0, 1)
        chan = [slice(0, nibz), slice(nibz, 2 * nibz)]
        mo_bz = [sym.expand(mo_coeff[chan[s]]) for s in spins]
        e_bz = [sym.expand_scalar(mo_energy[chan[s]]) for s in spins]
        nocc_bz = [sym.expand_scalar(nocc[chan[s]]) for s in spins]
        nmo_bz = [[c.shape[1] for c in mo_bz[s]] for s in spins]
        occ, vir = zip(*[self._active(nocc_bz[s], nmo_bz[s], e_bz[s]) for s in spins])

        dm = numpy.asarray([[c[:, :n].dot(c[:, :n].conj().T) for c, n in zip(mo_bz[s], nocc_bz[s])]
                            for s in spins])
        vhf, e_hf = mpi.root_call(self._hf_part, dm, h1e)
        fock_hf_ao = [h1e + vhf[s] for s in spins]
        fock_hf = [[c.conj().T.dot(f).dot(c) for c, f in zip(mo_bz[s], fock_hf_ao[s])]
                   for s in spins]
        cput1 = log.timer_debug1('HF part', *cput0)

        if self._ints is None:
            self._ints = self._make_ints()
        ints = self._ints
        nrows = len(set(mpi.split(range(nk))) | set(int(k) for k in sym.ibz2bz))
        for s in spins:
            ints[s].single_precision = self.single_precision
            ints[s].update(mo_bz[s], occ[s], vir[s], nrows, nocc_bz[s])
            ints[s].build_rows()
        cput1 = log.timer_debug1('(ov) integrals', *cput1)

        little = self.little_group and not self._cache.get('frozen_cuts_level', False)
        v, c0, rdm = kubch.correlation_potential(
            ints, sym, self._kconserv(), e_bz, mo_bz, s1e, fock_hf, occ, vir,
            self.c_os, self.c_ss, self.level_shift, self.bch_order, log, little_group=little)
        log.debug1('  reading AO integrals %.2f s, transformation %.2f s',
                   ints[0].t_ao + ints[1].t_ao, ints[0].t_mo + ints[1].t_mo)
        for s in spins:
            ints[s].t_ao = ints[s].t_mo = 0.
        log.timer_debug1('correlation potential', *cput1)

        e_c = c0
        fock_ao, fock_mo, dm_chan = [], [], []
        for s in spins:
            for i, k in enumerate(sym.ibz2bz):
                n = nocc[chan[s]][i]
                e_c += sym.star[i] / nk * numpy.trace(v[s][i][:n, :n]).real
                sc = s1e[k].dot(mo_bz[s][k])
                f = fock_hf_ao[s][k] + sc.dot(v[s][i]).dot(sc.conj().T)
                c = mo_coeff[chan[s]][i]
                fock_ao.append(f)
                fock_mo.append(c.conj().T.dot(f).dot(c))
                dm_chan.append(c[:, :n].dot(c[:, :n].conj().T))

        im = Intermediates()
        im.e_ref = im.e_hf = e_hf
        im.e_corr = e_c
        im.e_tot = e_hf + e_c
        im.dm_chan = dm_chan
        im.fock_ao = fock_ao
        im.fock_mo = fock_mo
        im.fock_hf = fock_hf
        im.v = v
        im.c0 = c0
        im.rdm = rdm
        im.nocc = list(nocc)
        return im

    # ---- driver
    def kernel(self):
        '''Run the self-consistent calculation and return the total energy
        per unit cell.'''
        if mpi.rank > 0:
            self.verbose = 0
        log = logger.new_logger(self)
        if self.verbose >= logger.WARN:
            self.check_sanity()
        self.dump_flags()
        if self.occupation != 'aufbau':
            raise NotImplementedError("only occupation='aufbau' for periodic systems")
        mo_energy, mo_coeff, nocc = mpi.bcast(self._init_orbitals())
        sym = self._sym = self._init_symmetry(mo_energy, mo_coeff, nocc, log)
        self._ints = None
        self._cache.pop('frozen_cuts_level', None)
        ibz = sym.ibz2bz
        nibz = sym.nibz
        pick = lambda x: [x[s][k] for s in (0, 1) for k in ibz]
        self.converged, self.e_tot, mo_energy, mo_coeff, im = scf_loop.kernel(
            self, pick(mo_energy), pick(mo_coeff), pick(nocc))

        chan = [slice(0, nibz), slice(nibz, 2 * nibz)]
        self.mo_energy = [sym.expand_scalar(mo_energy[c]) for c in chan]
        self.mo_coeff = [sym.expand(mo_coeff[c]) for c in chan]
        self.mo_occ = [self._occupations(self.mo_energy[s], sym.expand_scalar(im.nocc[chan[s]]))
                       for s in (0, 1)]
        self.e_ref = im.e_ref
        self.e_corr = self.e_tot - self.e_hf if self.e_hf is not None else None
        self.fock_hf = im.fock_hf
        self._last = im
        self._ints = None
        self._finalize()
        return self.e_tot

    @staticmethod
    def _occupations(mo_energy, nocc):
        out = []
        for e, n in zip(mo_energy, nocc):
            o = numpy.zeros(e.size)
            o[:n] = 1
            out.append(o)
        return out

    def _finalize(self):
        log = logger.new_logger(self)
        if self.converged:
            log.note('%s converged', self.__class__.__name__)
        else:
            log.warn('%s not converged in %d cycles', self.__class__.__name__, self.max_cycle)
        log.note('E(%s) = %.15g  E_corr = %s', self.__class__.__name__, self.e_tot,
                 'n/a' if self.e_corr is None else '%.15g' % self.e_corr)
        return self

    # ---- results
    def get_fock(self):
        '''Correlated Fock matrices (AO basis), (alpha, beta) at all k-points
        of the mesh.'''
        im, sym = self._last, self._sym
        nibz = sym.nibz
        out = []
        for s in (0, 1):
            f = numpy.asarray(im.fock_ao[s * nibz:(s + 1) * nibz])
            out.append(f if sym.trivial else numpy.asarray(sym.kd.transform_fock(f)))
        return numpy.asarray(out)

    def ip_koopmans(self):
        '''Ionization potential: minus the valence band maximum on the mesh
        (both spins).'''
        return -max(e[o > 0].max() for s in (0, 1)
                    for e, o in zip(self.mo_energy[s], self.mo_occ[s]) if (o > 0).any())

    def ea_koopmans(self):
        '''Electron affinity: minus the conduction band minimum on the mesh
        (both spins).'''
        return -min(e[o == 0].min() for s in (0, 1)
                    for e, o in zip(self.mo_energy[s], self.mo_occ[s]) if (o == 0).any())

    def band_gap(self):
        '''Gap between the eigenvalues of the correlated Fock matrices on the
        k-mesh (both spins).  These eigenvalues are not removal and addition
        energies; see :meth:`ipea` for the quasiparticle gap.'''
        return self.ip_koopmans() - self.ea_koopmans()

    def init_from_scf(self):
        '''Take the orbitals and energies of the mean field without running
        OBMP2 (for conventional second-order quasiparticle energies).'''
        log = logger.new_logger(self)
        mo_energy, mo_coeff, nocc = mpi.bcast(self._init_orbitals())
        sym = self._sym = self._init_symmetry(mo_energy, mo_coeff, nocc, log)
        ibz = sym.ibz2bz
        self.mo_energy = [sym.expand_scalar([mo_energy[s][k] for k in ibz]) for s in (0, 1)]
        self.mo_coeff = [sym.expand([mo_coeff[s][k] for k in ibz]) for s in (0, 1)]
        self.mo_occ = [self._occupations(self.mo_energy[s],
                                         sym.expand_scalar([nocc[s][k] for k in ibz]))
                       for s in (0, 1)]
        return self

    def self_energy(self, nvir=2, kpts_index=None, grid=None, mo_energy=None, nocc=None,
                    scaling='linear', symmetry=True):
        '''Tabulated second-order self-energy of the bands, per spin channel,
        see :func:`pycmf.pbc.kuipea.self_energy`.  The result (a pair (alpha,
        beta) of lists over the k-points) is kept in ``self._se``.'''
        from pycmf.pbc import kuipea
        self._se = kuipea.self_energy(self, nvir, kpts_index, grid, mo_energy, nocc, scaling,
                                      symmetry)
        return self._se

    def quasiparticle_gap(self, scheme='static', reference='obmp2'):
        '''(direct gap at the first computed k-point, smallest gap on the mesh)
        from the quasiparticle energies of both spin channels; needs
        :meth:`self_energy`.  The direct gap is taken over both spins and can be
        a spin-flip gap; :func:`pycmf.pbc.kuipea.gaps` also returns the
        same-spin direct gaps.'''
        from pycmf.pbc import kuipea
        return kuipea.gaps(self._se, scheme, reference)[:2]

    def ipea(self, nvir=4, kpts_index=None):
        '''Second-order IP/EA corrections (IPEA-KUOBMP2), see
        :mod:`pycmf.pbc.kuipea`.

        Sets ``self.ip`` and ``self.ea`` (pairs (alpha, beta) of lists over
        the k-points; all correlated occupied bands and the ``nvir`` lowest
        virtual bands of each spin) and returns the quasiparticle gap
        min(IP) - max(EA) on the mesh, over both spins.
        '''
        from pycmf.pbc import kuipea
        self.ip, self.ea = kuipea.kernel(self, nvir, kpts_index)
        return kuipea.gaps(self._se, 'static', 'obmp2')[1]

    # ---- names of the four-index implementation
    niter = property(lambda self: self.max_cycle,
                     lambda self, x: setattr(self, 'max_cycle', x))
    thresh = property(lambda self: self.conv_tol,
                      lambda self, x: setattr(self, 'conv_tol', x))
    shift = property(lambda self: self.level_shift,
                     lambda self, x: setattr(self, 'level_shift', x))
    ene_tot = property(lambda self: self.e_tot)
