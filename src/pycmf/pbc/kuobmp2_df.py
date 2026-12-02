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

Rewrite of :mod:`pycmf.pbc.kuobmp2` using three-index DF integrals
(:mod:`pycmf.pbc.kintegrals`) and the correlation potential module
:mod:`pycmf.pbc.kubch`.  No four-index quantities are stored.
'''

import numpy
import scipy.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc import scf as pbc_scf
from pyscf.pbc.lib import kpts_helper

from pycmf.core import scf_loop, status
from pycmf.pbc import kintegrals, kubch
from pycmf.pbc.ksymm import KSymmetry


class Intermediates:
    pass


class KUOBMP2(lib.StreamObject):
    '''Unrestricted orbital-optimised MP2 with k-point sampling (DF).

    Args:
        mf : KUHF (or KRHF, which is auto-converted) mean-field object
        frozen : frozen-core specification (not implemented yet)
    '''

    conv_tol = 1e-10
    conv_tol_grad = None
    max_cycle = 100
    diis = True
    diis_space = 8
    diis_start_cycle = 1

    level_shift = 0.
    c_os = 1.
    c_ss = 1.
    bch_order = 1
    occupation = 'aufbau'
    max_memory = 4000
    single_precision = False

    def __init__(self, mf, frozen=None):
        if isinstance(mf, pbc_scf.khf.KRHF):
            mf = mf.to_uhf()
        if not isinstance(mf, pbc_scf.kuhf.KUHF):
            raise TypeError('KUOBMP2 requires a KUHF (or KRHF) object')
        self._scf = mf
        self.cell = mf.cell
        self.kpts = numpy.asarray(mf.kpts).reshape(-1, 3)
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.max_memory = mf.max_memory
        self.frozen = frozen
        self.with_df = None

        self.mo_energy = None
        self.mo_coeff = None
        self.mo_occ = None
        self.e_tot = None
        self.e_corr = None
        self.e_hf = None
        self.converged = False
        self.fock_hf = None

        self._ints_a = None
        self._ints_b = None
        self._sym = None
        self._cache = {}
        self._last = None
        status.experimental('KUOBMP2 (DF)')

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('')
        log.info('******** %s ********', self.__class__)
        log.info('nkpts = %d', len(self.kpts))
        log.info('c_os = %.4g, c_ss = %.4g', self.c_os, self.c_ss)
        log.info('level_shift = %.4g', self.level_shift)
        log.info('bch_order = %d', self.bch_order)
        log.info('conv_tol = %.4g', self.conv_tol)
        log.info('max_cycle = %d', self.max_cycle)
        if self.frozen:
            log.info('frozen = %s', self.frozen)
        log.info('max_memory %d MB (current use %d MB)',
                 self.max_memory, lib.current_memory()[0])
        return self

    # ---- setup ----
    def _overlap(self):
        if 's1e' not in self._cache:
            self._cache['s1e'] = numpy.asarray(self._scf.get_ovlp())
        return self._cache['s1e']

    def _hcore(self):
        if 'h1e' not in self._cache:
            self._cache['h1e'] = numpy.asarray(self._scf.get_hcore())
        return self._cache['h1e']

    def _kconserv(self):
        if 'kconserv' not in self._cache:
            self._cache['kconserv'] = kpts_helper.get_kconserv(self.cell, self.kpts)
        return self._cache['kconserv']

    def _init_orbitals(self):
        '''Orbitals of the UHF mean field at all k-points.

        Returns:
            mo_energy_a/b, mo_coeff_a/b, nocc_a/b : per k-point
        '''
        mf = self._scf
        s1e = self._overlap()
        mo_e = mf.mo_energy if self.mo_energy is None else self.mo_energy
        mo_c = mf.mo_coeff if self.mo_coeff is None else self.mo_coeff
        mo_o = mf.mo_occ if self.mo_occ is None else self.mo_occ
        nk = len(self.kpts)

        mo_energy_a, mo_energy_b = [], []
        mo_coeff_a, mo_coeff_b = [], []
        nocc_a, nocc_b = [], []

        for k in range(nk):
            ea = numpy.asarray(mo_e[0][k])
            eb = numpy.asarray(mo_e[1][k])
            ca = numpy.asarray(mo_c[0][k])
            cb = numpy.asarray(mo_c[1][k])
            oa = numpy.asarray(mo_o[0][k])
            ob = numpy.asarray(mo_o[1][k])

            # Drop linearly dependent orbitals
            keep_a = numpy.einsum('pi,pi->i', ca.conj(), s1e[k].dot(ca)).real > .5
            keep_b = numpy.einsum('pi,pi->i', cb.conj(), s1e[k].dot(cb)).real > .5

            ea, ca = ea[keep_a], ca[:, keep_a]
            eb, cb = eb[keep_b], cb[:, keep_b]
            oa, ob = oa[keep_a], ob[keep_b]

            # Sort: occupied first
            na = int(round(oa.sum()))
            nb = int(round(ob.sum()))
            idx_a = numpy.argsort(numpy.concatenate([-oa[:na], ea[na:]]))
            idx_b = numpy.argsort(numpy.concatenate([-ob[:nb], eb[nb:]]))
            # Keep occupied orbitals first (they have occ = 1)
            order_a = numpy.concatenate([numpy.where(oa > 0.5)[0],
                                         numpy.where(oa < 0.5)[0]])
            order_b = numpy.concatenate([numpy.where(ob > 0.5)[0],
                                         numpy.where(ob < 0.5)[0]])
            ea, ca = ea[order_a], ca[:, order_a]
            eb, cb = eb[order_b], cb[:, order_b]

            mo_energy_a.append(ea)
            mo_energy_b.append(eb)
            mo_coeff_a.append(ca)
            mo_coeff_b.append(cb)
            nocc_a.append(na)
            nocc_b.append(nb)

        return mo_energy_a, mo_coeff_a, nocc_a, mo_energy_b, mo_coeff_b, nocc_b

    def _active(self, nocc, nmo):
        '''Index arrays of occupied and virtual orbitals (all correlated).'''
        occ = [numpy.arange(n) for n in nocc]
        vir = [numpy.arange(n, m) for n, m in zip(nocc, nmo)]
        return occ, vir

    # ---- Hartree-Fock part ----
    def _hf_part(self, dm_a, dm_b, h1e):
        '''HF potential and energy from unrestricted density matrices.'''
        mf = self._scf
        dm = numpy.array([dm_a, dm_b])
        vhf = numpy.asarray(mf.get_veff(self.cell, dm))
        # vhf is (2, nk, nao, nao)
        e_hf = mf.energy_elec(dm, h1e, vhf)[0].real + mf.energy_nuc()
        return vhf, float(e_hf)

    # ---- one cycle ----
    def build(self, mo_energy, mo_coeff, nocc):
        '''Correlated Fock matrices and energy for a given set of orbitals.

        Args:
            mo_energy : list of 2*nk arrays [e_a(k0)..e_a(kn-1), e_b(k0)..e_b(kn-1)]
            mo_coeff : list of 2*nk arrays
            nocc : list of 2*nk ints
        '''
        log = logger.new_logger(self)
        cput0 = (logger.process_clock(), logger.perf_counter())
        nk = len(self.kpts)

        # Unpack channels: first nk are alpha, last nk are beta
        mo_energy_a = list(mo_energy[:nk])
        mo_energy_b = list(mo_energy[nk:])
        mo_coeff_a = list(mo_coeff[:nk])
        mo_coeff_b = list(mo_coeff[nk:])
        nocc_a = list(nocc[:nk])
        nocc_b = list(nocc[nk:])

        nmo_a = [c.shape[1] for c in mo_coeff_a]
        nmo_b = [c.shape[1] for c in mo_coeff_b]

        s1e = self._overlap()
        h1e = self._hcore()

        occ_a, vir_a = self._active(nocc_a, nmo_a)
        occ_b, vir_b = self._active(nocc_b, nmo_b)

        # Density matrices and HF part
        dm_a = numpy.array([c[:, :n].dot(c[:, :n].conj().T)
                            for c, n in zip(mo_coeff_a, nocc_a)])
        dm_b = numpy.array([c[:, :n].dot(c[:, :n].conj().T)
                            for c, n in zip(mo_coeff_b, nocc_b)])
        vhf, e_hf = self._hf_part(dm_a, dm_b, h1e)
        fock_hf_ao_a = h1e + vhf[0]
        fock_hf_ao_b = h1e + vhf[1]
        fock_hf_a = [c.conj().T.dot(f).dot(c)
                     for c, f in zip(mo_coeff_a, fock_hf_ao_a)]
        fock_hf_b = [c.conj().T.dot(f).dot(c)
                     for c, f in zip(mo_coeff_b, fock_hf_ao_b)]
        cput1 = log.timer_debug1('HF part', *cput0)

        # Set up DF integrals for alpha and beta
        if self.with_df is None:
            self.with_df = kintegrals.as_gdf(self._scf)
        if self._ints_a is None:
            self._ints_a = kintegrals.KDFInts(self.with_df, self.kpts,
                                              self.max_memory // 2, self.verbose, self.stdout)
            self._ints_b = kintegrals.KDFInts(self.with_df, self.kpts,
                                              self.max_memory // 2, self.verbose, self.stdout)
        ints_a = self._ints_a
        ints_b = self._ints_b
        ints_a.single_precision = self.single_precision
        ints_b.single_precision = self.single_precision
        ints_a.update(mo_coeff_a, occ_a, vir_a, nk, nocc_a)
        ints_b.update(mo_coeff_b, occ_b, vir_b, nk, nocc_b)
        ints_a.build_rows()
        ints_b.build_rows()
        log.timer_debug1('(ov) integrals', *cput1)

        # Trivial symmetry (all k-points are IBZ)
        sym = KSymmetry(self.cell, self.kpts, space_group=False, time_reversal=False)

        # Correlation potential
        v_a, v_b, c0, rdm = kubch.correlation_potential(
            ints_a, ints_b, sym, self._kconserv(),
            mo_energy_a, mo_energy_b, mo_coeff_a, mo_coeff_b,
            s1e, fock_hf_a, fock_hf_b, occ_a, vir_a, occ_b, vir_b,
            self.c_os, self.c_ss, self.level_shift, self.bch_order, log)
        log.timer_debug1('correlation potential', *cput1)

        # Correlated Fock matrix and energy
        e_c = c0
        fock_ao_a, fock_ao_b = [], []
        fock_mo_a, fock_mo_b = [], []
        dm_chan_a, dm_chan_b = [], []
        ibz = sym.ibz2bz

        for i, k in enumerate(ibz):
            na = nocc_a[k]
            nb = nocc_b[k]
            wt = float(sym.star[i]) / nk

            e_c += wt * numpy.trace(v_a[i][:na, :na]).real
            e_c += wt * numpy.trace(v_b[i][:nb, :nb]).real

            sc = s1e[k].dot(mo_coeff_a[k])
            fa = fock_hf_ao_a[k] + sc.dot(v_a[i]).dot(sc.conj().T)
            fock_ao_a.append(fa)
            fock_mo_a.append(mo_coeff_a[k].conj().T.dot(fa).dot(mo_coeff_a[k]))

            sc = s1e[k].dot(mo_coeff_b[k])
            fb = fock_hf_ao_b[k] + sc.dot(v_b[i]).dot(sc.conj().T)
            fock_ao_b.append(fb)
            fock_mo_b.append(mo_coeff_b[k].conj().T.dot(fb).dot(mo_coeff_b[k]))

            dm_chan_a.append(mo_coeff_a[k][:, :na].dot(mo_coeff_a[k][:, :na].conj().T))
            dm_chan_b.append(mo_coeff_b[k][:, :nb].dot(mo_coeff_b[k][:, :nb].conj().T))

        im = Intermediates()
        im.e_ref = im.e_hf = e_hf
        im.e_corr = e_c
        im.e_tot = e_hf + e_c
        # scf_loop expects: fock_ao[channel], fock_mo[channel], dm_chan[channel]
        # channels ordered: [alpha_k0, ..., alpha_kn-1, beta_k0, ..., beta_kn-1]
        im.fock_ao = fock_ao_a + fock_ao_b
        im.fock_mo = fock_mo_a + fock_mo_b
        im.dm_chan = dm_chan_a + dm_chan_b
        im.v_a = v_a
        im.v_b = v_b
        im.c0 = c0
        im.nocc_a = list(nocc_a)
        im.nocc_b = list(nocc_b)
        im.fock_hf_a = fock_hf_a
        im.fock_hf_b = fock_hf_b
        return im

    def get_ovlp(self):
        '''Overlap matrices for the channels of the SCF loop.'''
        s1e = self._overlap()
        nk = len(self.kpts)
        # alpha channels then beta channels
        return [s1e[k] for k in range(nk)] + [s1e[k] for k in range(nk)]

    # ---- driver ----
    def kernel(self):
        '''Run the self-consistent calculation and return the total energy.'''
        log = logger.new_logger(self)
        if self.verbose >= logger.WARN:
            self.check_sanity()
        self.dump_flags()

        (mo_energy_a, mo_coeff_a, nocc_a,
         mo_energy_b, mo_coeff_b, nocc_b) = self._init_orbitals()
        nk = len(self.kpts)

        # Pack channels: alpha k-points then beta k-points
        mo_energy_chan = mo_energy_a + mo_energy_b
        mo_coeff_chan = mo_coeff_a + mo_coeff_b
        nocc_chan = nocc_a + nocc_b

        self._ints_a = None
        self._ints_b = None
        self.converged, self.e_tot, mo_energy_chan, mo_coeff_chan, im = \
            scf_loop.kernel(self, mo_energy_chan, mo_coeff_chan, nocc_chan)

        # Unpack final orbitals
        self.mo_energy = [mo_energy_chan[:nk], mo_energy_chan[nk:]]
        self.mo_coeff = [mo_coeff_chan[:nk], mo_coeff_chan[nk:]]
        self.mo_occ = [[], []]
        for s in range(2):
            nocc_s = nocc_chan[s * nk:(s + 1) * nk]
            for e, n in zip(self.mo_energy[s], nocc_s):
                o = numpy.zeros(len(e))
                o[:n] = 1.
                self.mo_occ[s].append(o)

        self.e_hf = im.e_hf
        self.e_corr = self.e_tot - self.e_hf
        self.fock_hf = [im.fock_hf_a, im.fock_hf_b]
        self._last = im
        self._ints_a = None
        self._ints_b = None
        self._finalize()
        return self.e_tot

    def _finalize(self):
        log = logger.new_logger(self)
        if self.converged:
            log.note('%s converged', self.__class__.__name__)
        else:
            log.warn('%s not converged in %d cycles',
                     self.__class__.__name__, self.max_cycle)
        log.note('E(%s) = %.15g  E_corr = %.15g',
                 self.__class__.__name__, self.e_tot, self.e_corr)
        return self

    def band_gap(self):
        '''Gap between the correlated Fock eigenvalues on the k-mesh.'''
        vbm_a = max(e[:n].max() if n > 0 else -numpy.inf
                    for e, n, o in zip(self.mo_energy[0],
                                       [int(oo.sum()) for oo in self.mo_occ[0]],
                                       self.mo_occ[0]))
        vbm_b = max(e[:n].max() if n > 0 else -numpy.inf
                    for e, n, o in zip(self.mo_energy[1],
                                       [int(oo.sum()) for oo in self.mo_occ[1]],
                                       self.mo_occ[1]))
        cbm_a = min(e[n:].min() if n < len(e) else numpy.inf
                    for e, n, o in zip(self.mo_energy[0],
                                       [int(oo.sum()) for oo in self.mo_occ[0]],
                                       self.mo_occ[0]))
        cbm_b = min(e[n:].min() if n < len(e) else numpy.inf
                    for e, n, o in zip(self.mo_energy[1],
                                       [int(oo.sum()) for oo in self.mo_occ[1]],
                                       self.mo_occ[1]))
        vbm = max(vbm_a, vbm_b)
        cbm = min(cbm_a, cbm_b)
        return -vbm - (-cbm)
