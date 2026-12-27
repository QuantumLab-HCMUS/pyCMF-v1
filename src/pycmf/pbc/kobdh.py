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
One-body double hybrids with k-point sampling (KOBDH, KO2BDH), closed shell.
EXPERIMENTAL.

    >>> from pyscf.pbc import gto, scf
    >>> from pycmf.pbc import KOBDH
    >>> mf = scf.KRHF(cell, cell.make_kpts([3, 3, 3])).density_fit().run()
    >>> mp = KOBDH(mf, xc='PBE0-DH').run()
    >>> mp.band_gap()

The periodic counterpart of :mod:`pycmf.mol.obdh`: the Fock matrix of every
irreducible k-point is

    fbar(k) = f_KS(k) + a_c v_OBMP2(k),     E = E_KS + a_c E_c^OBMP2,

with the hybrid Kohn-Sham part

    f_KS = h + J - a_x/2 K + v_xc[(1 - a_x) X, (1 - a_c) C].

The correlation potential v_OBMP2 is that of :class:`pycmf.pbc.KOBMP2` (the
amplitudes use the eigenvalues of fbar, the potential the Hartree-Fock Fock
matrix of the current orbitals).  J and K are those of the Hartree-Fock part
(K from the pass over the three-index integrals when possible, with the
treatment of ``exxdiv`` of the mean field); the semilocal part is evaluated
by PySCF's numerical integration on the grid of a KRKS object.

Band energies.  ``band_gap()`` is the gap of the eigenvalues of fbar, which
contain a_c times the half of the second-order self-energy that is already in
the OBMP2 eigenvalues.  :meth:`self_energy` returns the second-order table
scaled by a_c, so that the schemes of :func:`pycmf.pbc.kqp.quasiparticle`
with reference='obmp2' add a_c times the other half (static: IPEA-KOBDH).
'''

import numpy
from pyscf.lib import logger
from pyscf.pbc import tools
from pyscf.pbc.dft import krks, numint

from pycmf.mol.obdh import _OBDHMixin, double_hybrid
from pycmf.pbc.kobmp2 import KOBMP2


def _as_khf(mf):
    '''KRHF object on the same cell, k-points, density fitting and exxdiv as
    ``mf`` (a KRHF or KRKS object), with the orbitals of ``mf``.'''
    from pyscf.pbc import scf
    from pyscf.pbc.lib import kpts as libkpts
    if isinstance(getattr(mf, 'kpts', None), libkpts.KPoints):
        mf = mf.to_khf()
    if not hasattr(mf, 'xc'):
        return mf
    hf = scf.KRHF(mf.cell, mf.kpts, exxdiv=mf.exxdiv)
    hf.with_df = mf.with_df
    hf.max_memory = mf.max_memory
    hf.verbose = mf.verbose
    hf.stdout = mf.stdout
    hf.mo_energy = mf.mo_energy
    hf.mo_coeff = mf.mo_coeff
    hf.mo_occ = mf.mo_occ
    hf.e_tot = None
    hf.converged = mf.converged
    return hf


class _CachedKNumInt(numint.KNumInt):
    '''KNumInt that keeps the AO values on the grid between calls.

    The semilocal part is evaluated once per cycle on the same grid and
    k-points; PySCF recomputes the AO values (most of the cost) every time.
    The blocks are kept when they fit in ``cache_mb``; otherwise this is the
    plain KNumInt.'''

    cache_mb = 0

    def block_loop(self, cell, grids, nao=None, deriv=0, kpts=None, kpts_band=None,
                   max_memory=2000, non0tab=None, blksize=None):
        plain = numint.KNumInt.block_loop
        if kpts_band is not None or self.cache_mb <= 0:
            yield from plain(self, cell, grids, nao, deriv, kpts, kpts_band, max_memory,
                             non0tab, blksize)
            return
        if grids.coords is None:
            grids.build(with_non0tab=True)
        kpts_ = numpy.zeros((1, 3)) if kpts is None else numpy.asarray(kpts).reshape(-1, 3)
        key = (id(grids), grids.coords.shape[0], deriv, kpts_.round(12).tobytes())
        cache = self.__dict__.setdefault('_ao_cache', {})
        if key in cache:
            yield from cache[key]
            return
        comp = (deriv + 1) * (deriv + 2) * (deriv + 3) // 6
        size_mb = grids.coords.shape[0] * comp * len(kpts_) * (nao or cell.nao) * 16 / 1e6
        if size_mb > self.cache_mb:
            yield from plain(self, cell, grids, nao, deriv, kpts, kpts_band, max_memory,
                             non0tab, blksize)
            return
        cache.clear()
        blocks = []
        for blk in plain(self, cell, grids, nao, deriv, kpts, kpts_band, max_memory,
                         non0tab, blksize):
            blocks.append(blk)
            yield blk
        cache[key] = blocks


class KROBDH(_OBDHMixin, KOBMP2):
    '''Self-consistent one-body double hybrid for periodic systems.

    Args:
        mf : converged KRHF or KRKS object (starting orbitals, density
            fitting, exxdiv)

    Attributes (besides those of :class:`pycmf.pbc.KOBMP2`):
        ax, ac, xc_x, xc_c, xc : the functional, as for
            :class:`pycmf.mol.obdh.ROBDH` (default B2PLYP)
        grids : grid of the semilocal part (``mp.grids.mesh`` etc.), from
            the KRKS object used to evaluate it

    Saved results: as KOBMP2; ``e_ref`` is the Kohn-Sham energy of the
    determinant and ``e_corr`` = a_c E_c^OBMP2.
    '''

    ax = 0.53   # B2PLYP (the molecular pycmf.OBDH defaults to 0.5, 0.4)
    ac = 0.27
    _keys = KOBMP2._keys | _OBDHMixin._obdh_keys | {'grids', 'cache_ao', 'cache_ao_mb', 'omega_c', 'cderi_sr',
                                                    'sr_exchange'}

    # keep the AO values on the grid between cycles (up to cache_ao_mb MB,
    # default half of max_memory)
    cache_ao = True
    cache_ao_mb = None
    # range separation of the correlation part: with omega_c > 0 the
    # amplitudes, the correlation potential and the self-energy use the
    # short-range operator erfc(omega_c r)/r (the Kohn-Sham part keeps the full
    # Coulomb operator).  cderi_sr: file for its three-index integrals.
    omega_c = None
    cderi_sr = None
    # with a range-separated Kohn-Sham part whose omega equals omega_c, take
    # the short-range exchange from the pass over the short-range integrals
    # that builds the amplitudes and the long-range one from PySCF, instead of
    # a separate full-range exchange (K = K_SR + K_LR; same matrices)
    sr_exchange = True

    def __init__(self, mf, frozen=None, kpt_symmetry=None):
        KOBMP2.__init__(self, _as_khf(mf), frozen, kpt_symmetry)
        hf = self._scf
        ks = krks.KRKS(self.cell, self.kpts, exxdiv=hf.exxdiv)
        ks.with_df = hf.with_df
        ks.verbose = self.verbose
        ks.stdout = self.stdout
        ks.max_memory = self.max_memory
        if hasattr(mf, 'grids'):
            ks.grids = mf.grids
        if hasattr(mf, '_numint'):
            # e.g. the multigrid integrator of a KRKS object
            ks._numint = mf._numint
        self._ks = ks
        self.grids = ks.grids

    def _setup_correlation_df(self):
        '''Short-range density fitting object of the correlation part (omega_c).'''
        if not self.omega_c:
            return
        if self.with_df is not None and getattr(self.with_df, '_pycmf_omega_c', None) == self.omega_c:
            return
        import os
        from pyscf.pbc import df
        # deep copy: omega lives in cell._env, shared by a shallow copy
        cell = self.cell.copy(deep=True)
        cell.omega = -abs(self.omega_c)
        mydf = df.GDF(cell, numpy.asarray(self.kpts).reshape(-1, 3))
        base = getattr(self._scf, 'with_df', None)
        if isinstance(base, df.GDF) and getattr(base, 'auxbasis', None) is not None:
            mydf.auxbasis = base.auxbasis
        mydf.max_memory = self.max_memory
        mydf.verbose = self.verbose
        mydf.stdout = self.stdout
        if self.cderi_sr is not None and os.path.exists(self.cderi_sr + '.done'):
            mydf._cderi = self.cderi_sr
        else:
            if self.cderi_sr is not None:
                if os.path.exists(self.cderi_sr):  # left unfinished by a killed run
                    os.remove(self.cderi_sr)
                mydf._cderi_to_save = self.cderi_sr
            mydf.build()
            if self.cderi_sr is not None:
                open(self.cderi_sr + '.done', 'w').close()
        mydf._pycmf_omega_c = self.omega_c
        self.with_df = mydf
        self._ints = None

    def kernel(self):
        self._setup_correlation_df()
        return KOBMP2.kernel(self)

    def get_ks(self):
        '''KRKS object that evaluates the semilocal part.'''
        ks = self._ks
        ks.xc = self.get_xc()
        ks.grids = self.grids
        return ks

    def _check_functional(self):
        '''(omega, alpha, hyb) of the Kohn-Sham part, PySCF's convention:
        E_x^HF = hyb * (full range) + (alpha - hyb) * (long range erf(omega r)/r).'''
        ks = self.get_ks()
        return ks._numint.rsh_and_hybrid_coeff(ks.xc, spin=0)

    def _exchange(self, ks, dm, vk):
        '''Exchange matrices of the hybrid part (already scaled), from the
        full-range ``vk`` and, for range-separated hybrids, PySCF's
        long-range exchange (same density fitting and exxdiv).'''
        omega, alpha, hyb = self._check_functional()
        vx = hyb * numpy.asarray(vk)
        if omega != 0 and alpha != hyb:
            if omega < 0:
                raise NotImplementedError('negative omega in the Kohn-Sham part')
            cached = self._cache.pop('k_lr', None)
            if cached is not None and cached[0] is dm:
                vlr = cached[1]
            else:
                vlr = ks.get_k(self.cell, dm, hermi=1, kpts=self.kpts, omega=omega)
            vx = vx + (alpha - hyb) * numpy.asarray(vlr)
        return vx

    def _sr_exchange_ok(self):
        '''True if the exchange is assembled as K_SR (from the short-range
        integrals of the correlation part) + K_LR (PySCF).'''
        if not (self.sr_exchange and self.omega_c and self.direct_exchange):
            return False
        from pycmf.core import mpi
        omega, alpha, hyb = self._check_functional()
        return (mpi.size == 1 and omega > 0 and abs(omega - abs(self.omega_c)) < 1e-12
                and self._scf.exxdiv in (None, 'ewald')
                and getattr(self.with_df, '_pycmf_omega_c', None) == self.omega_c)

    def _exchange_from_rows(self):
        return self._sr_exchange_ok() or KOBMP2._exchange_from_rows(self)

    def _hf_part(self, dm, h1e, vk=None):
        '''As KOBMP2._hf_part; with the short-range exchange ``vk`` from the
        rows of the short-range integrals, the full-range exchange is
        K_SR + K_LR, K_LR from PySCF with the exxdiv of the mean field (kept
        for the Kohn-Sham part of the same cycle).  With exxdiv='ewald' the
        Madelung term of the full-range operator exceeds that of the long-range
        one: (m - m_LR) S D S, m and m_LR PySCF's Madelung constants of the
        full-range and long-range kernels (m - m_LR tends to the q = 0 term of
        the short-range kernel, (pi/omega^2)/(Omega N_k); checked against
        PySCF's full-range exchange).'''
        if vk is None or not self._sr_exchange_ok():
            return KOBMP2._hf_part(self, dm, h1e, vk)
        mf = self._scf
        omega = self._check_functional()[0]
        vj = numpy.asarray(mf.get_j(self.cell, dm, hermi=1))
        vlr = numpy.asarray(self.get_ks().get_k(self.cell, dm, hermi=1, kpts=self.kpts, omega=omega))
        self._cache['k_lr'] = (dm, vlr)
        vk = numpy.asarray(vk) + vlr
        if mf.exxdiv == 'ewald':
            s1e = self._overlap()
            fac = (tools.madelung(self.cell, self.kpts, omega=0)
                   - tools.madelung(self.cell, self.kpts, omega=omega))
            vk = vk + fac * numpy.asarray([s.dot(d).dot(s) for s, d in zip(s1e, dm)])
        vhf = vj - .5 * vk
        e_hf = mf.energy_elec(dm, h1e, vhf)[0].real + mf.energy_nuc()
        return vhf, float(e_hf), vj, vk

    def get_reference(self, dm, h1e, vj, vk, fock_hf_ao, e_hf):
        ks = self.get_ks()
        if ks.grids.coords is None:
            ks.grids.build(with_non0tab=True)
        nk = self.nkpts
        ni = ks._numint
        if self.cache_ao and type(ni) is numint.KNumInt:
            # AO values on the grid are the same in every cycle: keep them
            cached = self._cache.get('numint')
            if cached is None:
                cached = self._cache['numint'] = _CachedKNumInt()
                cached.__dict__.update({k: v for k, v in ni.__dict__.items() if k != '_ao_cache'})
            cached.cache_mb = self.cache_ao_mb if self.cache_ao_mb is not None else .5 * self.max_memory
            ni = cached
        n, exc, vxc = ni.nr_rks(self.cell, ks.grids, ks.xc, dm, 0, hermi=1,
                                kpts=self.kpts, max_memory=self.max_memory)
        vx = self._exchange(ks, dm, vk)
        vks = vj - .5 * vx + numpy.asarray(vxc)
        e1 = numpy.einsum('kij,kji->', h1e, dm).real / nk
        ecoul = .5 * numpy.einsum('kij,kji->', vj, dm).real / nk
        ex = -.25 * numpy.einsum('kij,kji->', vx, dm).real / nk
        e_ks = e1 + ecoul + ex + exc + self._scf.energy_nuc()
        logger.debug(self, '  KS part: E1 = %.12g  Coulomb = %.12g  HF exchange = %.12g  '
                     'E_xc = %.12g  N = %.10g', e1, ecoul, ex, exc, n)
        return h1e + vks, float(e_ks), self._functional()[1]

    def dump_flags(self, verbose=None):
        KOBMP2.dump_flags(self, verbose)
        xc, ac = self._functional()
        logger.info(self, 'XC functional = %s', xc)
        logger.info(self, 'weight of the OBMP2 correlation a_c = %g', ac)
        if self.omega_c:
            logger.info(self, 'short-range OBMP2 correlation, omega_c = %g', self.omega_c)
        return self

    def _correlation_energy(self, im):
        '''a_c E_c^OBMP2 of the double hybrid.'''
        return im.e_corr

    def self_energy(self, nvir=2, kpts_index=None, grid=None, mo_energy=None, nocc=None,
                    scaling='linear', symmetry=True):
        '''Second-order self-energy table of :mod:`pycmf.pbc.kqp`, scaled by
        a_c (see the module docstring).'''
        self._setup_correlation_df()
        se = KOBMP2.self_energy(self, nvir, kpts_index, grid, mo_energy, nocc, scaling,
                                symmetry)
        ac = self._functional()[1]
        out = []
        for s in se:
            if s is not None:
                s = dict(s)
                for key in ('A', 'B', 'A0', 'B0', 'dA', 'dB'):
                    s[key] = ac * numpy.asarray(s[key])
            out.append(s)
        self._se = out
        return out

    def ipea(self, nvir=4, kpts_index=None):
        raise NotImplementedError('use self_energy() and kqp.quasiparticle(se, "static")')

    def peom_mp2(self, *args, **kwargs):
        raise NotImplementedError('P-EOM-MP2 has no double-hybrid counterpart here')


def KOBDH(mf, xc=None, ax=None, ac=None, frozen=None, kpt_symmetry=None, **kwargs):
    '''Periodic one-body double hybrid (closed shell).  ``mf`` is a converged
    KRHF or KRKS object.

    ``xc`` names a double hybrid of :data:`pycmf.mol.obdh.FUNCTIONALS`
    (default 'B2PLYP') or is a PySCF functional string of the Kohn-Sham part;
    ``ax`` and ``ac`` given explicitly override the parameters of the named
    functional.  Further keyword arguments are set as attributes.
    '''
    mp = KROBDH(mf, frozen, kpt_symmetry)
    if xc is not None:
        if double_hybrid(xc) is not None:
            mp.set_functional(xc)
        else:
            if ax is not None:
                raise ValueError('ax has no meaning together with a functional string; '
                                 'put the fraction of HF exchange in the string.')
            mp.xc = xc
    if ax is not None:
        mp.ax = ax
    if ac is not None:
        mp.ac = ac
    return mp.set(**kwargs)


def KO2BDH(mf, c_os=None, **kwargs):
    '''Spin-opposite-scaled KOBDH.  ``c_os`` must be given.'''
    if c_os is None:
        raise ValueError('KO2BDH needs an explicit c_os (e.g. c_os=1.2).')
    return KOBDH(mf, c_os=c_os, c_ss=0., **kwargs)
