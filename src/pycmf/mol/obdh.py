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
One-body double-hybrid methods (OBDH and O2BDH) for molecules.

A double-hybrid functional mixes Hartree-Fock exchange and a second-order
correlation energy into a semilocal functional,

    E = E_KS[a_x HF + (1 - a_x) X, (1 - a_c) C] + a_c E_c^(2).

In OBDH the second-order part is the OBMP2 one and it acts on the orbitals:
the Kohn-Sham Fock matrix is augmented by the scaled OBMP2 correlation
potential,

    fbar = f_KS + a_c v_OBMP2,       E = E_KS + a_c E_c^OBMP2,

and fbar is diagonalised self-consistently.  The amplitudes use the
eigenvalues of fbar; the correlation potential is built with the HF Fock
matrix of the current orbitals.  O2BDH keeps only the opposite-spin
amplitudes, scaled by c_os.

Functional.  The Kohn-Sham part is evaluated by PySCF (libxc) and is defined
in one of three ways:

    OBDH(mf, xc='B2GP-PLYP')                   a double hybrid of FUNCTIONALS
    OBDH(mf, ax=0.6, ac=0.3, xc_x='PBE', xc_c='PBE')     the four parameters
    OBDH(mf, xc='0.5*HF + 0.5*B88, 0.75*LYP', ac=0.25)   any PySCF functional
                                                         string and a_c

The default is (a_x, a_c) = (0.5, 0.4) with B88 exchange and LYP
correlation, the OBDH parameters of pyCMF.  The parameters of the published
double hybrids (``xc='B2PLYP'`` and the others of FUNCTIONALS) were fitted
with a perturbative second-order energy on Kohn-Sham orbitals; they have not
been re-optimised for the self-consistent scheme.
'''

import numpy
from pyscf import dft, lib, scf
from pyscf.dft import rks as _rks, uks as _uks
from pyscf.lib import logger

from pycmf.core import status
from pycmf.mol.obmp2 import ROBMP2, UOBMP2
from pycmf.mol.roobmp2 import ROOBMP2

#: Global double hybrids: name -> (a_x, a_c, semilocal exchange, semilocal correlation).
#: The semilocal correlation enters with the weight 1 - a_c in all of them.
FUNCTIONALS = {
    'B2PLYP': (0.53, 0.27, 'B88', 'LYP'),        # Grimme, J. Chem. Phys. 124, 034108 (2006)
    'MPW2PLYP': (0.55, 0.25, 'mPW91', 'LYP'),    # Schwabe, Grimme, PCCP 8, 4398 (2006)
    'B2TPLYP': (0.60, 0.31, 'B88', 'LYP'),       # Tarnopolsky et al., JPCA 112, 3 (2008)
    'B2GPPLYP': (0.65, 0.36, 'B88', 'LYP'),      # Karton et al., JPCA 112, 12868 (2008)
    'B2KPLYP': (0.72, 0.42, 'B88', 'LYP'),       # Tarnopolsky et al., JPCA 112, 3 (2008)
    'PBE0DH': (0.5, 0.125, 'PBE', 'PBE'),        # Bremond, Adamo, JCP 135, 024106 (2011)
    'PBEQIDH': (3**(-1. / 3), 1. / 3, 'PBE', 'PBE'),   # Bremond et al., JCP 141, 031101 (2014)
    'PBE02': (2**(-1. / 3), 0.5, 'PBE', 'PBE'),  # Chai, Mao, CPL 538, 121 (2012)
}


def _unbound(f):
    return getattr(f, '__func__', f)


# the standard potentials of PySCF, for which J and K can be shared between
# the HF and the Kohn-Sham parts
_HF_VEFF = {_unbound(scf.hf.RHF.get_veff), _unbound(scf.hf.SCF.get_veff),
            _unbound(scf.uhf.UHF.get_veff)}
_KS_VEFF = {_rks.get_veff, _uks.get_veff, _unbound(dft.rks.RKS.get_veff),
            _unbound(dft.uks.UKS.get_veff)}


def _key(name):
    return ''.join(ch for ch in str(name).upper() if ch.isalnum())


def double_hybrid(name):
    '''(a_x, a_c, xc_x, xc_c) of a named double hybrid, or None if ``name``
    is not one of :data:`FUNCTIONALS` (hyphens, underscores and case are
    ignored: 'B2GP-PLYP', 'b2gpplyp', 'PBE0-2', 'PBE-QIDH').'''
    return FUNCTIONALS.get(_key(name))


class _OBDHMixin:
    '''Attributes:
        ax : fraction of HF exchange
        ac : weight of the OBMP2 correlation
        xc_x, xc_c : semilocal exchange and correlation functionals
        xc : name of a double hybrid of :data:`FUNCTIONALS` (it then defines
            ax, ac, xc_x and xc_c), or a functional string of PySCF for the
            Kohn-Sham part (the semilocal correlation must already be scaled
            by 1 - ac; ``ac`` is taken from the attribute)
        grids_level : DFT integration grid level (default: that of PySCF)
    '''
    ax = 0.5
    ac = 0.4
    xc_x = 'B88'
    xc_c = 'LYP'
    xc = None
    grids_level = None

    _obdh_keys = {'ax', 'ac', 'xc_x', 'xc_c', 'xc', 'grids_level'}

    def set_functional(self, name):
        '''Take the four parameters from a named double hybrid.'''
        par = double_hybrid(name)
        if par is None:
            raise KeyError('Unknown double hybrid %r.  Available: %s'
                           % (name, ', '.join(sorted(FUNCTIONALS))))
        self.ax, self.ac, self.xc_x, self.xc_c = par
        self.xc = None
        return self

    def _functional(self):
        '''(functional string of the Kohn-Sham part, a_c)'''
        if self.xc is not None:
            par = double_hybrid(self.xc)
            if par is None:
                return self.xc, self.ac
            ax, ac, xc_x, xc_c = par
        else:
            ax, ac, xc_x, xc_c = self.ax, self.ac, self.xc_x, self.xc_c
        if not (0 <= ax <= 1 and 0 <= ac <= 1):
            raise ValueError('ax and ac must lie in [0, 1]; got %s, %s' % (ax, ac))
        return '%.10g*HF + %.10g*%s, %.10g*%s' % (ax, 1 - ax, xc_x, 1 - ac, xc_c), ac

    def get_xc(self):
        '''Functional string of the Kohn-Sham part.'''
        return self._functional()[0]

    def get_ks(self):
        '''Kohn-Sham object that evaluates the hybrid part.'''
        xc = self.get_xc()
        ks = getattr(self, '_ks', None)
        if ks is None or ks.xc != xc:
            hf = self.get_hf()
            ks = dft.UKS(self.mol) if isinstance(hf, scf.uhf.UHF) else dft.RKS(self.mol)
            ks.xc = xc
            ks.verbose = self.verbose
            ks.stdout = self.stdout
            ks.max_memory = self.max_memory
            if self.grids_level is not None:
                ks.grids.level = self.grids_level
            with_df = getattr(hf, 'with_df', None)
            if with_df:
                ks = ks.density_fit()
                ks.with_df = with_df
            self._ks = ks
        return ks

    def _get_hf_veff(self, hf, dm):
        '''J - K, keeping J and K so that the hybrid part does not compute
        them a second time (only for the standard HF potential of PySCF).'''
        self._jk = None
        if (_unbound(type(hf).get_veff) in _HF_VEFF and 'get_veff' not in vars(hf)
                and 'get_jk' not in vars(hf)):
            vj, vk = hf.get_jk(self.mol, dm)
            self._jk = (dm, vj, vk)
            if isinstance(hf, scf.uhf.UHF):
                return vj[0] + vj[1] - vk
            return vj - vk * .5
        return hf.get_veff(self.mol, dm)

    def _get_ks_veff(self, ks, dm):
        '''Kohn-Sham potential of the hybrid part, tagged like the one of
        PySCF (ecoul, exc, vj, vk).  J and K of the HF part are reused for a
        global hybrid without non-local correlation; otherwise PySCF's
        get_veff is called.'''
        jk = getattr(self, '_jk', None)
        mol = self.mol
        if (jk is None or jk[0] is not dm or 'get_veff' not in dir(ks)
                or _unbound(type(ks).get_veff) not in _KS_VEFF
                or 'get_veff' in vars(ks) or ks.do_nlc()):
            return ks.get_veff(mol, dm)
        ni = ks._numint
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(ks.xc, spin=mol.spin)
        if omega != 0:
            return ks.get_veff(mol, dm)
        if ks.grids.coords is None:
            ks.initialize_grids(mol, dm)
        _, vj, vk = jk
        max_memory = ks.max_memory - lib.current_memory()[0]
        if isinstance(ks, dft.uks.UKS):
            n, exc, vxc = ni.nr_uks(mol, ks.grids, ks.xc, dm, max_memory=max_memory)
            vj = vj[0] + vj[1]
            vk = vk * hyb
            vxc += vj - vk
            exc -= (numpy.einsum('ij,ji', dm[0], vk[0]).real +
                    numpy.einsum('ij,ji', dm[1], vk[1]).real) * .5
            ecoul = numpy.einsum('ij,ji', dm[0] + dm[1], vj).real * .5
        else:
            n, exc, vxc = ni.nr_rks(mol, ks.grids, ks.xc, dm, max_memory=max_memory)
            vk = vk * hyb
            vxc += vj - vk * .5
            exc -= numpy.einsum('ij,ji', dm, vk).real * .25
            ecoul = numpy.einsum('ij,ji', dm, vj).real * .5
        logger.debug(self, 'nelec by numeric integration = %s', n)
        return lib.tag_array(vxc, ecoul=ecoul, exc=exc, vj=vj, vk=vk)

    def get_reference(self, dm, h1e, vhf, fock_hf, e_hf):
        ks = self.get_ks()
        vxc = self._get_ks_veff(ks, dm)
        self._jk = None
        e_ks = ks.energy_elec(dm, h1e, vxc)[0] + ks.energy_nuc()
        return self._unpack(h1e + vxc), e_ks, self._functional()[1]

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        xc, ac = self._functional()
        logger.info(self, 'XC functional = %s', xc)
        logger.info(self, 'weight of the OBMP2 correlation a_c = %g', ac)
        return self


class ROBDH(_OBDHMixin, ROBMP2):
    '''OBDH with a closed-shell restricted reference.'''
    _keys = ROBMP2._keys | _OBDHMixin._obdh_keys


class UOBDH(_OBDHMixin, UOBMP2):
    '''OBDH with an unrestricted reference.'''
    _keys = UOBMP2._keys | _OBDHMixin._obdh_keys


class ROOBDH(_OBDHMixin, ROOBMP2):
    '''OBDH with a high-spin restricted open-shell reference (experimental).

    The alpha and beta Kohn-Sham Fock matrices of the hybrid part (evaluated
    with the alpha and beta densities of the common orbitals) take the place
    of the HF ones in RO-OBMP2: each is augmented by a_c times the spin
    correlation potential and the two are combined into Roothaan's effective
    Fock matrix.  The determinant is a spin eigenfunction.
    '''
    _keys = ROOBMP2._keys | _OBDHMixin._obdh_keys

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None, xc=None, ax=None,
                 ac=None):
        ROOBMP2.__init__(self, mf, frozen, mo_coeff, mo_occ)
        status.experimental('ROOBDH')
        _configure(self, ax, ac, xc, {})


def _configure(mp, ax, ac, xc, kwargs):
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


def OBDH(mf, ax=None, ac=None, frozen=None, mo_coeff=None, mo_occ=None, xc=None, **kwargs):
    '''One-body double hybrid.  ``mf`` is a converged HF or KS object that
    provides the starting orbitals.

    ``xc`` names a double hybrid or is a PySCF functional string of the
    Kohn-Sham part (default: none, i.e. ``ax = 0.5``, ``ac = 0.4``, B88, LYP);
    ``ax`` and ``ac`` given explicitly override the parameters of the named
    functional.  Further keyword arguments are
    set as attributes.

    A ROHF ``mf`` gives the unrestricted method started from the ROHF
    orbitals; the restricted open-shell method is :class:`ROOBDH`.
    '''
    if isinstance(mf, scf.uhf.UHF) or isinstance(mf, scf.rohf.ROHF):
        mp = UOBDH(mf, frozen, mo_coeff, mo_occ)
    else:
        mp = ROBDH(mf, frozen, mo_coeff, mo_occ)
    return _configure(mp, ax, ac, xc, kwargs)


def O2BDH(mf, c_os=None, ax=None, ac=None, frozen=None, mo_coeff=None, mo_occ=None,
          xc=None, **kwargs):
    '''Spin-opposite-scaled one-body double hybrid.  ``c_os`` must be given.'''
    if c_os is None:
        raise ValueError('O2BDH needs an explicit c_os (e.g. c_os=1.2).')
    return OBDH(mf, ax, ac, frozen, mo_coeff, mo_occ, xc, c_os=c_os, c_ss=0., **kwargs)


def ROO2BDH(mf, c_os=None, ax=None, ac=None, frozen=None, mo_coeff=None, mo_occ=None,
            xc=None, **kwargs):
    '''Spin-opposite-scaled restricted open-shell one-body double hybrid
    (experimental).  ``mf`` must be a ROHF object and ``c_os`` must be given.'''
    if c_os is None:
        raise ValueError('ROO2BDH needs an explicit c_os (e.g. c_os=1.2).')
    return ROOBDH(mf, frozen, mo_coeff, mo_occ, xc, ax, ac).set(c_os=c_os, c_ss=0., **kwargs)
