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
State-specific polarizable continuum solvation for the one-body correlated
methods.  EXPERIMENTAL.

The apparent surface charges of PySCF's PCM (C-PCM, IEF-PCM, COSMO,
SS(V)PE; :mod:`pyscf.solvent.pcm`) are linear in the electrostatic potential
V of the solute on the cavity surface, q = M_eps V, with M_eps symmetric (the
symmetrised response of PySCF).  The reaction field is that of the density of
the determinant, gamma (the OBMP2/OBDH orbitals are relaxed with the
correlation, so gamma already contains the orbital relaxation; the amplitude
part of the density is not used).  It enters the correlated Fock matrix as
a one-body operator, like an external field, so it also enters the Fock
matrix of the amplitude equations.

Three energy expressions, with V = V[gamma] and the potential operator
v[q]_{mu nu} = -sum_k q_k (mu nu|k):

``mode='equilibrium'``: solvent in equilibrium with the state (ground
states, relaxed excited states, adiabatic energies),

    G = E[gamma] + 1/2 V.M_eps V,          Fock += v[M_eps V].

``mode='nonequilibrium'``: vertical transition from a reference state 0
(potential V0) whose solvent is equilibrated.  The orientational (slow) part
of the reaction field is frozen at its value for state 0 and the electronic
(fast) part, with the optical dielectric constant, follows the state
(Marcus/Pekar partition, q_slow = (M_eps - M_inf) V0, q_fast = M_inf V):

    G = E[gamma] + V.q0 - 1/2 V0.q0 + 1/2 dV.M_inf dV,
    q0 = M_eps V0,  dV = V - V0,           Fock += v[q0 + M_inf dV].

At gamma = gamma_0 this is the equilibrium energy of state 0, and with
eps_inf = eps it is the equilibrium energy of any state.

``mode='frozen'``: the whole reaction field of state 0 is kept,
G = E[gamma] + V.q0 - 1/2 V0.q0, Fock += v[q0].  Adding
:meth:`SSPCM.ptss` (1/2 dV.M_inf dV for the converged density) gives the
perturbative state-specific (ptSS) non-equilibrium energy.

Absorption: ground state with ``equilibrium``, excited state with
``nonequilibrium`` referred to the ground-state density.  Emission: the
reverse, with the excited state equilibrated.

References:
    J.-M. Mewes, J. M. Herbert and A. Dreuw, Phys. Chem. Chem. Phys. 19, 1644 (2017)
    R. Cammi, S. Corni, B. Mennucci and J. Tomasi, J. Chem. Phys. 122, 104513 (2005)
    M. Cossi and V. Barone, J. Chem. Phys. 112, 2427 (2000)
'''

import copy

import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.solvent import pcm as pyscf_pcm

from pycmf.core import status

MODES = ('equilibrium', 'nonequilibrium', 'frozen')


def _charges(pcmobj, v):
    '''Symmetrised apparent surface charges q = M v of a built PCM object.'''
    kmat = pcmobj._intermediates['K']
    rmat = pcmobj._intermediates['R']
    q = numpy.linalg.solve(kmat, rmat.dot(v))
    qt = rmat.T.dot(numpy.linalg.solve(kmat.T, v))
    return .5 * (q + qt)


def _total_dm(dm):
    dm = numpy.asarray(dm)
    return dm[0] + dm[1] if dm.ndim == 3 else dm


class SSPCM(lib.StreamObject):
    '''State-specific PCM for :class:`pycmf.mol.obmp2.OBMP2Base` methods.

    Attach with ``mp.with_solvent = SSPCM(mol, ...)`` (or
    :func:`attach`).  The input mean field must be a vacuum one.

    Args:
        mol : the molecule
        eps : static dielectric constant (default: water, PySCF's value)
        eps_optical : optical dielectric constant (n^2), needed by
            ``mode='nonequilibrium'`` and :meth:`ptss`
        method : 'C-PCM', 'IEF-PCM', 'COSMO' or 'SS(V)PE'
        solvent : a solvent name of PySCF instead of eps/eps_optical
        pcmobj : a configured :class:`pyscf.solvent.pcm.PCM` to take the
            cavity and model from (its ``eps`` is used)
    '''

    def __init__(self, mol, eps=None, eps_optical=None, method='IEF-PCM', solvent=None,
                 pcmobj=None):
        status.experimental('SSPCM')
        self.mol = mol
        self.stdout = mol.stdout
        self.verbose = mol.verbose
        if pcmobj is None:
            pcmobj = pyscf_pcm.PCM(mol)
            pcmobj.method = method
            if solvent:
                pcmobj.solvent = solvent
            if eps is not None:
                pcmobj.eps = eps
            if eps_optical is not None:
                pcmobj.eps_optical = eps_optical
        self.pcm = pcmobj
        self.mode = 'equilibrium'
        self.v0 = None
        self.q0 = None
        self._fast = None
        self.e = None

    @property
    def eps(self):
        return self.pcm.eps

    @property
    def eps_optical(self):
        return self.pcm.eps_optical

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('State-specific PCM: %s, mode = %s, eps = %g, eps_optical = %s',
                 self.pcm.method, self.mode, self.pcm.eps, self.pcm.eps_optical)
        return self

    def build(self):
        if not self.pcm._intermediates:
            self.pcm.build()
        return self

    def fast(self):
        '''PCM object of the electronic response (eps = eps_optical), same cavity.'''
        if self._fast is None:
            if self.pcm.eps_optical is None:
                raise ValueError('eps_optical is needed for the non-equilibrium response.')
            self.build()
            fast = copy.copy(self.pcm)
            fast._intermediates = {}
            fast.eps = self.pcm.eps_optical
            fast.build()
            self._fast = fast
        return self._fast

    def potential(self, dm):
        '''Electrostatic potential of the nuclei and the density on the surface.'''
        self.build()
        dm = _total_dm(dm)
        return self.pcm.v_grids_n - self.pcm._get_v(dm[None])[0]

    def charges(self, v, optical=False):
        '''q = M v (eps, or eps_optical with ``optical=True``).'''
        return _charges(self.fast() if optical else self.build().pcm, v)

    def kernel(self, dm):
        '''Solvation energy and potential operator (AO) for the density dm.

        Returns:
            e_sol, v_sol  with G = E_solute + e_sol and Fock += v_sol
        '''
        if self.mode not in MODES:
            raise ValueError('mode must be one of %s' % (MODES,))
        v = self.potential(dm)
        if self.mode == 'equilibrium':
            q = self.charges(v)
            e = .5 * numpy.dot(q, v)
        else:
            if self.q0 is None:
                raise RuntimeError("mode=%r needs a reference state: use "
                                   "nonequilibrium(dm_ref) or frozen(dm_ref)." % self.mode)
            q = self.q0.copy()
            e = numpy.dot(v, self.q0) - .5 * numpy.dot(self.v0, self.q0)
            if self.mode == 'nonequilibrium':
                dv = v - self.v0
                qf = self.charges(dv, optical=True)
                e += .5 * numpy.dot(qf, dv)
                q += qf
        self.e = e
        return e, self.pcm._get_vmat(q[None])[0]

    def _referred(self, dm_ref, mode):
        new = copy.copy(self)
        new.mode = mode
        new.v0 = self.potential(dm_ref)
        new.q0 = self.charges(new.v0)
        new.e = None
        return new

    def nonequilibrium(self, dm_ref):
        '''Copy for a vertical transition from the state of density dm_ref
        (whose solvent is in equilibrium).'''
        new = self._referred(dm_ref, 'nonequilibrium')
        new.fast()
        return new

    def frozen(self, dm_ref):
        '''Copy that keeps the whole reaction field of the state dm_ref.'''
        return self._referred(dm_ref, 'frozen')

    def ptss(self, dm):
        '''Fast-polarization correction 1/2 dV.M_inf dV of a 'frozen' state
        (perturbative state-specific non-equilibrium energy).'''
        if self.v0 is None:
            raise RuntimeError('ptss needs a reference state (frozen(dm_ref)).')
        dv = self.potential(dm) - self.v0
        return .5 * numpy.dot(self.charges(dv, optical=True), dv)


def attach(mp, solvent):
    '''Attach an :class:`SSPCM` to a one-body correlated method and return it.'''
    if getattr(mp._scf, 'with_solvent', None) is not None:
        raise ValueError('Use a vacuum mean field; the solvent is added by pyCMF.')
    mp.with_solvent = solvent
    return mp
