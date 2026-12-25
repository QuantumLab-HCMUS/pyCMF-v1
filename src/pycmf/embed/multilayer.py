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
Multilayer embedding DFT > OBMP2 > OBDF/FCI.  EXPERIMENTAL.

Layer 1 is a Kohn-Sham calculation of the full system with the functional
``xc_env``; SPADE splits its density into gamma_A + gamma_B and gives the
embedding potential

    v_emb = G_lo[gamma_A + gamma_B] - G_lo[gamma_A] + mu S gamma_B S.

Layer 2 is OBMP2 for the electrons of the subsystem A in v_emb
(:class:`pycmf.embed.EmbeddedOBMP2`), optionally in a virtual space truncated
by concentric localization.  Layer 3 downfolds the OBMP2 correlation outside
an active space of A into its one-body part (OBDF) and solves the active
space with FCI (or any solver with the interface of :mod:`pyscf.fci`).

The energy is the projection-embedding expression with a frozen embedding
potential (Manby et al. 2012),

    E = E_OBDF[A in B] + E_lo[gamma_A + gamma_B] - E_lo[gamma_A] - tr(gamma_A v_emb),

where E_OBDF[A in B] is the lowest eigenvalue of the active-space
Hamiltonian of A, whose one-body part is h + v_emb + v_core^HF + v_ext.  With
an empty active space the same expression gives OBMP2-in-DFT, and

    E = E_OBMP2-in-DFT + (E_FCI - E_Phi) - E_c[T_act],

so each layer replaces the correlation of the layer around it.  Limits that
hold exactly and are tested: all atoms in A gives OBDF of the full system;
an active space spanning the orbitals of A gives FCI-in-DFT in that space.

The derivation is in the note multilayer_derivation.pdf of the QuantumLab
(December 2026).

References:
    F. R. Manby et al., J. Chem. Theory Comput. 8, 2564 (2012)
    D. Claudino and N. J. Mayhall, J. Chem. Theory Comput. 15, 1053 (2019)
    D. Claudino and N. J. Mayhall, J. Chem. Theory Comput. 15, 6085 (2019)
    N. T. Le and L. N. Tran, J. Phys. Chem. A 127, 5222 (2023)
'''

import numpy
import scipy.linalg
from pyscf import gto, lib
from pyscf.lib import logger

from pycmf.core import status
from pycmf.downfold.obdf import OBDF
from pycmf.embed.projection import EmbeddedOBMP2

__all__ = ['EmbeddedOBDF', 'Multilayer', 'select_active']

# embedded mean-field orbitals above this energy are environment orbitals
# shifted by the projector, not virtual orbitals of the subsystem
_SHIFTED = 1e3


def _trace(a, b):
    return sum(float(numpy.einsum('ij,ji->', x, y).real) for x, y in zip(a, b))


class EmbeddedOBDF(OBDF):
    '''OBDF on a converged :class:`pycmf.embed.EmbeddedOBMP2`.

    The active-space Hamiltonian is that of the subsystem in the embedding
    potential: hbar = h + v_emb + v_core^HF + v_ext, and the core energy
    contains tr(v_emb gamma_core).  E_core + E_cas is E_OBDF[A in B]; the
    total energy of the multilayer scheme is assembled by :class:`Multilayer`.
    '''

    def __init__(self, mp, ncas, nelecas, cas_list=None):
        if not isinstance(mp, EmbeddedOBMP2):
            raise TypeError('EmbeddedOBDF needs an EmbeddedOBMP2 object.')
        if getattr(mp, '_v_emb', None) is None:
            raise RuntimeError('Run the embedded OBMP2 calculation first.')
        OBDF.__init__(self, mp, ncas, nelecas, cas_list)

    def build(self):
        OBDF.build(self)
        # OBDF evaluates the core energy with the embedded mean field, whose
        # two-electron potential carries v_emb: tr(h D) + 1/2 tr((G + v_emb) D).
        # v_emb is a one-body operator and enters with weight 1; the active
        # one-body integrals (Fock matrix of the core) are already complete.
        _, mo_coeff, nocc = self.mp._channels()
        core, _ = self._active_indices(nocc)
        dm_core = [c[:, idx].dot(c[:, idx].conj().T) for c, idx in zip(mo_coeff, core)]
        self.e_core += .5 * _trace(self.mp._v_emb, dm_core)
        logger.info(self, 'E_core with the embedding potential = %.15g', self.e_core)
        return self


def _target_projector(mol, pmol, target):
    if all(isinstance(t, (int, numpy.integer)) for t in target):
        aoslice = pmol.aoslice_by_atom()
        idx = numpy.hstack([numpy.arange(*aoslice[i][2:4]) for i in target])
    else:
        idx = pmol.search_ao_label(list(target))
    if len(idx) == 0:
        raise ValueError('No minimal-basis AO matches %s.' % (target,))
    s22 = pmol.intor_symmetric('int1e_ovlp')[numpy.ix_(idx, idx)]
    s21 = gto.intor_cross('int1e_ovlp', pmol, mol)[idx]
    return s21.T.dot(scipy.linalg.solve(s22, s21, assume_a='pos'))


def select_active(mp, target, nocc_act, nvir_act, vir_target=None, minao='minao'):
    '''Active orbitals with the largest weight on target minimal-basis AOs
    (as in AVAS), chosen among the canonical orbitals of a converged OBMP2.

    Args:
        mp : converged OBMP2, UOBMP2 or EmbeddedOBMP2 object
        target : AO labels of the minimal basis ('3 H 1s', 'O 2p', ...) or
            atom indices (all minimal AOs of these atoms)
        nocc_act, nvir_act : number of occupied and virtual active orbitals
            per spin channel (an int, or one per channel for an open shell)
        vir_target : target of the virtual orbitals if it differs from that
            of the occupied ones.  For a bond A-H, '<H> H 1s' separates the
            bonding orbital from the lone pairs of A, and the valence AOs of
            both atoms separate the antibonding orbital from diffuse virtual
            orbitals and from virtual orbitals of other bonds.

    Returns:
        cas_list for :class:`pycmf.OBDF` (one list per channel for an
        unrestricted reference) and the weights of the chosen orbitals
    '''
    mol = mp.mol
    pmol = mol.copy()
    pmol.atom, pmol.unit, pmol.basis, pmol.symmetry = mol._atom, 'B', minao, False
    pmol.build(False, False)
    proj = _target_projector(mol, pmol, target)
    proj_v = proj if vir_target is None else _target_projector(mol, pmol, vir_target)

    mo_energy, mo_coeff, nocc = mp._channels()
    cas, weights = [], []
    nch = len(nocc)
    no = list(nocc_act) if numpy.ndim(nocc_act) else [nocc_act] * nch
    nv = list(nvir_act) if numpy.ndim(nvir_act) else [nvir_act] * nch
    for e, c, n, n_o, n_v in zip(mo_energy, mo_coeff, nocc, no, nv):
        nocc_act, nvir_act = n_o, n_v
        w = numpy.einsum('pi,pi->i', c, proj.dot(c))
        w[n:] = numpy.einsum('pi,pi->i', c[:, n:], proj_v.dot(c[:, n:]))
        occ = numpy.argsort(-w[:n])[:nocc_act]
        vir_ok = numpy.where(e[n:] < _SHIFTED)[0]
        vir = n + vir_ok[numpy.argsort(-w[n:][vir_ok])[:nvir_act]]
        sel = numpy.sort(numpy.hstack((occ, vir))).astype(int)
        cas.append(sel.tolist())
        weights.append(w[sel])
    if mp._occ == 2:
        return cas[0], weights[0]
    return cas, weights


class Multilayer(lib.StreamObject):
    '''DFT > OBMP2 > OBDF/FCI multilayer embedding (experimental).

    Args:
        mf : mean-field object of the full system.  A converged Kohn-Sham
            object with the functional ``xc_env`` is used as layer 1;
            otherwise it gives the molecule and the density-fitting settings.
            A converged :class:`EmbeddedOBMP2` is reused as layers 1 and 2.
        active_atoms : atoms of the subsystem A
        ncas, nelecas : active space of layer 3
        cas_list : active orbitals (0-based, in the orbital order of the
            embedded OBMP2); a pair of lists for different alpha and beta
            choices.  Default: the ncas orbitals around the Fermi level of A.
        cas_target : alternative to cas_list: minimal-basis AO labels or atom
            indices for :func:`select_active`; the numbers of occupied and
            virtual active orbitals follow from ncas and nelecas.
        cas_target_vir : target of the virtual active orbitals, if different

    Further keyword arguments (xc_env, mu, use_cl, n_shells, conv_tol, ...)
    are set on the embedded OBMP2.

    Attributes:
        fcisolver : solver of the active space (default: FCI of PySCF)
        nroots : number of states requested from the solver

    Saved results:
        e_tot : multilayer energy
        e_dft : Kohn-Sham energy of the full system
        e_nad : E_lo[gamma_A + gamma_B] - E_lo[gamma_A]
        e_emb_a : tr(gamma_A v_emb)
        e_obmp2_sub, e_obdf_sub : OBMP2 and OBDF energies of A in B
        e_obmp2_in_dft : OBMP2-in-DFT with the same (linearised) expression
        e_obmp2_in_dft_subtractive : that of EmbeddedOBMP2 (subtractive form)
        e_fci_corr : e_tot - e_obmp2_in_dft
        emb, obdf : the embedded OBMP2 and OBDF objects
    '''

    _keys = {'mf', 'mol', 'active_atoms', 'ncas', 'nelecas', 'cas_list', 'cas_target',
             'cas_target_vir', 'fcisolver',
             'nroots', 'emb', 'obdf', 'e_tot', 'e_dft', 'e_nad', 'e_emb_a', 'e_obmp2_sub',
             'e_obdf_sub', 'e_obmp2_in_dft', 'e_obmp2_in_dft_subtractive', 'e_fci_corr',
             'emb_kwargs', 'verbose', 'stdout'}

    def __init__(self, mf, active_atoms=None, ncas=None, nelecas=None, cas_list=None,
                 cas_target=None, cas_target_vir=None, **kwargs):
        status.experimental(self.__class__.__name__)
        self.mf = mf
        self.mol = mf.mol
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.active_atoms = active_atoms
        self.ncas = ncas
        self.nelecas = nelecas
        self.cas_list = cas_list
        self.cas_target = cas_target
        self.cas_target_vir = cas_target_vir
        self.emb_kwargs = kwargs
        self.fcisolver = None
        self.nroots = 1
        self.emb = mf if isinstance(mf, EmbeddedOBMP2) else None
        self.obdf = None
        for k in ('e_tot', 'e_dft', 'e_nad', 'e_emb_a', 'e_obmp2_sub', 'e_obdf_sub',
                  'e_obmp2_in_dft', 'e_obmp2_in_dft_subtractive', 'e_fci_corr'):
            setattr(self, k, None)

    # ---- layers 1 and 2
    def run_embedded_obmp2(self):
        '''Kohn-Sham calculation, partition, embedding potential and OBMP2 of A.'''
        if self.emb is not None and self.emb.e_tot is not None:
            return self.emb
        emb = EmbeddedOBMP2(self.mf, active_atoms=self.active_atoms)
        emb.verbose = self.verbose
        emb.stdout = self.stdout
        emb.set(**self.emb_kwargs)
        emb.kernel()
        if not emb.converged:
            logger.warn(self, 'Embedded OBMP2 not converged.')
        self.emb = emb
        return emb

    def embedding_terms(self):
        '''E_lo[gamma] - E_lo[gamma_A] and tr(gamma_A v_emb).'''
        emb = self.emb
        ks = emb._ks_full
        dm_full = numpy.asarray(ks.make_rdm1())
        dm_a = dm_full - emb._dm_env
        self.e_dft = ks.e_tot
        self.e_nad = ks.energy_tot(dm=dm_full) - ks.energy_tot(dm=dm_a)
        self.e_emb_a = _trace(emb._v_emb, dm_a)
        return self.e_nad, self.e_emb_a

    # ---- layer 3
    def _active_space(self):
        emb = self.emb
        nelec_sub = emb.nelec_sub
        if self.ncas is None:
            raise ValueError('ncas is not set.')
        nelecas = self.nelecas
        if nelecas is None:
            raise ValueError('nelecas is not set.')
        if isinstance(nelecas, (int, numpy.integer)):
            spin = nelec_sub[0] - nelec_sub[1]
            nelecas = ((nelecas + spin) // 2, (nelecas - spin) // 2)
        cas_list = self.cas_list
        if cas_list is None and self.cas_target is not None:
            nocc_act = list(nelecas)
            cas_list, w = select_active(emb, self.cas_target, nocc_act,
                                        [self.ncas - n for n in nocc_act], self.cas_target_vir)
            logger.info(self, 'Active orbitals from %s: %s, weights %s', self.cas_target,
                        cas_list, [numpy.round(x, 3).tolist() for x in w])
        return nelecas, cas_list

    def kernel(self):
        log = logger.new_logger(self)
        emb = self.run_embedded_obmp2()
        e_nad, e_emb_a = self.embedding_terms()

        # layer 2 in the linearised expression
        dm_sub = numpy.asarray(emb._last.dm_chan)   # the density of emb.e_sub
        self.e_obmp2_sub = emb.e_sub + _trace(emb._v_emb, dm_sub)
        self.e_obmp2_in_dft = self.e_obmp2_sub + e_nad - e_emb_a
        self.e_obmp2_in_dft_subtractive = emb.e_tot

        # layer 3
        nelecas, cas_list = self._active_space()
        obdf = self.obdf = EmbeddedOBDF(emb, self.ncas, nelecas, cas_list)
        if self.fcisolver is not None:
            obdf.fcisolver = self.fcisolver
        obdf.nroots = self.nroots
        e_obdf = self.e_obdf_sub = obdf.kernel()
        self.e_tot = numpy.asarray(e_obdf) + e_nad - e_emb_a
        if self.nroots == 1:
            self.e_tot = float(self.e_tot)
        self.e_fci_corr = self.e_tot - self.e_obmp2_in_dft
        log.note('E(DFT) = %.12g  E(OBMP2-in-DFT) = %.12g  E(multilayer) = %s',
                 self.e_dft, self.e_obmp2_in_dft, self.e_tot)
        log.info('E_nad = %.12g  tr(gamma_A v_emb) = %.12g  E(OBMP2-in-DFT, subtractive) = '
                 '%.12g', e_nad, e_emb_a, self.e_obmp2_in_dft_subtractive)
        return self.e_tot
