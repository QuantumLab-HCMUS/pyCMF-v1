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
One-body second-order Møller-Plesset perturbation theory (OBMP2) and its
spin-opposite-scaled variant (O2BMP2) for molecules.

OBMP2 replaces the Hartree-Fock Fock operator by a correlated Fock operator,

    fbar_pq = f_pq + v_pq,

where v is the one-body MP2 correlation potential obtained from a canonical
transformation and a cumulant reduction.  The eigenvectors and eigenvalues of
fbar define the orbitals and the denominators of the next set of amplitudes;
the procedure is repeated until self-consistency.  The first cycle from HF
orbitals reproduces the conventional MP2 energy.

Simple usage::

    >>> from pyscf import gto, scf
    >>> import pycmf
    >>> mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='cc-pvdz', spin=1)
    >>> mf = scf.UHF(mol).run()
    >>> mp = pycmf.OBMP2(mf).run()
    >>> mp.e_tot, mp.spin_square()

References:
    T. N. Lan and T. Yanai, J. Chem. Phys. 138, 224108 (2013)
    L. N. Tran, J. Phys. Chem. A 125, 9242 (2021)
    N. T. Tran, H. T. Nguyen and L. N. Tran, J. Phys. Chem. A 128, 1543 (2024)  [O2BMP2]
    N. T. Tran and L. N. Tran, J. Chem. Phys. 162, 104109 (2025)  [state-specific]
'''

import numpy
from pyscf import lib, scf
from pyscf.data import elements
from pyscf.lib import logger

from pycmf.core import amplitudes, occupation, scf_loop
from pycmf.core.status import experimental
from pycmf.mol import active, bch, bch_w, bch_wthc, integrals, laplace, lccd, thc, thc_laplace
from pycmf import properties


class Intermediates:
    '''Quantities of one cycle (all MO matrices in the basis of that cycle).

    Attributes:
        e_tot : total energy
        e_ref : energy of the reference functional (HF expectation value)
        e_corr : correlation energy, e_tot - e_ref
        dm_chan : list of AO density matrices per spin channel
        fock_ao, fock_mo : correlated Fock matrices, AO and MO basis
        fock_hf : HF Fock matrices in the MO basis
        v : correlation potential in the MO basis
        c0 : constant of the correlation potential
        rdm : intermediates of the MP2-like density
        blocks : amplitude blocks
    '''


class OBMP2Base(lib.StreamObject):
    '''Base class of the one-body MP2 methods.

    Attributes:
        conv_tol : float
            Convergence threshold of the energy.  Default 1e-8.
        conv_tol_grad : float
            Convergence threshold of the norm of the occupied-virtual block
            of the correlated Fock matrix.  Default sqrt(conv_tol).
        max_cycle : int
            Maximum number of cycles.  Default 100.
        bch_order : int
            2 (default): H + [H,A]_1 + 1/2 [[F,A],A]_1.
            1: H + 1/2 [H,A]_1, a cheaper variant.
        c_w : float
            Weight of 1/2 [[W,A],A]_1, W the fluctuation potential, in the
            transformed Hamiltonian.  0 (default): OBMP2.  1: the complete
            second-order transformation, whose first cycle from HF orbitals
            is MP3 (see :func:`OBMP2W` and :mod:`pycmf.mol.bch_w`).
            ROBMP2 and UOBMP2 only.  Experimental.
        amplitudes : str
            'mp1' (default): first-order amplitudes with the correlated
            orbital energies.  'lccd': amplitudes that make the energy
            functional stationary (:mod:`pycmf.mol.lccd`), see :func:`OBLCCD`.
        w_alg : str
            Evaluation of W.  'thc' (default): O(N^5), density fitting and
            one-sided tensor hypercontraction (:mod:`pycmf.mol.bch_wthc`);
            needs ``density_fit()``, otherwise 'exact' is used.  'exact':
            O(N^6) time, O(N^4) memory.
        c_thc : float
            Number of THC points per basis function.
        c_os, c_ss : float
            Scaling of the opposite-spin and same-spin amplitudes.
            (1, 1) is OBMP2; (c_os, 0) is O2BMP2.
        level_shift : float
            Constant added to the energy gap in the amplitude denominators.
        occupation : str
            'aufbau' (ground state), 'mom' or 'imom' (state-specific
            calculations started from a non-Aufbau determinant).
        diis, diis_space, diis_start_cycle :
            DIIS extrapolation of the correlated Fock matrix.
        solver : str
            'diis' (default): self-consistent loop with DIIS.  'gdm':
            geometric direct minimization (:mod:`pycmf.core.gdm`), only for
            methods whose energy is variational in the orbitals (OO-DH).
            'sgm' (experimental): Newton-Krylov solution of the correlated
            Fock equations with a line search on |R|^2
            (:mod:`pycmf.core.sgm`); keeps the occupied space of the start,
            for excited determinants that DIIS with MOM/IMOM does not
            converge.  About 5-20 builds per Newton step.
        sgm_inner, sgm_trust, sgm_fd, sgm_floor :
            Krylov vectors per Newton step (30), largest rotation per step
            (0.5), finite-difference step (1e-5) and smallest gap of the
            preconditioner (0.05 Eh) of ``solver='sgm'``.
        gdm_trust, gdm_history :
            Maximum step (norm of the rotation) and L-BFGS memory of GDM.
        diis_start_grad : float or None
            DIIS starts only once |f_ov| has dropped below this value (and
            from cycle ``diis_start_cycle``); it stays on afterwards.  None
            (default): no condition on |f_ov|.
        with_solvent : :class:`pycmf.mol.solvation.SSPCM` or None
            State-specific continuum solvation (experimental): the reaction
            field of the determinant density in every Fock matrix; modes
            'equilibrium', 'nonequilibrium' (vertical transitions) and
            'frozen'.  The mean field must be a vacuum one.
        fock_shift : float
            Level shift (Hartree) of the virtual orbitals in the orbital
            update, applied in the cycles without DIIS extrapolation (not
            in the amplitudes, see ``level_shift``).  Damps large rotations;
            the converged solution does not depend on it.  Default 0.
            ``fock_shift=0.3, diis_start_grad=1e-2`` is a robust choice for
            difficult cases (stretched bonds, charge delocalisation).
        with_df :
            Density-fitting object.  None means exact integrals.
        laplace : bool
            False (default): the amplitude path.  True turns on the Laplace
            route; c_ss = 0 and density fitting only (O2BMP2, ROO2BMP2, O2BDH, OO-DH):
            Laplace-transformed denominators instead of the amplitudes.
            The OBMP2 potential costs O(laplace_nquad^2 N_aux^2 o v) per
            cycle instead of O(N_aux o^2 v^2 + o^2 v^3); OO-DH costs
            O(laplace_nquad N_aux^2 o v).  Experimental.
        laplace_nquad : int
            Number of points of the minimax Laplace quadrature.  Default 8
            (about 1e-7 Ha for six waters/cc-pVDZ; 10 points: 1e-8 Ha).
        laplace_naf : float
            OBMP2 potential with ``laplace=True``: threshold of the natural
            auxiliary functions used in the Laplace factors (e.g. 1e-5:
            72% of the basis and 2e-7 Ha for six waters/cc-pVDZ).  None (the
            default) keeps the whole auxiliary basis.
        laplace : 'thc'
            Laplace route with tensor-hypercontracted integrals
            (:mod:`pycmf.mol.thc_laplace`, experimental): O(n_q^2 (N_P^3 +
            N_P^2 N)) per cycle, no array of size o*v times a rank; for
            large molecules.  Not with special pairs (core holes).
        laplace_thc_c, laplace_thc_select :
            THC points per basis function (default 8) and their selection
            ('atomic', default; 'cholesky'; see :class:`pycmf.mol.thc.THC`).
        laplace_split : bool or None
            ``laplace=True`` for non-Aufbau determinants: the amplitudes with a
            "special" orbital (a virtual below the highest occupied, such as
            a core hole, or an occupied above the lowest remaining virtual)
            are built explicitly and the quadrature covers the others, which
            all have negative denominators (:func:`pycmf.mol.laplace.special_pairs`).
            None (default): only when the smallest |D| is below 0.01 Eh;
            needed for denominators of either sign.  Unrestricted only.
        fno_thresh : float or None
            Frozen natural orbitals of the virtual space (amplitude path):
            keep the virtual natural orbitals of the second-order density
            with occupation above this threshold (e.g. 1e-5).  The number
            kept is fixed in the first cycle.  The amplitudes are stored
            with the active dimensions only (O(o_act^2 v_act^2) memory).
            None (default): all virtuals.  See :mod:`pycmf.mol.active`.
        fno_nvir : int, list or None
            Number of virtual natural orbitals kept per spin channel
            (instead of ``fno_thresh``).
        fno_correct : bool
            Add the second-order energy of the frozen virtuals,
            E2(all) - E2(active), to the correlation energy (default True).
            It does not change the orbitals.
        fno_rebuild : int
            Cycles between rebuilds of the natural virtuals.  1 (default):
            every cycle (the full-space second-order density is recomputed
            in each cycle).  k > 1: every k-th cycle.  0: only in the first
            cycle.  Between rebuilds the kept natural virtuals (AO
            coefficients) are projected onto the current virtual space, so a
            cycle costs only the active-space work plus the integral
            transformation; the frozen-virtual energy is then that of the
            last rebuild and is recomputed once at the end of the iterations
            (one full-space O(o^2 v^2) pass).  A projection that keeps less
            than ``1 - fno_proj_tol`` of the kept space (smallest singular
            value squared) triggers a rebuild.
        fno_proj_tol : float
            See ``fno_rebuild`` (default 1e-2).
        fno_dv : bool
            With ``fno_rebuild != 1``: in a rebuild cycle the potential is
            also evaluated with all virtuals, and the difference
            dv = v[T] - v[T_active] (AO representation) is added to the
            Fock matrix of the following cycles, so the orbitals relax with
            the frozen virtuals too.  It costs one full-space cycle per
            rebuild.  The energy is not changed by dv (default False).
        fno_final_full : bool
            With ``fno_rebuild != 1``: the energy is evaluated once with all
            virtuals at the final orbitals (one full-space cycle) instead of
            the second-order frozen-virtual correction.  Together with
            ``fno_dv`` the error against the full-space result drops from
            mEh to a few uEh at fno_thresh 1e-3 (C2H6, C8H18/cc-pVDZ); the
            full-space cycles need the full amplitudes in memory
            (default False).

    Saved results:
        converged : bool
        e_tot : total energy
        e_corr : e_tot - E(input mean field)
        e_ref : HF energy of the OBMP2 determinant
        mo_energy, mo_coeff, mo_occ : correlated orbitals, occupied first
    '''

    conv_tol = 1e-8
    conv_tol_grad = None
    max_cycle = 100
    bch_order = 2
    c_w = 0.
    amplitudes = 'mp1'
    w_alg = 'thc'
    c_thc = 10.
    c_os = 1.
    c_ss = 1.
    level_shift = 0.
    occupation = 'aufbau'
    diis = True
    diis_space = 8
    diis_start_cycle = 1
    fock_shift = 0.
    diis_start_grad = None
    solver = 'diis'
    gdm_trust = 0.5
    gdm_history = 20
    sgm_inner = 30
    sgm_trust = .5
    sgm_fd = 1e-5
    sgm_floor = .05
    # whether the energy is stationary in the orbitals (needed by solver='gdm')
    _variational = False
    laplace = False
    laplace_nquad = 8
    # state-specific continuum solvation (pycmf.mol.solvation.SSPCM)
    with_solvent = None
    laplace_naf = None
    laplace_split = None
    laplace_thc_c = 8.
    laplace_thc_select = 'atomic'
    fno_thresh = None
    fno_nvir = None
    fno_correct = True
    fno_rebuild = 1
    fno_proj_tol = 1e-2
    # set by OBDF for one build: active orbitals (per channel, full indices)
    # whose amplitudes are also contracted separately (v[T_act]); with FNO
    # their virtuals are kept unrotated in the active space
    _split_cas = None
    _split = None
    fno_dv = False
    fno_final_full = False

    _keys = {'conv_tol', 'conv_tol_grad', 'max_cycle', 'bch_order', 'c_w', 'amplitudes', 'w_alg', 'c_thc',
             'c_os', 'c_ss',
             'level_shift', 'occupation', 'diis', 'diis_space', 'diis_start_cycle',
             'fock_shift', 'diis_start_grad', 'solver', 'gdm_trust', 'gdm_history',
             'sgm_inner', 'sgm_trust', 'sgm_fd', 'sgm_floor',
             'laplace', 'laplace_nquad', 'laplace_naf', 'laplace_split', 'laplace_thc_c',
             'laplace_thc_select', 'with_solvent',
             'fno_thresh', 'fno_nvir',
             'fno_correct', 'fno_rebuild', 'fno_proj_tol', 'fno_dv',
             'fno_final_full', 'mol', 'max_memory', 'frozen', 'with_df',
             'mo_energy', 'mo_coeff', 'mo_occ', 'converged', 'e_tot', 'e_corr', 'e_ref',
             'e_hf'}

    # number of electrons per occupied spatial orbital of one spin channel
    _occ = None

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None):
        self.mol = mf.mol
        self._scf = mf
        self.verbose = self.mol.verbose
        self.stdout = self.mol.stdout
        self.max_memory = mf.max_memory
        if frozen == 'auto':
            pass
        elif frozen is not None and not isinstance(frozen, (int, numpy.integer)):
            raise TypeError("frozen must be the number of lowest occupied orbitals "
                            "excluded from the amplitudes (an int) or 'auto'.")
        elif frozen is not None and frozen < 0:
            raise ValueError('frozen must be non-negative.')
        self.frozen = frozen if frozen == 'auto' else (int(frozen) if frozen else None)
        self.with_df = getattr(mf, 'with_df', None) or None

        self.mo_energy = None
        self.mo_coeff = mf.mo_coeff if mo_coeff is None else mo_coeff
        self.mo_occ = mf.mo_occ if mo_occ is None else mo_occ
        self.converged = False
        self.e_hf = getattr(mf, 'e_tot', None)
        self.e_tot = None
        self.e_corr = None
        self.e_ref = None
        self._ints = None
        self._hf = None
        self._last = None
        self._laplace_quad = {}
        self._thc = None
        self._t_last = None
        self._fno_nva = None
        self._fno_cache = None
        self._fno_off = False

    # ---- spin handling: implemented by the restricted/unrestricted classes
    def _pack(self, chan):
        raise NotImplementedError

    def _unpack(self, x):
        raise NotImplementedError

    def _make_dm(self, mo_coeff, nocc):
        return [self._occ * c[:, :n].dot(c[:, :n].conj().T) for c, n in zip(mo_coeff, nocc)]

    # ---- building blocks
    def _ncore(self, nocc):
        '''Number of frozen core orbitals per channel.

        With ``frozen = n`` no amplitude carries one of the n lowest occupied
        orbitals of a spin channel.  These orbitals are still relaxed by the
        correlated Fock operator (the correlation potential keeps their rows),
        the convention of :class:`pycmf.pbc.kobmp2.KOBMP2`.  On the plain
        amplitude path the amplitudes are stored over the active orbitals
        only (:mod:`pycmf.mol.active`), which lowers memory and time.  ``frozen='auto'``
        takes the chemical core of PySCF (:func:`pyscf.data.elements.chemcore`,
        which accounts for ECPs), the default of PySCF's frozen-core MP2.
        '''
        if self.frozen == 'auto':
            n = elements.chemcore(self.mol)
        else:
            n = self.frozen or 0
        if n and n >= min(nocc):
            raise ValueError('frozen = %d leaves no correlated occupied orbital '
                             '(nocc = %s).' % (n, list(nocc)))
        return [n] * len(nocc)

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('')
        log.info('******** %s ********', self.__class__)
        log.info('bch_order = %d', self.bch_order)
        if self._uses_w():
            self._check_w()  # every kernel of the derived classes comes here
            log.info('c_w = %g, amplitudes = %s, algorithm = %s', self.c_w, self.amplitudes,
                     'thc' if self._use_thc() else 'exact')
        log.info('c_os = %g  c_ss = %g', self.c_os, self.c_ss)
        log.info('level_shift = %g', self.level_shift)
        log.info('occupation = %s', self.occupation)
        if self.frozen:
            log.info('frozen = %s', self.frozen)
        if self._fno_on():
            log.info('frozen natural virtuals: fno_thresh = %s, fno_nvir = %s, '
                     'fno_correct = %s', self.fno_thresh, self.fno_nvir, self.fno_correct)
        log.info('conv_tol = %g', self.conv_tol)
        log.info('max_cycle = %d', self.max_cycle)
        log.info('DIIS = %s, space = %d', self.diis, self.diis_space)
        if self.fock_shift:
            log.info('fock_shift = %g', self.fock_shift)
        if self.diis_start_grad is not None:
            log.info('diis_start_grad = %g', self.diis_start_grad)
        log.info('integrals = %s', 'density fitting' if self.with_df is not None else 'exact')
        if self.laplace:
            log.info('Laplace-transformed denominators, %d points', self.laplace_nquad)
        log.info('max_memory %d MB (current use %d MB)', self.max_memory, lib.current_memory()[0])
        return self

    def density_fit(self, auxbasis=None, with_df=None):
        '''Use density fitting for the correlation potential.

        Without arguments, the DF object of the mean-field calculation is
        reused if there is one; otherwise an RI-C auxiliary basis is chosen.
        '''
        if with_df is not None:
            self.with_df = with_df
        elif auxbasis is not None or self.with_df is None:
            self.with_df = integrals.make_df(self, auxbasis)
        self._ints = None
        return self

    def reset(self, mol=None):
        '''Drop the cached integrals and intermediates (and move to ``mol``).'''
        if mol is not None:
            self.mol = mol
        self._ints = self._hf = self._last = self._thc = None
        self._t_last = self._fno_nva = self._fno_cache = None
        self._fno_off = False
        self._laplace_quad = {}
        self._ks = self._jk = None
        return self

    def nuc_grad_method(self):
        '''Analytic nuclear gradient (:class:`pycmf.grad.Gradients`; R/U OBMP2, O2BMP2,
        OBDH, O2BDH with density fitting).'''
        from pycmf.grad.obmp2 import Gradients
        return Gradients(self)

    Gradients = nuc_grad_method

    def get_hf(self):
        '''Hartree-Fock object used to build the HF Fock matrix (the input
        mean field itself unless it is a Kohn-Sham object).'''
        if self._hf is None:
            mf = self._scf
            self._hf = mf.to_hf() if hasattr(mf, 'xc') else mf
        return self._hf

    def ao2mo(self):
        '''Integral backend.'''
        if self._ints is None:
            if self.with_df is not None:
                self._ints = integrals.DFInts(self)
            else:
                self._ints = integrals.IncoreInts(self)
        return self._ints

    def _get_hf_veff(self, hf, dm):
        '''HF potential J - K of the density ``dm`` (overloaded by the double
        hybrids, which keep J and K for the Kohn-Sham part).'''
        return hf.get_veff(self.mol, dm)

    def get_reference(self, dm, h1e, vhf, fock_hf, e_hf):
        '''Reference Fock matrix (AO), reference energy and the weight of the
        correlation part.  Overloaded by the double-hybrid methods.'''
        return fock_hf, e_hf, 1.

    def make_amplitudes(self, mo_energy, mo_coeff, nocc, ints=None):
        if self._fno_on():
            raise NotImplementedError('Full-space amplitudes are not available with frozen '
                                      'natural virtuals (fno_thresh/fno_nvir).')
        if ints is None:
            ints = self.ao2mo().update(mo_coeff, nocc)
        blocks = amplitudes.make_blocks(ints, mo_energy, nocc, self.c_os, self.c_ss,
                                        self.level_shift)
        for (x, y), (i, a, j, b) in self._zero_amplitudes():
            for bx, by, t, _ in blocks:
                if (bx, by) == (x, y):
                    t[i, a, j, b] = 0.
                elif (bx, by) == (y, x):
                    t[j, b, i, a] = 0.
        ncore = self._ncore(nocc)
        if any(ncore):
            # frozen core: no amplitude carries a frozen occupied index; the
            # correlation potential still has rows for the frozen orbitals,
            # as in KOBMP2
            for x, y, t, _ in blocks:
                t[:ncore[x]] = 0.
                t[:, :, :ncore[y]] = 0.
        return blocks

    # True when a subclass with its own build() handles frozen natural virtuals
    _fno_own = False

    def _fno_on(self):
        if getattr(self, '_fno_off', False):
            return False
        return self.fno_thresh is not None or self.fno_nvir is not None

    def _active_path(self, nocc):
        '''Whether the amplitudes are built in the active space only (frozen
        core and/or frozen natural virtuals, :mod:`pycmf.mol.active`).'''
        simple = (not self.laplace and self.amplitudes == 'mp1' and not self.c_w and
                  type(self).make_amplitudes is OBMP2Base.make_amplitudes)
        if self._fno_on():
            if not simple:
                raise NotImplementedError(
                    'Frozen natural virtuals need the plain amplitude path (laplace=False, '
                    "c_w=0, amplitudes='mp1') of %s." % self.__class__.__name__)
            return True
        return simple and any(self._ncore(nocc))

    def _zero_amplitudes(self):
        '''Amplitudes ((x, y), (i, a, j, b)) kept at zero (channel numbering,
        full indices).  None by default.'''
        return ()

    def _lccd_exclude(self):
        '''Amplitudes ((x, y), (i, a, j, b)) kept at zero by the LCCD solver.'''
        return self._zero_amplitudes()

    def _fno_spaces(self, dvir, nocc):
        '''Frozen natural virtuals: per channel (protected virtual indices,
        NO occupations, NO vectors in the basis of the other virtuals).
        Virtuals carried by a zeroed amplitude are protected.'''
        protect = [set() for _ in nocc]
        for (x, y), (i, a, j, b) in self._zero_amplitudes():
            protect[x].add(a)
            protect[y].add(b)
        if self._split_cas is not None:
            for s, (act, n) in enumerate(zip(self._split_cas, nocc)):
                protect[s].update(int(a) - n for a in act if a >= n)
        out = []
        for s, d in enumerate(dvir):
            p = numpy.array(sorted(protect[s]), dtype=int)
            rest = numpy.setdiff1d(numpy.arange(d.shape[0]), p)
            w, u = active.natural_orbitals(d[numpy.ix_(rest, rest)])
            out.append((p, w, u))
        return out

    def _fno_project(self, mo_coeff, nocc):
        '''Natural-virtual spaces of the last rebuild projected onto the
        current virtual orbitals (as :meth:`_fno_spaces`), or None if they
        have to be rebuilt (``fno_rebuild``, ``fno_proj_tol``).'''
        cache = self._fno_cache
        k = self.fno_rebuild
        if self._split_cas is not None:
            return None
        if cache is None or 'c_keep' not in cache or k == 1 or (k > 1 and cache['n_build'] >= k):
            return None
        if 's1e' not in cache:
            cache['s1e'] = self.mol.intor_symmetric('int1e_ovlp')
        s1e = cache['s1e']
        out = []
        for c, n, p, ck in zip(mo_coeff, nocc, cache['protect'], cache['c_keep']):
            if c.shape[0] != ck.shape[0]:
                return None
            rest = numpy.setdiff1d(numpy.arange(c.shape[1] - n), p)
            proj = c[:, n:][:, rest].T.dot(s1e).dot(ck)
            u, sig, _ = numpy.linalg.svd(proj, full_matrices=True)
            if ck.shape[1] and sig.min() ** 2 < 1. - self.fno_proj_tol:
                logger.debug(self, 'FNO: projection kept %.4f of the natural virtuals; rebuild',
                             sig.min() ** 2)
                return None
            out.append((p, numpy.zeros(len(rest)), u))
        return out

    def _fno_finish(self, mo_energy, mo_coeff, nocc, im):
        '''Frozen-virtual energy at the final orbitals when the natural
        virtuals were not rebuilt in the last cycle (``fno_rebuild != 1``):
        one full-space E2 pass.  Updates and returns ``im``.'''
        cache = self._fno_cache
        if (im is not None and cache is not None and self.fno_final_full
                and self.fno_rebuild != 1):
            th, nv = self.fno_thresh, self.fno_nvir
            self.fno_thresh = self.fno_nvir = None
            try:
                im_f = self.build(mo_energy, mo_coeff, nocc)
            finally:
                self.fno_thresh, self.fno_nvir = th, nv
            logger.info(self, 'FNO: full-space energy at the final orbitals %.12g '
                        '(FNO %.12g)', im_f.e_tot, im.e_tot)
            im.e_corr += im_f.e_tot - im.e_tot
            im.e_tot = im_f.e_tot
            im.e_fno = 0.
            return im
        if (im is None or cache is None or not self.fno_correct or self.fno_rebuild == 1
                or cache.get('n_build', 1) <= 1 or 'e_act' not in cache):
            return im
        ints = self.ao2mo().update(mo_coeff, nocc)
        _, e_full = active.virtual_density(
            ints, mo_energy, nocc, self._ncore(nocc), self.c_os, self.c_ss, self.level_shift,
            self._occ, list(self._zero_amplitudes()), self.bch_order, density=False)
        e_fno = e_full - cache['e_act']
        de = getattr(im, 'scale', 1.) * (e_fno - im.e_fno)
        logger.info(self, 'FNO: frozen-virtual energy at the final orbitals %.10g '
                    '(last rebuild %.10g)', e_fno, im.e_fno)
        im.e_fno = cache['e_fno'] = e_fno
        im.e_corr += de
        im.e_tot += de
        return im

    def _fno_count(self, spaces):
        '''Number of NOs kept per channel (fixed in the first cycle when
        ``fno_thresh`` is used).'''
        nno = [len(w) for _, w, _ in spaces]
        if self.fno_nvir is not None:
            n = self.fno_nvir
            n = list(n) if isinstance(n, (list, tuple, numpy.ndarray)) else [n] * len(nno)
            return [max(0, min(int(a) - len(p), m)) for a, (p, _, _), m in zip(n, spaces, nno)]
        if self._fno_nva is None:
            self._fno_nva = [min(m, max(1, int(numpy.count_nonzero(w > self.fno_thresh))))
                             for (_, w, _), m in zip(spaces, nno)]
            logger.info(self, 'FNO: %s of %s natural virtuals kept (plus %s protected)',
                        self._fno_nva, nno, [len(p) for p, _, _ in spaces])
            if self._fno_nva == nno and self._split_cas is None:
                # nothing is frozen: the later cycles take the path without FNO
                logger.info(self, 'FNO: no virtual orbital below fno_thresh = %g; FNO is '
                            'switched off after this cycle', self.fno_thresh)
                self._fno_off = True
        return list(self._fno_nva)

    def _build_active(self, ints, mo_energy, mo_coeff, nocc, fock_hf):
        '''Correlation potential with active-space amplitudes.  Returns
        (v, c0, rdm, e_fno) in the basis of ``mo_coeff``.'''
        nchan = len(nocc)
        ncore = self._ncore(nocc)
        nvir = [len(e) - n for e, n in zip(mo_energy, nocc)]
        holes = list(self._zero_amplitudes())
        rot = None
        e_full = 0.
        pos = [numpy.arange(v) for v in nvir]   # virtual index -> rotated position
        cache = None
        if self._fno_on():
            spaces = self._fno_project(mo_coeff, nocc)
            if spaces is None:
                dvir, e_full = active.virtual_density(
                    ints, mo_energy, nocc, ncore, self.c_os, self.c_ss, self.level_shift,
                    self._occ, holes, self.bch_order)
                spaces = self._fno_spaces(dvir, nocc)
                cache = {'n_build': 0}
                if self.fno_dv and self.fno_rebuild != 1 and getattr(self, '_split_cas', None) is None:
                    blocks_f, _ = active.make_blocks(ints, mo_energy, nocc, ncore, nvir,
                                                     self.c_os, self.c_ss, self.level_shift)
                    for (x, y), (i, a, j, b) in holes:
                        if i < ncore[x] or j < ncore[y]:
                            continue
                        for bx, by, t, _ in blocks_f:
                            if (bx, by) == (x, y):
                                t[i - ncore[x], a, j - ncore[y], b] = 0.
                            elif (bx, by) == (y, x):
                                t[j - ncore[y], b, i - ncore[x], a] = 0.
                    cache['v_full'] = active.correlation_potential(
                        ints, blocks_f, fock_hf, nocc, ncore, nvir, self.bch_order,
                        weight=self._occ)[0]
                    blocks_f = None
            else:
                cache = self._fno_cache
            nkeep = self._fno_count(spaces)
            nva = [len(p) + k for (p, _, _), k in zip(spaces, nkeep)]
            rot, e_rot, c_rot, f_rot = [], [], [], []
            for s in range(nchan):
                n = nocc[s]
                p, _, u = spaces[s]
                r, ev = active.no_rotation(mo_energy[s][n:], p, u, nkeep[s])
                pos[s] = numpy.full(nvir[s], -1)
                pos[s][p] = numpy.arange(len(p))
                rot.append(r)
                e_rot.append(numpy.concatenate((mo_energy[s][:n], ev)))
                c_rot.append(numpy.hstack((mo_coeff[s][:, :n], mo_coeff[s][:, n:].dot(r))))
                f = fock_hf[s].copy()
                f[:, n:] = f[:, n:].dot(r)
                f[n:] = r.T.dot(f[n:])
                f_rot.append(f)
            if hasattr(ints, 'rotate_virtuals'):
                ints.rotate_virtuals(c_rot, rot)
            else:
                ints.update(c_rot, nocc)
            cache['n_build'] += 1
            if cache['n_build'] == 1:
                cache['protect'] = [p for p, _, _ in spaces]
                # kept natural virtuals (AO coefficients) for the projection
                cache['c_keep'] = [c[:, n + len(p):n + len(p) + k] for c, n, (p, _, _), k
                                   in zip(c_rot, nocc, spaces, nkeep)]
        else:
            nva, e_rot, f_rot = nvir, mo_energy, fock_hf
        blocks, ints_a = active.make_blocks(ints, e_rot, nocc, ncore, nva, self.c_os,
                                            self.c_ss, self.level_shift)
        for (x, y), (i, a, j, b) in holes:
            if i < ncore[x] or j < ncore[y]:
                continue
            for bx, by, t, _ in blocks:
                if (bx, by) == (x, y):
                    t[i - ncore[x], pos[x][a], j - ncore[y], pos[y][b]] = 0.
                elif (bx, by) == (y, x):
                    t[j - ncore[y], pos[y][b], i - ncore[x], pos[x][a]] = 0.
        v, c0, rdm = active.correlation_potential(ints, blocks, f_rot, nocc, ncore, nva,
                                                  self.bch_order, weight=self._occ)
        v_act = None
        if self._split_cas is not None:
            occ_act, vir_act = [], []
            for s in range(nchan):
                act = numpy.asarray(self._split_cas[s], dtype=int)
                o = numpy.zeros(nocc[s], dtype=bool)
                o[act[act < nocc[s]]] = True
                if o[:ncore[s]].any():
                    raise NotImplementedError('Active orbitals in the frozen core.')
                vv = numpy.zeros(nva[s], dtype=bool)
                vv[pos[s][act[act >= nocc[s]] - nocc[s]]] = True
                occ_act.append(o[ncore[s]:])
                vir_act.append(vv)
            blocks_act = amplitudes.restrict_to_active(blocks, occ_act, vir_act)
            v_act, c0_act, _ = active.correlation_potential(
                ints, blocks_act, f_rot, nocc, ncore, nva, self.bch_order, weight=self._occ)
            self._split = (v_act, c0_act)
        e_fno = 0.
        if rot is not None:
            if self.fno_correct:
                e_act = active.active_e2_amp(blocks, e_rot, nocc, ncore, nva, self.c_os,
                                             self.c_ss, self.level_shift, self._occ,
                                             self.bch_order)
                if cache['n_build'] == 1:
                    cache['e_fno'] = e_full - e_act
                # the frozen-virtual energy of the last rebuild; see _fno_finish
                cache['e_act'] = e_act
                e_fno = cache['e_fno']
            self._fno_cache = cache
            for s in range(nchan):
                n, r = nocc[s], rot[s]
                for w in (v,) if v_act is None else (v, v_act):
                    x = w[s].copy()
                    x[:, n:] = x[:, n:].dot(r.T)
                    x[n:] = r.dot(x[n:])
                    w[s] = x
                if rdm is not None and rdm[1][s] is not None:
                    rdm[1][s] = r.dot(rdm[1][s]).dot(r.T)
            if 'v_full' in cache:
                s1e = self.mol.intor_symmetric('int1e_ovlp')
                cache['dv_ao'] = [s1e.dot(c).dot(vf - vv).dot(c.T).dot(s1e)
                                  for c, vf, vv in zip(mo_coeff, cache.pop('v_full'), v)]
        return v, c0, rdm, e_fno

    def get_laplace_thc(self):
        '''THC factors of ``laplace='thc'`` (built once per geometry).'''
        th = getattr(self, '_laplace_thc', None)
        if th is None:
            if self.with_df is None:
                raise RuntimeError("laplace='thc' needs density fitting (density_fit()).")
            experimental("laplace='thc'")
            th = thc.THC(self.mol, self.with_df, self.laplace_thc_c,
                         select=self.laplace_thc_select, max_memory=self.max_memory)
            logger.info(self, 'THC-Laplace: %d interpolation points (%s)', th.npt,
                        self.laplace_thc_select)
            self._laplace_thc = th
        return th

    def _check_laplace(self):
        if self.with_df is None:
            raise RuntimeError('laplace=True needs density fitting (density_fit()).')
        if self.c_ss != 0:
            # the same-spin exchange (ia|jb)(ib|ja) does not factorise over
            # the auxiliary index, so it would stay O(N^5)
            raise NotImplementedError('laplace=True needs c_ss = 0 (O2BMP2, O2BDH, OO-DH '
                                      'with c_ss=0).')

    def _uses_w(self):
        return bool(self.c_w) or self.amplitudes != 'mp1'

    def _use_thc(self):
        if self.w_alg not in ('thc', 'exact'):
            raise ValueError("w_alg must be 'thc' or 'exact'")
        return self.w_alg == 'thc' and self.with_df is not None

    def _check_w(self, nmo=None):
        # only classes that declare it themselves (not their subclasses, e.g.
        # the double hybrids, whose reference and scaling differ)
        if not type(self).__dict__.get('_w_ok', False):
            raise NotImplementedError('c_w and amplitudes are available for OBMP2 only, '
                                      'not for %s.' % self.__class__.__name__)
        if self.amplitudes not in ('mp1', 'lccd'):
            raise ValueError("amplitudes must be 'mp1' or 'lccd'")
        if self.bch_order != 2 or self.laplace:
            raise NotImplementedError('c_w needs bch_order = 2 and laplace = False.')
        if self.amplitudes == 'lccd' and (self.c_os != 1 or self.c_ss != 1 or self.level_shift):
            raise NotImplementedError("amplitudes = 'lccd' needs c_os = c_ss = 1 and no "
                                      'level_shift.')
        if nmo is None or self._use_thc():
            return
        mem = len(nmo) * (len(nmo) + 1) / 2 * nmo[0]**4 * 8 / 1e6
        if mem > self.max_memory:
            raise RuntimeError('The W term needs %.0f MB for the MO integrals, more than '
                               "max_memory (%d MB).  Use density_fit() and w_alg = 'thc'."
                               % (mem, self.max_memory))

    def _w_engine(self, ints, mo_coeff, nocc):
        '''(residual, potential) functions of an amplitude accessor.'''
        if self._use_thc():
            if self._thc is None or self._thc.with_df is not self.with_df:
                self._thc = thc.THC(self.mol, self.with_df, self.c_thc)
            w = bch_wthc.WTerm(self._thc, mo_coeff, nocc, self.max_memory / 4)
            return w.residuals, lambda t: w.potential(t, self._occ)
        g = bch_w.full_integrals(ints, len(nocc))
        o = [slice(0, nocc[x % len(nocc)]) for x in (0, 1)]
        u = [slice(nocc[x % len(nocc)], None) for x in (0, 1)]
        return (lambda t: bch_w.residual_function(t, g, o, u),
                lambda t: bch_w.potential(t, g, ints.nmo, nocc, self._occ))

    def _solve_lccd(self, ints, residuals, fock_hf, mo_coeff, nocc):
        s1e = self._scf.get_ovlp()
        t0 = None
        if self._t_last is not None:
            t_old, c_old, n_old = self._t_last
            if n_old == list(nocc) and all(a.shape == b.shape for a, b in zip(c_old, mo_coeff)):
                u = [a.T.dot(s1e).dot(b) for a, b in zip(c_old, mo_coeff)]
                t0 = t_old.rotate([a[:n, :n] for a, n in zip(u, nocc)],
                                  [a[n:, n:] for a, n in zip(u, nocc)])
        nchan = len(nocc)
        t = lccd.solve(self, lambda x, y: ints.ovov(x % nchan, y % nchan), residuals, fock_hf,
                       nocc, self._ncore(nocc), self.c_w, t0, tol=min(1e-6, 10 * self.conv_tol),
                       exclude=self._lccd_exclude())
        self._t_last = (t, [c.copy() for c in mo_coeff], list(nocc))
        return t

    def build(self, mo_energy, mo_coeff, nocc):
        '''Correlated Fock matrix and energy for a given set of orbitals.

        All arguments are lists over spin channels; orbitals are ordered as
        [occupied | virtual].
        '''
        hf = self.get_hf()
        s1e = hf.get_ovlp()
        h1e = hf.get_hcore()
        dm_chan = self._make_dm(mo_coeff, nocc)
        dm = self._pack(dm_chan)
        e_sol_shift = 0.
        if self.with_solvent is not None:
            # the reaction field acts as a one-body operator in every Fock
            # matrix (reference and amplitude equations); its energy is
            # e_sol, not the expectation value tr(gamma v_sol)
            e_sol, v_sol = self.with_solvent.kernel(dm)
            h1e = h1e + v_sol
            dm_tot = dm[0] + dm[1] if numpy.ndim(dm) == 3 else dm
            e_sol_shift = e_sol - numpy.einsum('ij,ji->', dm_tot, v_sol).real
        vhf = self._get_hf_veff(hf, dm)
        e_hf = hf.energy_elec(dm, h1e, vhf)[0] + hf.energy_nuc()
        fock_hf_ao = self._unpack(h1e + vhf)
        fock_hf = [c.conj().T.dot(f).dot(c) for c, f in zip(mo_coeff, fock_hf_ao)]

        if self._uses_w():
            self._check_w([c.shape[1] for c in mo_coeff])
        e_fno = 0.
        if self.laplace == 'thc':
            # THC-Laplace: no three-index MO tensor is formed
            self._check_laplace()
            blocks = None
            v, c0, rdm = thc_laplace.correlation_potential(
                self.get_laplace_thc(), mo_coeff, mo_energy, nocc, fock_hf, self.c_os,
                self.level_shift, self.bch_order, self._occ, self._ncore(nocc),
                self.laplace_nquad, self.verbose, self._laplace_quad, self.laplace_split)
            ints = None
        else:
            ints = self.ao2mo().update(mo_coeff, nocc)
        if ints is None:
            pass
        elif self._active_path(nocc):
            blocks = None
            v, c0, rdm, e_fno = self._build_active(ints, mo_energy, mo_coeff, nocc, fock_hf)
        elif self.laplace:
            self._check_laplace()
            blocks = None
            v, c0, rdm = laplace.correlation_potential(
                ints, mo_energy, nocc, fock_hf, self.c_os, self.level_shift,
                self.bch_order, self._occ, self._ncore(nocc), self.laplace_nquad,
                self.verbose, self._laplace_quad, self.laplace_naf, self.laplace_split)
        else:
            if self._uses_w():
                residuals, w_potential = self._w_engine(ints, mo_coeff, nocc)
            if self.amplitudes == 'lccd':
                t = self._solve_lccd(ints, residuals, fock_hf, mo_coeff, nocc)
                blocks = t.blocks()
            else:
                blocks = self.make_amplitudes(mo_energy, mo_coeff, nocc, ints)
                if self.c_w:
                    t = bch_w.spin_tensors(blocks, len(nocc))
            v, c0, rdm = bch.correlation_potential(
                ints, blocks, fock_hf, nocc, self.bch_order, weight=self._occ)
            if self.c_w:
                v_w, c0_w, _ = w_potential(t)
                v = [a + self.c_w * b for a, b in zip(v, v_w)]
                c0 += self.c_w * c0_w
        e_c = c0 + self._occ * sum(numpy.trace(x[:n, :n]) for x, n in zip(v, nocc)) + e_fno
        cache = self._fno_cache
        if (e_fno or self._fno_on()) and cache is not None and 'dv_ao' in cache \
                and getattr(self, '_split_cas', None) is None:
            # frozen-virtual part of the potential (fno_dv): orbitals only
            v = [x + c.T.dot(d).dot(c) for x, c, d in zip(v, mo_coeff, cache['dv_ao'])]

        fock_ref_ao, e_ref, scale = self.get_reference(dm, h1e, vhf, fock_hf_ao, e_hf)
        e_ref += e_sol_shift
        e_hf += e_sol_shift
        fock_ao, fock_mo = [], []
        for s, c in enumerate(mo_coeff):
            sc = s1e.dot(c)
            fock_ao.append(fock_ref_ao[s] + scale * sc.dot(v[s]).dot(sc.conj().T))
            fock_mo.append(c.conj().T.dot(fock_ref_ao[s]).dot(c) + scale * v[s])

        im = Intermediates()
        im.e_ref = e_ref
        im.e_corr = scale * e_c
        im.scale = scale
        im.e_tot = e_ref + scale * e_c
        im.e_hf = e_hf
        im.dm_chan = dm_chan
        im.fock_ao = fock_ao
        im.fock_mo = fock_mo
        im.fock_hf = fock_hf
        im.v = v
        im.c0 = c0
        im.e_fno = e_fno
        im.rdm = rdm
        im.blocks = blocks
        im.nocc = list(nocc)
        return im

    def _init_orbitals(self):
        '''Starting orbitals, occupied first, as lists over spin channels.'''
        mf = self._scf
        # orbital energies saved with the orbitals (a restart) if there are any
        e0 = mf.mo_energy if self.mo_energy is None else self.mo_energy
        mo_energy = self._unpack(numpy.array(e0, copy=True))
        mo_coeff = self._unpack(numpy.array(self.mo_coeff, copy=True))
        mo_occ = self._unpack(numpy.asarray(self.mo_occ))
        out = [occupation.sort_by_occupation(e, c, o)
               for e, c, o in zip(mo_energy, mo_coeff, mo_occ)]
        return [x[0] for x in out], [x[1] for x in out], [x[2] for x in out]

    def kernel(self):
        '''Run the self-consistent calculation and return the total energy.'''
        if self.verbose >= logger.WARN:
            self.check_sanity()
        self.dump_flags()
        if self.occupation not in occupation.SCHEMES:
            raise ValueError('occupation must be one of %s' % (occupation.SCHEMES,))
        self._fno_nva = None
        self._fno_cache = None
        self._fno_off = False
        if self._fno_on() and type(self).build is not OBMP2Base.build and not self._fno_own:
            raise NotImplementedError('fno_thresh/fno_nvir are not available for %s.'
                                      % self.__class__.__name__)
        mo_energy, mo_coeff, nocc = self._init_orbitals()
        if self.solver == 'gdm':
            if not self._variational:
                raise NotImplementedError(
                    "solver='gdm' minimizes the energy; the energy of %s is not "
                    'stationary at the solution of its equations.' % self.__class__.__name__)
            from pycmf.core import gdm
            self.converged, self.e_tot, mo_energy, mo_coeff, im = gdm.kernel(
                self, mo_coeff, nocc)
        elif self.solver == 'diis':
            self.converged, self.e_tot, mo_energy, mo_coeff, im = scf_loop.kernel(
                self, mo_energy, mo_coeff, nocc)
        elif self.solver == 'sgm':
            if self._fno_on():
                raise NotImplementedError("solver='sgm' is not available with frozen natural "
                                          'virtuals.')
            from pycmf.core import sgm
            self.converged, self.e_tot, mo_energy, mo_coeff, im = sgm.kernel(
                self, mo_energy, mo_coeff, nocc)
        else:
            raise ValueError("solver must be 'diis', 'gdm' or 'sgm'")
        self.e_ref = im.e_ref
        if self.e_hf is not None:
            self.e_corr = self.e_tot - self.e_hf
        self.mo_energy = self._pack(mo_energy)
        self.mo_coeff = self._pack(mo_coeff)
        self.mo_occ = self._pack([numpy.where(numpy.arange(c.shape[1]) < n, self._occ, 0.)
                                  for c, n in zip(mo_coeff, nocc)])
        im.blocks = None  # amplitudes are rebuilt on demand
        self._last = im
        self._finalize()
        return self.e_tot

    def _finalize(self):
        name = self.__class__.__name__
        if self.converged:
            logger.note(self, '%s converged.  E(%s) = %.15g', name, name, self.e_tot)
        else:
            logger.warn(self, '%s not converged after %d cycles.  E = %.15g',
                        name, self.max_cycle, self.e_tot)
        return self

    # ---- state after convergence
    def _channels(self):
        '''Converged (mo_energy, mo_coeff, nocc) as lists over channels.'''
        if self.mo_energy is None:
            raise RuntimeError('Run kernel() first.')
        mo_occ = self._unpack(numpy.asarray(self.mo_occ))
        nocc = [int(numpy.count_nonzero(o > 0)) for o in mo_occ]
        return (self._unpack(numpy.asarray(self.mo_energy)),
                self._unpack(numpy.asarray(self.mo_coeff)), nocc)

    def get_intermediates(self, with_amplitudes=False):
        '''Intermediates of the converged solution (rebuilt if amplitudes
        are requested).'''
        if with_amplitudes:
            ch = self._channels()
            im = self.build(*ch)
            if im.blocks is None:  # Laplace path: amplitudes only on request
                im.blocks = self.make_amplitudes(*ch)
            return im
        if self._last is None:
            raise RuntimeError('Run kernel() first.')
        return self._last

    def get_fock(self, ao_repr=False):
        '''Converged correlated Fock matrix.'''
        im = self.get_intermediates()
        return self._pack(im.fock_ao if ao_repr else im.fock_mo)

    def get_vcorr(self):
        '''Correlation potential in the basis of the converged orbitals.'''
        return self._pack(self.get_intermediates().v)

    def make_rdm1(self, ao_repr=True, correlated=False):
        '''One-particle density matrix.

        Args:
            correlated : False for the density of the OBMP2 determinant
                ("HF-like"); True to add the unrelaxed second-order
                correction built from the converged amplitudes ("MP2-like").
        '''
        return properties.rdm.make_rdm1(self, ao_repr, correlated)

    def dip_moment(self, correlated=False, unit='Debye', verbose=None):
        return properties.rdm.dip_moment(self, correlated, unit, verbose)

    def ip_koopmans(self):
        '''Ionization potential(s) from the highest occupied orbital energy.'''
        return self._pack([-e[n - 1] for e, _, n in zip(*self._channels())])

    def ip_2h1p(self, nroots=1, **kwargs):
        '''Ionization potentials with the relaxation of the ion, see
        :mod:`pycmf.mol.ip`.  Returns (energies, one-hole weights).'''
        from pycmf.mol import ip
        e, w = ip.ionization_potentials(self, nroots, **kwargs)
        return (e[0], w[0]) if len(e) == 1 else (e, w)

    def ea_koopmans(self):
        '''Electron affinity(ies) from the lowest virtual orbital energy.'''
        return self._pack([-e[n] for e, _, n in zip(*self._channels())])


class ROBMP2(OBMP2Base):
    '''OBMP2 with a closed-shell restricted reference.'''
    _occ = 2
    _w_ok = True

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None):
        if isinstance(mf, scf.uhf.UHF) or isinstance(mf, scf.rohf.ROHF):
            raise TypeError('ROBMP2 needs a closed-shell RHF/RKS reference; '
                            'use UOBMP2 for open shells.')
        OBMP2Base.__init__(self, mf, frozen, mo_coeff, mo_occ)

    def _pack(self, chan):
        return chan[0]

    def _unpack(self, x):
        return [x]

    def spin_square(self):
        return 0., 1.


class UOBMP2(OBMP2Base):
    '''OBMP2 with an unrestricted reference.'''
    _occ = 1
    _w_ok = True

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None):
        if not isinstance(mf, scf.uhf.UHF):
            mf = mf.to_uhf()
        OBMP2Base.__init__(self, mf, frozen, mo_coeff, mo_occ)

    def _pack(self, chan):
        if isinstance(chan[0], numpy.ndarray):
            return numpy.array(chan)
        return tuple(chan)

    def _unpack(self, x):
        return [x[0], x[1]]

    def spin_square(self, correlated=False):
        '''<S^2> and 2S+1.

        Args:
            correlated : False for the OBMP2 determinant; True to add the
                first-order amplitude correction (projected value).
        '''
        return properties.spin.spin_square(self, correlated)

    def hfcc(self, atoms=None, correlated=False):
        '''Isotropic hyperfine coupling constants (MHz).'''
        return properties.hfcc.isotropic(self, atoms, correlated)

    def g_tensor(self, gauge_origin=None, correlated=False, cphf=True,
                 somf=False, amfi=True, verbose=None):
        '''Electronic g-tensor using OBMP2 orbitals and orbital energies.

        Args:
            cphf: coupled-perturbed PSO response (default True); False
                gives the uncoupled sum over states.
            somf: use spin-orbit mean-field for 2e SOC (default False).
            amfi: use atomic mean-field integrals (default True, with somf).

        Returns a :class:`~pycmf.properties.gtensor.GTensorResult`.
        '''
        return properties.gtensor.g_tensor(
            self, gauge_origin, correlated, cphf=cphf, somf=somf, amfi=amfi,
            verbose=verbose)


def OBMP2(mf, frozen=None, mo_coeff=None, mo_occ=None, **kwargs):
    '''OBMP2 for a restricted closed-shell or an unrestricted reference.

    Keyword arguments are set as attributes of the returned object.
    '''
    if isinstance(mf, scf.uhf.UHF) or isinstance(mf, scf.rohf.ROHF):
        mp = UOBMP2(mf, frozen, mo_coeff, mo_occ)
    else:
        mp = ROBMP2(mf, frozen, mo_coeff, mo_occ)
    return mp.set(**kwargs)


def O2BMP2(mf, c_os=None, frozen=None, mo_coeff=None, mo_occ=None, **kwargs):
    '''Spin-opposite-scaled OBMP2: only opposite-spin amplitudes, scaled by
    ``c_os``.

    There is no universal value of ``c_os``; it has to be given explicitly.
    Published choices are 1.2 (singlet-triplet gaps, charge-transfer
    excitations), 1.1 (ionization potentials) and 1.7 (inverted
    singlet-triplet gaps).
    '''
    if c_os is None:
        raise ValueError('O2BMP2 needs an explicit c_os (e.g. c_os=1.2).')
    return OBMP2(mf, frozen, mo_coeff, mo_occ, c_os=c_os, c_ss=0., **kwargs)


def OBMP2W(mf, frozen=None, mo_coeff=None, mo_occ=None, c_w=1., **kwargs):
    '''OBMP2+W: OBMP2 with the fluctuation potential W in the second
    commutator,

        H + [H, A]_1 + 1/2 [[F, A], A]_1 + c_w/2 [[W, A], A]_1.

    The first cycle from HF orbitals is MP3 for c_w = 1 (MP2.5 for c_w = 0.5);
    c_w = 0 is OBMP2.  Experimental.
    '''
    experimental('OBMP2W')
    return OBMP2(mf, frozen, mo_coeff, mo_occ, c_w=c_w, **kwargs)


def OBLCCD(mf, frozen=None, mo_coeff=None, mo_occ=None, c_w=1., **kwargs):
    '''OBMP2+W with stationary amplitudes (one-body linearised CCD).

    The energy functional of OBMP2+W is made stationary with respect to the
    doubles amplitudes instead of using first-order amplitudes.  For weakly
    correlated molecules.  Use ``.density_fit()`` for the O(N^5) algorithm.
    Experimental.
    '''
    experimental('OBLCCD')
    return OBMP2(mf, frozen, mo_coeff, mo_occ, c_w=c_w, amplitudes='lccd', **kwargs)
