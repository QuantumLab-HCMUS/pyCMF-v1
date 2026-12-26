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

"""
Orbital-optimised ADAPT-VQE on the bare Hamiltonian, followed by one OBDF
downfolding and an ADAPT-VQE on the downfolded Hamiltonian (OO-ADAPT + OBDF).

    1. OO-ADAPT : PySCF CASSCF whose active-space solver is ADAPT-VQE
       (:class:`ADAPTCASSolver`); the RDMs of the orbital step are those of the
       ADAPT state.  With an exact solver this is CASSCF.
    2. OBDF     : the OO orbitals are canonicalised with the OBMP2 Fock matrix
       F-bar inside the blocks [core | active occupied | active virtual |
       external] of each spin channel (the active space is unchanged), and the
       OBDF Hamiltonian is built once at these orbitals
       (:func:`obdf_at_orbitals`).  Closed shells use a restricted OBMP2
       (ROBDF), open shells an unrestricted one (UOBDF).
    3. ADAPT    : ADAPT-VQE on the OBDF active Hamiltonian, optionally with the
       OBDF gradient screening (``screen='obdf'``, restricted only).  An
       unrestricted OBDF Hamiltonian is first expressed in the common OO active
       orbitals (spin-dependent h1, bare h2; :func:`active_integrals`) and solved
       spin pure.

Measurement-saving options (defaults keep the original algorithm):

    * ``oo_warm``: keep the ADAPT ansatz between the CASSCF calls and only
      re-optimise it on the new integrals, growing it further only if the pool
      gradient is still above ``conv_tol`` (instead of rebuilding ADAPT from
      |HF> at every macro iteration);  ``oo_lazy_tol`` also skips the pool
      measurement until the energy change between calls is below it;
      ``oo_screen='symmetry'`` measures only the symmetry-allowed generators.
    * ``final_solver='relax'``: re-optimise the amplitudes of the OO ansatz on
      H_OBDF (no pool measurement) instead of a second ADAPT run.
    * ``start='obmp2_no'``: start the orbital optimisation from the natural
      orbitals of the correlated OBMP2 density.  ADAPT keeps the point-group
      symmetry of |HF> exactly, so the orbital step cannot change the irreps of
      the active orbitals: from RHF orbitals with the wrong irreps (H2O: active
      virtuals A1, B2, B2 instead of A1, B1, B2) it stalls on a symmetric
      saddle point of CASSCF.  The natural orbitals pick the active orbitals by
      occupation.  (An explicit ``mo_coeff`` sorted by irrep also avoids it.)

The OBDF correction is applied once, after the orbital optimisation, not
inside it: the OBDF energy is not bounded from below with respect to the
orbitals, and optimising the orbitals on the OBDF Hamiltonian collapses in
compressed geometries.

Usage::

    >>> from pycmf.qcsolver.oo_adapt import OOADAPTOBDF
    >>> run = OOADAPTOBDF(mf, ncas=6, nelecas=6).kernel()
    >>> run.e_oo, run.e_obdf, run.adapt.n_grad
"""

import numpy
from pyscf import ao2mo, fci, lib, mcscf
from pyscf.lib import logger

import pycmf
from pycmf.qcsolver.adapt import ADAPTVQE, sector_to_civec


# ---------------------------------------------------------------------------
# step 1: ADAPT-VQE as the CASSCF active-space solver
# ---------------------------------------------------------------------------


class ADAPTCASSolver(fci.direct_spin1.FCISolver):
    """Active-space solver for :class:`pyscf.mcscf.CASSCF` that runs ADAPT-VQE.

    The ADAPT state is converted to a PySCF CI vector, so the RDMs, the
    orbital gradient and ``spin_square`` of CASSCF work unchanged.  Closed
    shells and high-spin open shells (``nelecas = (n_a, n_b)``, n_a > n_b) are
    supported.

    Args:
        adapt_kwargs : keyword arguments of :class:`ADAPTVQE` (pool, conv_tol, ...)
        warm : keep the ansatz of the previous call (re-optimise, then grow)
        lazy_tol : with ``warm``, only re-optimise the amplitudes, and measure the
            pool only when the energy changed by less than ``lazy_tol`` since the
            previous call (None: measure at every call)

    Attributes:
        history : one dict per call (nops, n_grad, n_fev, e_tot, err_exact)
    """

    def __init__(self, mol=None, adapt_kwargs=None, warm=False, lazy_tol=None):
        fci.direct_spin1.FCISolver.__init__(self, mol)
        kw = dict(pool='GSD', select='grad', conv_tol=1e-4)
        kw.update(adapt_kwargs or {})
        self.adapt_kwargs = kw
        self.warm = warm
        self.lazy_tol = lazy_tol
        self.history = []
        self.adapt = None

    def kernel(self, h1, h2, norb, nelec, ci0=None, ecore=0, **kwargs):
        nelec = fci.addons._unpack_nelec(nelec, self.spin)
        h2 = ao2mo.restore(1, h2, norb)
        kw = dict(self.adapt_kwargs)
        verbose = kw.pop('verbose', 0)
        prev = self.adapt if self.warm else None
        if prev is not None and prev.op_indices:
            kw.update(init_ops=list(prev.op_indices), init_theta=list(prev.theta))
        n_grad = n_fev = 0
        av = None
        if 'init_ops' in kw and self.lazy_tol is not None and self.history:
            av = ADAPTVQE.from_integrals(h1, h2, ecore, nelec, verbose=verbose, grow=False, **kw)
            e = av.kernel()
            n_fev += av.n_fev
            if abs(e - self.history[-1]['e_tot']) < self.lazy_tol:
                kw.update(init_ops=list(av.op_indices), init_theta=list(av.theta))
                av = None
        if av is None:
            av = ADAPTVQE.from_integrals(h1, h2, ecore, nelec, verbose=verbose, **kw)
            e = av.kernel()
            n_grad += int(av.n_grad)
            n_fev += av.n_fev
        ci = sector_to_civec(av.psi, norb, nelec)
        self.history.append(
            dict(
                nops=len(av.op_indices),
                n_grad=n_grad,
                n_fev=n_fev,
                e_tot=float(e),
                err_exact=float(e - av.e_fci),
            )
        )
        self.adapt = av
        return e, ci

    def approx_kernel(self, h1, h2, norb, nelec, ci0=None, **kwargs):
        # CASSCF micro iterations: no classical CI response in the full CI space;
        # the orbitals are rotated at the RDMs of the last ADAPT state
        return None, ci0


# ---------------------------------------------------------------------------
# step 2: OBDF once at given orbitals
# ---------------------------------------------------------------------------


def canonicalize_blocks(mp, mo_coeff, mo_energy, blocks, nocc, tol=1e-10, max_cycle=300):
    """Diagonalise the OBMP2 F-bar inside each orbital block, per spin channel,
    to self-consistency.  ``mo_coeff``, ``mo_energy``, ``blocks``, ``nocc`` are
    lists over spin channels (one channel for a restricted OBMP2)."""
    C = [numpy.array(c, copy=True) for c in mo_coeff]
    eps = [numpy.array(e, copy=True) for e in mo_energy]
    for _ in range(max_cycle):
        fm = mp.build(eps, C, nocc).fock_mo
        diff = 0.0
        for s in range(len(C)):
            F = 0.5 * (fm[s] + fm[s].T)
            new = eps[s].copy()
            for b in blocks[s]:
                w, v = numpy.linalg.eigh(F[numpy.ix_(b, b)])
                C[s][:, b] = C[s][:, b] @ v
                new[b] = w
            diff = max(diff, numpy.abs(new - eps[s]).max())
            eps[s] = new
        if diff < tol:
            break
    return C, eps


def obmp2_natural_orbitals(mf, obmp2_kwargs=None):
    """(natural orbitals, occupations) of the correlated OBMP2 1-RDM (spin
    summed), by decreasing occupation: a starting point of the orbital
    optimisation that selects the active orbitals by occupation, not by irrep."""
    from scipy.linalg import eigh

    mp = pycmf.OBMP2(mf, verbose=0, **(obmp2_kwargs or {})).run()
    dm = numpy.asarray(mp.make_rdm1(ao_repr=True, correlated=True))
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    s = mf.mol.intor('int1e_ovlp')
    occ, no = eigh(s @ dm @ s, s)
    return no[:, ::-1], occ[::-1]


def obdf_at_orbitals(mf, mo_coeff, ncas, nelecas, ncore, obmp2_kwargs=None):
    """OBDF object built once at the orbitals ``mo_coeff`` (columns ordered
    [core | active | external], active orbitals ordered by decreasing
    occupation, e.g. CASSCF natural orbitals).

    Args:
        mf : RHF (closed shell) or ROHF/UHF (open shell) of the molecule
        nelecas : int or (n_a, n_b) active electrons
        ncore : number of doubly occupied core orbitals
    """
    mol = mf.mol
    if isinstance(nelecas, (int, numpy.integer)):
        nb = (nelecas - mol.spin) // 2
        nelecas = (nelecas - nb, nb)
    mp = pycmf.OBMP2(mf, verbose=0, **(obmp2_kwargs or {}))
    restricted = mp._occ == 2
    C0 = numpy.asarray(mo_coeff)
    nmo = C0.shape[1]
    if restricted:
        nocc = [mol.nelectron // 2]
        nact_occ = [nelecas[0]]
        if nelecas[0] != nelecas[1]:
            raise ValueError('open-shell active space needs an ROHF/UHF reference')
    else:
        nocc = [mol.nelec[0], mol.nelec[1]]
        nact_occ = list(nelecas)
    blocks = []
    for s in range(len(nocc)):
        if ncore + nact_occ[s] != nocc[s]:
            raise ValueError('ncore + active electrons does not match the occupation')
        b = [
            numpy.arange(0, ncore),
            numpy.arange(ncore, nocc[s]),
            numpy.arange(nocc[s], ncore + ncas),
            numpy.arange(ncore + ncas, nmo),
        ]
        blocks.append([x for x in b if len(x)])
    e0 = numpy.asarray(mf.mo_energy)
    e0 = [e0 if e0.ndim == 1 else e0[s] for s in range(len(nocc))]
    C, eps = canonicalize_blocks(mp, [C0] * len(nocc), e0, blocks, nocc)
    if restricted:
        mp.mo_coeff, mp.mo_energy = C[0], eps[0]
        mp.mo_occ = numpy.where(numpy.arange(nmo) < nocc[0], 2.0, 0.0)
    else:
        mp.mo_coeff, mp.mo_energy = numpy.array(C), numpy.array(eps)
        mp.mo_occ = numpy.array([numpy.where(numpy.arange(nmo) < n, 1.0, 0.0) for n in nocc])
    mp._last = mp.build(eps, C, nocc)
    ham = pycmf.OBDF(mp, ncas=ncas, nelecas=nelecas)
    ham.verbose = 0
    return ham.build()


def active_integrals(ham, c_act):
    """(h1, h2, e_core, nelec) of an OBDF object in the active orbitals
    ``c_act`` (AO x ncas).  Restricted: h1 (n, n).  Unrestricted: the alpha and
    beta active orbitals of OBDF span the same space as ``c_act``; h1 is
    returned as (2, n, n) in that common basis and h2 (bare) is recomputed in it."""
    from pycmf.qcsolver.mapping import obdf_integrals

    if ham.h1eff is None:
        ham.build()
    if ham.restricted:
        h1, h2, ecore, nelec = obdf_integrals(ham)
        u = ham.mo_coeff.T @ ham.mol.intor('int1e_ovlp') @ c_act
        h1 = u.T @ h1 @ u
        h2 = numpy.einsum('pqrs,pi,qj,rk,sl->ijkl', h2, u, u, u, u, optimize=True)
        return h1, h2, ecore, nelec
    s = ham.mol.intor('int1e_ovlp')
    h1 = []
    for spin in (0, 1):
        u = numpy.asarray(ham.mo_coeff[spin]).T @ s @ c_act
        if abs(u.T @ u - numpy.eye(u.shape[1])).max() > 1e-6:
            raise ValueError('alpha/beta active spaces differ from c_act')
        h1.append(u.T @ numpy.asarray(ham.h1eff[spin]) @ u)
    n = c_act.shape[1]
    h2 = ao2mo.restore(1, ao2mo.full(ham.mol, c_act), n)
    return numpy.array(h1), h2, float(ham.e_core), tuple(ham.nelecas)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


class OOADAPTOBDF(lib.StreamObject):
    """OO-ADAPT on the bare Hamiltonian -> OBDF once -> ADAPT on H_OBDF.

    Args:
        mf : RHF (closed shell) or ROHF (high-spin open shell)
        ncas, nelecas : active space
        mo_coeff : starting orbitals of the orbital optimisation (default mf;
            ignored with ``start='obmp2_no'``)

    Attributes:
        oo_solver : 'adapt' (ADAPT-VQE in the orbital step) or 'fci' (CASSCF)
        start : None (``mo_coeff``) or 'obmp2_no' (OBMP2 natural orbitals)
        oo_warm : warm-start ADAPT between the orbital steps
        oo_lazy_tol : with ``oo_warm``, measure the pool only once the energy
            change between orbital steps is below this (None: every step)
        oo_screen : None or 'symmetry' (gradient screening in the orbital step)
        adapt_kwargs : keyword arguments of the ADAPT runs (both steps)
        screen : screening of the final ADAPT ('obdf', 'symmetry' or None;
            'obdf' falls back to 'symmetry' for open shells)
        screen_frac : fraction measured with screen='obdf'
        final_solver : 'adapt', 'relax' (re-optimise the OO ansatz on H_OBDF,
            no pool measurement; needs oo_solver='adapt') or 'fci' (exact)
        wfnsym : target irrep of the CASSCF step with oo_solver='fci'
        casscf_kwargs : attributes set on the CASSCF object.  With
            oo_solver='adapt' a conv_tol far below the accuracy of the ADAPT
            energies (about conv_tol of ADAPT squared) makes the number of macro
            iterations, hence the cost, depend on round-off; 1e-6 is a safe choice
        oo_check : with oo_solver='adapt', also run CASSCF with the exact solver
            from the same starting orbitals and warn when the two orbital
            optimisations end more than ``oo_check_tol`` apart (a different
            CASSCF solution, a symmetric saddle point, or an unconverged ADAPT)
        oo_check_tol : threshold of that test (Ha)

    Saved results:
        e_oo : OO-ADAPT (or CASSCF) energy
        oo_converged : whether the orbital optimisation converged
        e_casscf : CASSCF energy of the ``oo_check`` run (None without it)
        e_obdf : energy of the final solver on H_OBDF
        e_obdf_exact : exact (FCI) energy of H_OBDF
        mc : the CASSCF object; obdf : the OBDF object; adapt : final ADAPTVQE
        oo_n_grad, oo_n_fev : gradients measured and energy evaluations in the
            orbital step (oo_solver='adapt')
        n_grad, n_fev : the same for the final step
    """

    def __init__(self, mf, ncas, nelecas, mo_coeff=None):
        self.mf = mf
        self.mol = mf.mol
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.ncas = ncas
        if isinstance(nelecas, (int, numpy.integer)):
            nb = (nelecas - self.mol.spin) // 2
            nelecas = (nelecas - nb, nb)
        self.nelecas = tuple(int(x) for x in nelecas)
        self.mo_coeff = mf.mo_coeff if mo_coeff is None else mo_coeff
        self.oo_solver = 'adapt'
        self.start = None
        self.oo_warm = False
        self.oo_lazy_tol = None
        self.oo_screen = None
        self.adapt_kwargs = {}
        self.screen = 'obdf'
        self.screen_frac = 0.3
        self.final_solver = 'adapt'
        self.wfnsym = None
        self.casscf_kwargs = dict(conv_tol=1e-8, max_cycle_macro=100)
        self.oo_check = False
        self.oo_check_tol = 1e-4
        self.e_oo = self.e_obdf = self.e_obdf_exact = None
        self.oo_converged = None
        self.e_casscf = None
        self.mc = self.obdf = self.adapt = None
        self.oo_n_grad = self.oo_n_fev = self.n_grad = self.n_fev = None

    def kernel(self):
        log = logger.new_logger(self)
        mf, ncas, nelecas = self.mf, self.ncas, self.nelecas
        relax = self.final_solver == 'relax'
        if relax and self.oo_solver != 'adapt':
            raise ValueError("final_solver='relax' needs oo_solver='adapt'")
        mo0 = self.mo_coeff
        if self.start == 'obmp2_no':
            mo0, occ = obmp2_natural_orbitals(mf)
            log.info('start: OBMP2 natural orbitals, occupations %s', occ[: mf.mol.nelectron // 2 + ncas])
        elif self.start is not None:
            raise ValueError(f'Unknown start: {self.start}')
        mc = mcscf.CASSCF(mf, ncas, nelecas)
        # 'relax' keeps the OO ansatz, so its active basis must not be rotated
        mc.natorb = not relax
        mc.verbose = max(0, self.verbose - 2)
        for k, v in self.casscf_kwargs.items():
            setattr(mc, k, v)
        if self.oo_solver == 'adapt':
            kw = dict(self.adapt_kwargs)
            if self.oo_screen is not None:
                kw['screen'] = self.oo_screen
            mc.fcisolver = ADAPTCASSolver(self.mol, kw, warm=self.oo_warm, lazy_tol=self.oo_lazy_tol)
        elif self.oo_solver == 'fci':
            if self.wfnsym is not None:
                mc.fcisolver.wfnsym = self.wfnsym
        else:
            raise ValueError(f'Unknown oo_solver: {self.oo_solver}')
        mc.fcisolver.spin = nelecas[0] - nelecas[1]
        if nelecas[0] == nelecas[1] and self.oo_solver == 'fci':
            mc.fix_spin_(ss=0.0)
        mc.kernel(mo0)
        self.mc, self.e_oo = mc, mc.e_tot
        self.oo_converged = bool(mc.converged)
        if self.oo_solver == 'adapt':
            self.oo_n_grad = sum(h['n_grad'] for h in mc.fcisolver.history)
            self.oo_n_fev = sum(h.get('n_fev', 0) for h in mc.fcisolver.history)
        log.info('OO step (%s): E = %.12f, converged %s', self.oo_solver, mc.e_tot, mc.converged)
        if not mc.converged:
            log.warn('orbital optimisation not converged (E = %.12f)', mc.e_tot)
        if self.oo_check and self.oo_solver == 'adapt':
            self.e_casscf = self._casscf_check(mo0, log)

        nc = mc.ncore
        mo_obdf = mc.mo_coeff
        if relax:
            # OBDF wants the active orbitals ordered by occupation: natural orbitals
            # of the OO state; the integrals are then expressed in the OO basis
            d1 = mc.fcisolver.make_rdm1(mc.ci, ncas, nelecas)
            v = numpy.linalg.eigh(d1)[1][:, ::-1]
            mo_obdf = mc.mo_coeff.copy()
            mo_obdf[:, nc : nc + ncas] = mc.mo_coeff[:, nc : nc + ncas] @ v
        ham = obdf_at_orbitals(mf, mo_obdf, ncas, nelecas, nc)
        self.obdf = ham
        c_act = mc.mo_coeff[:, nc : nc + ncas]
        h1, h2, ecore, nel = active_integrals(ham, c_act)
        if h1.ndim == 2:
            solver = fci.direct_spin1.FCI()
            if nel[0] == nel[1]:
                solver = fci.addons.fix_spin_(solver, ss=0.0)
            self.e_obdf_exact = float(solver.kernel(h1, h2, ncas, nel)[0]) + ecore
        else:
            self.e_obdf_exact = (
                float(fci.direct_uhf.kernel((h1[0], h1[1]), (h2, h2, h2), ncas, nel)[0]) + ecore
            )
        if self.final_solver == 'fci':
            self.e_obdf = self.e_obdf_exact
        elif relax:
            oo = mc.fcisolver.adapt
            kw = dict(pool='GSD', select='grad', conv_tol=1e-4, verbose=0)
            kw.update(self.adapt_kwargs)
            kw.update(init_ops=list(oo.op_indices), init_theta=list(oo.theta), grow=False)
            av = ADAPTVQE.from_integrals(h1, h2, ecore, nel, **kw)
            self.e_obdf = av.kernel()
            self.adapt = av
            self.n_grad, self.n_fev = 0, av.n_fev
        elif self.final_solver == 'adapt':
            kw = dict(pool='GSD', select='grad', conv_tol=1e-4, verbose=0)
            kw.update(self.adapt_kwargs)
            screen = self.screen
            if h1.ndim == 3 and screen == 'obdf':
                log.info('screen=obdf is restricted only: using symmetry screening')
                screen = 'symmetry'
            if h1.ndim == 2 and screen == 'obdf':
                # OBDF screening needs the OBDF object and its own orbitals
                av = ADAPTVQE(
                    ham,
                    screen='obdf',
                    screen_frac=self.screen_frac,
                    **{k: v for k, v in kw.items() if k != 'verbose'},
                )
                av.verbose = kw['verbose']
            else:
                av = ADAPTVQE.from_integrals(h1, h2, ecore, nel, screen=screen, **kw)
            self.e_obdf = av.kernel()
            self.adapt = av
            self.n_grad, self.n_fev = int(av.n_grad), av.n_fev
        else:
            raise ValueError(f'Unknown final_solver: {self.final_solver}')
        log.note(
            'OO-ADAPT + OBDF: E_OO = %.10f  E_OBDF = %.10f  (exact %.10f)',
            self.e_oo,
            self.e_obdf,
            self.e_obdf_exact,
        )
        return self

    def _casscf_check(self, mo0, log):
        """CASSCF (exact solver) from ``mo0``; warns when it ends away from E_OO.
        E_OO below CASSCF means the two runs reached different CASSCF solutions
        (check the active orbitals of both states before using either);
        E_OO above it means the ADAPT orbital step stopped early or on a saddle."""
        nelecas = self.nelecas
        mc = mcscf.CASSCF(self.mf, self.ncas, nelecas)
        mc.verbose = 0
        for k, v in self.casscf_kwargs.items():
            setattr(mc, k, v)
        if self.wfnsym is not None:
            mc.fcisolver.wfnsym = self.wfnsym
        mc.fcisolver.spin = nelecas[0] - nelecas[1]
        if nelecas[0] == nelecas[1]:
            mc.fix_spin_(ss=0.0)
        e = float(mc.kernel(mo0)[0])
        d = self.e_oo - e
        log.info('oo_check: CASSCF %.12f, E_OO - CASSCF = %.3e', e, d)
        if d < -self.oo_check_tol:
            log.warn(
                'E_OO lies %.2e Ha below CASSCF from the same start: different CASSCF '
                'solutions; compare the active orbitals before using either',
                -d,
            )
        elif d > self.oo_check_tol:
            log.warn(
                'E_OO lies %.2e Ha above CASSCF from the same start: the ADAPT orbital '
                'step stopped early or on a saddle point',
                d,
            )
        return e
