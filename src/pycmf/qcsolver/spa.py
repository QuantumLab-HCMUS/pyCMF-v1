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
SPA-VQE with active-space orbital optimisation (SPA-OO) for OBDF Hamiltonians.

Workflow::

    mp = pycmf.OBMP2(mf).run()
    obdf = spa.obdf_active_space(mp, ncas=4, nelecas=4)        # OBMP2 natural orbitals
    u = spa.pair_orbitals(obdf, 'lno')                           # localized NOs
    mc = spa.SPAOO.from_obdf(obdf)
    mc.orbital_opt = False
    mc.kernel(u0=u)                                              # SPA in fixed LNOs
    mc = spa.SPAOO.from_obdf(obdf)
    mc.kernel(u0=u)                                              # SPA-OO started at the LNOs
    mc.energy(encoding='pair', noise_params={}, mode='readout')  # noisy energy at theta*
    h1, h2, e_core, nelec = spa.bare_integrals(obdf)             # undressed Hamiltonian

The quantum state is the separable pair approximation (SPA) in the pair
encoding (:mod:`pycmf.qcsolver.pair`).  The orbitals of the active space are
rotated classically: after each VQE step the pair RDMs are measured on the
circuit and the rotation that minimises the energy of these RDMs is applied to
the integrals (two-step orbital optimisation).  Rotations among active orbitals
leave the downfolded Hamiltonian, and hence its exact (FCI) energy, unchanged;
they only change the quality of the pair ansatz.

The pair (seniority-zero) ansatz is not invariant to these rotations.  The
symmetric natural orbitals are a poor choice when bonds are stretched; NOs
localized separately in the occupied and virtual blocks (:func:`pair_orbitals`)
are close to the optimised orbitals and need no orbital optimisation on the
device.
'''

import copy
import sys
import numpy as np
import scipy.linalg
import scipy.optimize

from pyscf import lib, fci
from pyscf.lib import logger

from pycmf.qcsolver import pair
from pycmf.qcsolver.mapping import obdf_integrals, qubit_hamiltonian
from pycmf.qcsolver.estimator import PauliEstimator


# ---------------------------------------------------------------------------
# orbitals and active space
# ---------------------------------------------------------------------------

def _irrep_blocks(mol, c, s):
    '''Split the span of the orthonormal orbitals ``c`` into irreps.

    Returns a list of ``(irrep_name, u)``; ``c @ u`` are symmetry-adapted
    orbitals spanning the same space.  Works when degenerate partners are mixed.
    '''
    out = []
    for name, b in zip(mol.irrep_name, mol.symm_orb):
        if b.shape[1] == 0:
            continue
        sb = s.dot(b)
        m = c.T.dot(sb).dot(np.linalg.solve(b.T.dot(sb), sb.T.dot(c)))
        w, u = np.linalg.eigh((m + m.T) * .5)
        sel = w > .5
        if sel.any():
            out.append((name, u[:, sel]))
    if sum(u.shape[1] for _, u in out) != c.shape[1]:
        raise RuntimeError('The orbital space is not a sum of irreducible representations.')
    return out


def _block_diag(mol, c, mat, s):
    '''Eigenvectors of ``c.T mat c`` within each irrep (or globally without symmetry).

    Returns (orbitals, eigenvalues, irrep labels).
    '''
    parts = _irrep_blocks(mol, c, s) if mol.symmetry else [(None, np.eye(c.shape[1]))]
    cols, vals, labs = [], [], []
    for name, u in parts:
        cu = c.dot(u)
        w, v = np.linalg.eigh(cu.T.dot(mat).dot(cu))
        cols.append(cu.dot(v))
        vals.append(w)
        labs += [name] * w.size
    return np.hstack(cols), np.concatenate(vals), labs


def select_active(score_occ, score_vir, lab_occ, lab_vir, nocc_act, nvir_act, irreps=None):
    '''Indices of the active occupied and virtual orbitals.

    Occupied orbitals with the smallest score and virtual orbitals with the
    largest score are taken (score = natural occupation, or minus the orbital
    energy for the occupied and minus the orbital energy for the virtual ones).
    ``irreps = {name: (nocc, nvir)}`` restricts the choice irrep by irrep.
    '''
    score_occ = np.asarray(score_occ)
    score_vir = np.asarray(score_vir)
    if irreps is None:
        occ = np.argsort(score_occ, kind='stable')[:nocc_act]
        vir = np.argsort(-score_vir, kind='stable')[:nvir_act]
        return np.sort(occ), np.sort(vir)
    if sum(v[0] for v in irreps.values()) != nocc_act or \
            sum(v[1] for v in irreps.values()) != nvir_act:
        raise ValueError(f'irreps {irreps} do not add up to {nocc_act} occupied and '
                         f'{nvir_act} virtual active orbitals.')
    occ, vir = [], []
    for name, (no, nv) in irreps.items():
        io = [i for i in np.argsort(score_occ, kind='stable') if lab_occ[i] == name][:no]
        iv = [i for i in np.argsort(-score_vir, kind='stable') if lab_vir[i] == name][:nv]
        if len(io) < no or len(iv) < nv:
            raise ValueError(f'Not enough orbitals of symmetry {name} for the active space.')
        occ += io
        vir += iv
    return np.sort(occ), np.sort(vir)


def obdf_active_space(mp, ncas, nelecas, orbitals='natural', irreps=None):
    '''Restricted OBDF Hamiltonian on OBMP2 natural or canonical orbitals.

    Args:
        mp : converged closed-shell OBMP2 object (no frozen core)
        ncas, nelecas : active orbitals and electrons (nelecas even)
        orbitals : 'natural' (natural orbitals of the unrelaxed OBMP2 density,
            active = smallest occupied / largest virtual occupations) or
            'canonical' (orbitals closest to the Fermi level)
        irreps : optional ``{irrep: (n_occupied, n_virtual)}`` with the point
            group of ``mp.mol``, e.g. ``{'A1': (1, 1), 'B2': (1, 1)}`` for the
            two O-H bonds of water

    The orbitals are reordered as [inactive | active occupied | active virtual |
    external] and made semicanonical in each block with the correlated Fock
    matrix (block by block, so the amplitudes of OBDF use diagonal energies).

    Returns:
        OBDF object (built); ``obdf.mp`` is the OBMP2 copy with these orbitals,
        ``obdf.active_info`` holds occupations, energies and irreps of the
        active orbitals.
    '''
    from pycmf.downfold.obdf import OBDF
    from pycmf.properties import rdm

    if not getattr(mp, 'converged', False):
        logger.warn(mp, 'OBMP2 is not converged; the OBDF Hamiltonian may be unreliable.')
    mo_energy, mo_coeff, nocc = mp._channels()
    if len(nocc) != 1:
        raise NotImplementedError('obdf_active_space needs a restricted (closed-shell) OBMP2.')
    if nelecas % 2:
        raise ValueError('nelecas must be even (closed-shell pairs).')
    mol = mp.mol
    c, nocc = mo_coeff[0], nocc[0]
    nmo = c.shape[1]
    nocc_act = nelecas // 2
    nvir_act = ncas - nocc_act
    if nocc_act > nocc or nvir_act > nmo - nocc or nvir_act < 0:
        raise ValueError('Active space does not fit in the orbital space.')
    s = mol.intor_symmetric('int1e_ovlp')
    fock = np.asarray(mp.get_fock(ao_repr=True))
    d = rdm.make_rdm1_mo(mp, correlated=True)[0]       # alpha occupations in [0, 1]
    sc = s.dot(c)
    dm_ao = c.dot(d).dot(c.T)                            # alpha OBMP2 density, AO basis
    if orbitals == 'natural':
        mat = sc.dot(d).dot(sc.T)                        # c'^T mat c' = density in orbitals c'
        co, wo, lo = _block_diag(mol, c[:, :nocc], mat, s)
        cv, wv, lv = _block_diag(mol, c[:, nocc:], mat, s)
        score_o, score_v = 2 * wo, 2 * wv
    elif orbitals == 'canonical':
        co, wo, lo = _block_diag(mol, c[:, :nocc], fock, s)
        cv, wv, lv = _block_diag(mol, c[:, nocc:], fock, s)
        score_o, score_v = -wo, -wv
    else:
        raise ValueError(f'Unknown orbitals: {orbitals}')
    io, iv = select_active(score_o, score_v, lo, lv, nocc_act, nvir_act, irreps)
    inact = np.setdiff1d(np.arange(nocc), io)
    ext = np.setdiff1d(np.arange(nmo - nocc), iv)

    cols, eps, labs, occs = [], [], [], []
    for cb, idx, sc in ((co, inact, score_o), (co, io, score_o),
                        (cv, iv, score_v), (cv, ext, score_v)):
        if idx.size == 0:
            continue
        csc, e, lsc = _block_diag(mol, cb[:, idx], fock, s)
        cols.append(csc)
        eps.append(e)
        labs += lsc
        # the semicanonical rotation mixes natural orbitals of the same block;
        # the block's natural occupations are kept for information
        occs.append(np.sort(np.asarray(sc)[idx])[::-1])
    c_new = np.hstack(cols)
    e_new = np.concatenate(eps)
    mp2 = copy.copy(mp)
    mp2.mo_coeff = c_new
    mp2.mo_energy = e_new
    mp2._ints = None
    obdf = OBDF(mp2, ncas, nelecas)
    obdf.build()
    ninact = inact.size
    act = slice(ninact, ninact + ncas)
    obdf.active_info = dict(
        orbitals=orbitals,
        occupations=np.concatenate(occs)[act].tolist() if orbitals == 'natural' else None,
        mo_energy=e_new[act].tolist(),
        irreps=[labs[i] for i in range(ninact, ninact + ncas)],
        ninactive=int(ninact))
    obdf.dm1_obmp2_ao = dm_ao
    return obdf


def bare_integrals(obdf):
    '''(h1, h2, e_core, nelec) of the bare (undressed) active-space Hamiltonian
    in the active orbitals of ``obdf``.

    Same orbitals and frozen inactive core as the OBDF Hamiltonian, without
    the one-body dressing from the external space; comparing the two separates
    the external (dynamic) correlation brought by OBDF from the ansatz error.
    '''
    from pyscf import mcscf, ao2mo
    mp = obdf.mp
    ncas = obdf.ncas
    nelec = tuple(int(n) for n in obdf.nelecas)
    cas = mcscf.CASCI(mp._scf, ncas, nelec)
    h1, e_core = cas.get_h1eff(mp.mo_coeff)
    h2 = ao2mo.restore(1, cas.get_h2eff(mp.mo_coeff), ncas)
    return np.asarray(h1), h2, float(e_core), nelec


def _boys(mol, c, seed=3, scale=.3):
    '''Boys-localized orbitals spanning c.  Symmetric (canonical or natural)
    orbitals are a stationary point of the Boys functional, so the search
    starts from a small random rotation of c.'''
    from pyscf import lo
    if c.shape[1] < 2:
        return c
    k = np.random.default_rng(seed).normal(0, scale, (c.shape[1],) * 2)
    loc = lo.Boys(mol, c.dot(scipy.linalg.expm(k - k.T)))
    loc.init_guess = None
    loc.conv_tol = 1e-10
    loc.verbose = 0
    return loc.kernel()


def pair_orbitals(obdf, kind='lno', seed=3):
    '''Rotation u of the active orbitals of ``obdf`` (columns: new orbitals in
    the basis of the active orbitals), to fix or start the SPA orbitals.

    Args:
        obdf : OBDF object from :func:`obdf_active_space`
        kind : 'semicanonical' (identity: the orbitals of ``obdf``),
            'no' (natural orbitals of the OBMP2 density in the active occupied
            and active virtual blocks, decreasing occupation) or
            'lno' (these NOs Boys-localized separately in the occupied and in
            the virtual block; breaks the point-group symmetry)
        seed : seed of the small random rotation that starts the localization

    Use with ``SPAOO.kernel(u0=u)``; the pairs are then chosen in the rotated
    orbitals.  Occupied and virtual orbitals are never mixed, so the closed-shell
    reference determinant is unchanged.
    '''
    ncas = obdf.ncas
    nocc = obdf.nelecas[0]
    if kind == 'semicanonical':
        return np.eye(ncas)
    if kind not in ('no', 'lno'):
        raise ValueError(f'Unknown kind: {kind}')
    ni = obdf.active_info['ninactive']
    c_act = obdf.mp.mo_coeff[:, ni:ni + ncas]
    s = obdf.mol.intor_symmetric('int1e_ovlp')
    sc = s.dot(c_act)
    d = sc.T.dot(obdf.dm1_obmp2_ao).dot(sc)
    u = np.zeros((ncas, ncas))
    u[:nocc, :nocc] = np.linalg.eigh(d[:nocc, :nocc])[1][:, ::-1]
    u[nocc:, nocc:] = np.linalg.eigh(d[nocc:, nocc:])[1][:, ::-1]
    if kind == 'no':
        return u
    cno = c_act.dot(u)
    loc = np.hstack([_boys(obdf.mol, cno[:, :nocc], seed),
                     _boys(obdf.mol, cno[:, nocc:], seed)])
    u = sc.T.dot(loc)
    # remove the round-off of the AO back-transformation (u is orthogonal)
    w, _, vt = np.linalg.svd(u)
    return w.dot(vt)


def circuit_resources(qc):
    '''Qubits, CNOT count, depth and two-qubit depth of a circuit.'''
    ops = qc.count_ops()
    return dict(nqubits=qc.num_qubits, ncx=int(ops.get('cx', 0)), depth=qc.depth(),
                depth_2q=qc.depth(lambda inst: inst.operation.num_qubits == 2),
                nparams=qc.num_parameters)


# ---------------------------------------------------------------------------
# SPA-OO driver
# ---------------------------------------------------------------------------

def _minimize(f, starts, stochastic=False, maxiter=None):
    best = None
    for x0 in starts:
        x0 = np.asarray(x0, dtype=float)
        if stochastic:
            r = scipy.optimize.minimize(f, x0, method='COBYLA',
                                        options={'maxiter': maxiter or 300, 'rhobeg': .2})
        else:
            r = scipy.optimize.minimize(f, x0, method='BFGS',
                                        options={'gtol': 1e-8, 'maxiter': maxiter or 500})
        if best is None or r.fun < best.fun:
            best = r
    return best


class SPAOO(lib.StreamObject):
    '''SPA ansatz with active-space orbital optimisation for a spin-free
    active-space Hamiltonian (OBDF or bare CAS).

    Args:
        h1, h2, e_core : active-space integrals (h2 in chemists' notation, 4-index)
        nelec : number of active electrons (int, even) or (nalpha, nbeta) with nalpha == nbeta

    Attributes:
        pairs : list of (i, a); None = chosen by ``pairing``
        pairing : 'pt' (perturbative pair weights), 'best' (lowest classical SPA
            energy over all assignments, in the starting orbitals) or 'doci'
        orbital_opt : optimise the active orbitals (False = plain SPA-VQE)
        noise_params : None for an ideal device, a dict (``{}`` = default noise)
            for a noisy simulation of the whole SPA-OO loop
        mode : 'raw', 'readout' or 'zne' (used when noise_params is not None)
        shots : None (exact probabilities) or number of shots per circuit
        max_cycle, conv_tol, conv_tol_grad : macro-iteration control
        n_starts, start_scale : number of starting rotations (identity + random
            rotations exp(kappa), kappa_pq ~ N(0, start_scale)) when no u0 is given

    Saved results:
        e_tot, theta, u (rotation of the active orbitals), h1, h2 (rotated
        integrals), dm1, dm2 (pair RDMs in the rotated basis), converged,
        history (energy per macro iteration), ncircuits (circuit executions
        of kernel, one per measurement basis and ZNE fold factor, all starts)
    '''

    _keys = {'h1_in', 'h2_in', 'e_core', 'nelec', 'npair', 'norb', 'pairs', 'pairing',
             'orbital_opt', 'noise_params', 'mode', 'shots', 'seed', 'zne_factors',
             'max_cycle', 'conv_tol', 'conv_tol_grad', 'e_tot', 'theta', 'u', 'h1', 'h2',
             'dm1', 'dm2', 'converged', 'history', 'grad_norm', 'theta0', 'n_starts',
             'start_scale', 'ncircuits'}

    def __init__(self, h1, h2, e_core, nelec):
        h1 = np.asarray(h1, dtype=float)
        h2 = np.asarray(h2, dtype=float)
        n = h1.shape[0]
        if h2.ndim != 4:
            from pyscf import ao2mo
            h2 = ao2mo.restore(1, h2, n)
        if isinstance(nelec, (int, np.integer)):
            if nelec % 2:
                raise ValueError('SPA needs an even number of electrons.')
            nelec = (nelec // 2, nelec // 2)
        if nelec[0] != nelec[1]:
            raise ValueError('SPA needs a closed-shell active space (nalpha == nbeta).')
        self.h1_in, self.h2_in, self.e_core = h1, h2, float(e_core)
        self.norb, self.nelec, self.npair = n, tuple(nelec), int(nelec[0])
        if n < 2 * self.npair:
            raise ValueError('SPA needs at least as many active virtual orbitals as pairs.')
        self.verbose = logger.NOTE
        self.stdout = sys.stdout
        self.pairs = None
        self.pairing = 'pt'
        self.orbital_opt = True
        self.noise_params = None
        self.mode = 'readout'
        self.shots = None
        self.seed = 7
        self.zne_factors = (1, 3, 5)
        self.max_cycle = 100
        self.n_starts = 12
        self.start_scale = .6
        self.conv_tol = 1e-9
        self.conv_tol_grad = 1e-5
        self.theta0 = None
        self.e_tot = None
        self.theta = None
        self.u = None
        self.h1 = None
        self.h2 = None
        self.dm1 = None
        self.dm2 = None
        self.converged = False
        self.history = []
        self.grad_norm = None
        self.ncircuits = 0

    @classmethod
    def from_obdf(cls, obdf):
        '''Build from an OBDF object (restricted).'''
        h1, h2, e_core, nelec = obdf_integrals(obdf)
        obj = cls(h1, h2, e_core, nelec)
        obj.verbose = obdf.verbose
        obj.stdout = obdf.stdout
        return obj

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('******** %s ********', self.__class__)
        log.info('active space: %d orbitals, %d pairs', self.norb, self.npair)
        log.info('pairs = %s (pairing = %s)', self.pairs, self.pairing)
        log.info('orbital_opt = %s', self.orbital_opt)
        if self.noise_params is None:
            log.info('ideal device (statevector)')
        else:
            log.info('noise_params = %s, mode = %s, shots = %s',
                     self.noise_params, self.mode, self.shots)
        log.info('max_cycle = %d, conv_tol = %g, conv_tol_grad = %g, n_starts = %d',
                 self.max_cycle, self.conv_tol, self.conv_tol_grad, self.n_starts)
        return self

    # -- helpers ------------------------------------------------------------
    def _estimator(self, observables, noise_params, shots, seed=None):
        qc = pair.spa_circuit(self.norb, self.pairs)
        return PauliEstimator(qc, observables, noise_params=noise_params, shots=shots,
                              seed=self.seed if seed is None else seed,
                              zne_factors=self.zne_factors)

    def _rotated(self, u):
        return pair.rotate_integrals(self.h1_in, self.h2_in, u)

    # -- main loop ------------------------------------------------------------
    def kernel(self, u0=None, theta0=None):
        '''Alternate SPA-VQE (angles) and orbital steps until self-consistent.

        Args:
            u0 : starting rotation of the active orbitals (e.g. from
                :func:`pair_orbitals`); a single start.  Default: the identity
                and ``n_starts - 1`` random rotations; the lowest result is kept.
                The symmetric starting orbitals are usually a stationary point
                of the orbital landscape (not the minimum), so the random
                starts are needed.
            theta0 : starting angles.  Default: ``self.theta0``; else, with
                ``pairing='best'``, the optimal angles of the classical SPA energy
                in the first starting orbitals; else 2 arctan(t_ia) from the
                first-order pair amplitudes

        Returns:
            e_tot
        '''
        log = logger.new_logger(self)
        n = self.norb
        if u0 is not None:
            starts = [np.asarray(u0, dtype=float)]
        else:
            rng = np.random.default_rng(self.seed)
            npar = n * (n - 1) // 2
            starts = [np.eye(n)] + [
                scipy.linalg.expm(pair._kappa(rng.normal(0, self.start_scale, npar), n))
                for _ in range(max(self.n_starts, 1) - 1)]
            if not self.orbital_opt:
                starts = starts[:1]
        theta_pairing = None
        if self.pairs is None:   # chosen in the first starting orbitals
            self.pairs, th = pair.spa_pairing(*self._rotated(starts[0]), self.npair,
                                              self.pairing)
            if self.pairing == 'best':
                # optimal angles of the classical SPA energy in these orbitals
                theta_pairing = th
        else:
            self.pairs = [tuple(int(v) for v in p) for p in self.pairs]
        self.dump_flags()
        best = None
        self.ncircuits = 0
        for k, u in enumerate(starts):
            t0 = theta0 if theta0 is not None else self.theta0
            if t0 is None and k == 0:
                t0 = theta_pairing
            out = self._run(u, t0)
            self.ncircuits += out.pop('ncircuits')
            log.info('start %2d: E = %.12f  cycles = %d  converged = %s',
                     k, out['e_tot'], len(out['history']), out['converged'])
            if best is None or out['e_tot'] < best['e_tot'] - 1e-10:
                best = out
        for key, val in best.items():
            setattr(self, key, val)
        log.note('%s E = %.12f  (%s)', 'SPA-OO' if self.orbital_opt else 'SPA', self.e_tot,
                 'ideal' if self.noise_params is None
                 else f'noisy, mode = {self.mode}')
        if not self.converged:
            log.warn('SPA-OO not converged in %d cycles', self.max_cycle)
        return self.e_tot

    def _run(self, u, theta0=None):
        '''One two-step SPA-OO run from the rotation u.'''
        log = logger.new_logger(self)
        n = self.norb
        h1, h2 = self._rotated(u)
        if theta0 is None:
            theta0 = self.theta0
        if theta0 is None:
            t = pair.pair_amplitudes(h1, h2, self.npair)
            theta0 = np.array([2 * np.arctan(t[i, a - self.npair]) for i, a in self.pairs])
        noisy = self.noise_params is not None
        mode = self.mode if noisy else 'raw'
        stochastic = self.shots is not None
        est = self._estimator(pair.pair_observables(n), self.noise_params, self.shots)

        def rdms(theta):
            return pair.pair_rdms(est.expectations(theta, mode), n)

        def energy(theta, a1, a2):
            return pair.energy_from_rdms(a1, a2, self.e_core, *rdms(theta))

        theta = np.asarray(theta0, dtype=float)
        e_old = None
        history = []
        converged = False
        for cycle in range(self.max_cycle):
            starts = [theta] if cycle else [theta, np.zeros_like(theta) + .05]
            res = _minimize(lambda t: energy(t, h1, h2), starts, stochastic)
            theta = res.x
            dm1, dm2 = rdms(theta)
            e = pair.energy_from_rdms(h1, h2, self.e_core, dm1, dm2)
            g = pair.orbital_gradient(h1, h2, dm1, dm2)
            gnorm = float(np.linalg.norm(g[np.tril_indices(n, -1)]))
            history.append(e)
            log.debug('cycle %2d  E = %.12f  dE = %9.2e  |g_orb| = %.2e  theta = %s',
                      cycle, e, 0 if e_old is None else e - e_old, gnorm,
                      np.array2string(theta, precision=5))
            if not self.orbital_opt:
                converged = True
                break
            if e_old is not None and abs(e - e_old) < self.conv_tol and gnorm < self.conv_tol_grad:
                converged = True
                break
            e_old = e
            step, _ = pair.orbital_step(h1, h2, self.e_core, dm1, dm2)
            u = u.dot(step)
            h1, h2 = self._rotated(u)
        return dict(e_tot=e, theta=theta, u=u, h1=h1, h2=h2, dm1=dm1, dm2=dm2,
                    grad_norm=gnorm, history=history, converged=converged,
                    ncircuits=est.ncircuits)

    # -- analysis -------------------------------------------------------------
    def circuit(self, encoding='pair'):
        '''SPA circuit: 'pair' (n qubits) or 'jw' (2n Jordan-Wigner qubits).'''
        self._check_pairs()
        if encoding == 'pair':
            return pair.spa_circuit(self.norb, self.pairs)
        if encoding == 'jw':
            return pair.spa_circuit_jw(self.norb, self.pairs)
        raise ValueError(f'Unknown encoding: {encoding}')

    def hamiltonian(self, encoding='pair'):
        '''Qubit Hamiltonian in the current (optimised) orbitals.'''
        h1, h2 = self._current()
        if encoding == 'pair':
            return pair.pair_hamiltonian(h1, h2, self.e_core)
        if encoding == 'jw':
            return qubit_hamiltonian(h1, h2, self.e_core)[0]
        raise ValueError(f'Unknown encoding: {encoding}')

    def _check_pairs(self):
        if self.pairs is None:
            raise RuntimeError('Run kernel() first (or set pairs).')

    def _current(self):
        if self.h1 is None:
            return self.h1_in, self.h2_in
        return self.h1, self.h2

    def estimator(self, encoding='pair', noise_params=None, shots=None, seed=None):
        '''PauliEstimator of the Hamiltonian for the SPA circuit.'''
        return PauliEstimator(self.circuit(encoding), self.hamiltonian(encoding),
                              noise_params=noise_params, shots=shots,
                              seed=self.seed if seed is None else seed,
                              zne_factors=self.zne_factors)

    def energy(self, theta=None, encoding='pair', noise_params=None, mode='raw', shots=None):
        '''Energy of the SPA state at fixed angles (default: the optimised ones),
        in the current orbitals, on an ideal (noise_params=None) or noisy device.'''
        theta = self.theta if theta is None else theta
        if theta is None:
            raise RuntimeError('Run kernel() first or pass theta.')
        est = self.estimator(encoding, noise_params, shots)
        return est.energy(theta, mode if noise_params is not None else 'raw')

    def vqe(self, encoding='pair', noise_params=None, mode='raw', shots=None, theta0=None):
        '''Re-optimise the angles in the current orbitals.  Returns (energy, theta).'''
        theta0 = self.theta if theta0 is None else theta0
        if theta0 is None:
            theta0 = np.zeros(len(self.pairs))
        est = self.estimator(encoding, noise_params, shots)
        m = mode if noise_params is not None else 'raw'
        res = _minimize(lambda t: est.energy(t, m), [theta0], stochastic=shots is not None)
        return float(res.fun), res.x

    def doci(self):
        '''Exact pair-space (seniority-zero) energy in the current orbitals.'''
        h1, h2 = self._current()
        return pair.doci_energy(h1, h2, self.e_core, self.npair)

    def e_exact(self):
        '''Exact (FCI) energy of the active-space Hamiltonian (orbital invariant).'''
        e = fci.direct_spin1.kernel(self.h1_in, self.h2_in, self.norb, self.nelec)[0]
        return float(e + self.e_core)
