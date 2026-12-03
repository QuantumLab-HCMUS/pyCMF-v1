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
Variational Quantum Eigensolver (VQE) driver.

Ties together the qubit mapping, ansatz and estimator modules to solve an
active-space Hamiltonian produced by OBDF (restricted reference).  Can also
accept raw (h1, h2, e_core) integrals directly.

Usage with OBDF::

    >>> ham = pycmf.OBDF(mp, ncas=2, nelecas=2)
    >>> ham.build()
    >>> from pycmf.qcsolver import VQE
    >>> vqe = VQE(ham)
    >>> e_tot = vqe.kernel()

Usage with CASCI-guided mapping::

    >>> from pycmf.qcsolver import VQE, casci_guided_mapping
    >>> opt_order, info = casci_guided_mapping(obdf=ham)
    >>> vqe = VQE(ham, qubit_order=opt_order, ansatz='brick', nlayers=2)
    >>> e_tot = vqe.kernel()

or ``VQE(ham, qubit_order='casci')``.

Standalone usage::

    >>> vqe = VQE.from_integrals(h1, h2, e_core, nelec=(1,1))
    >>> e_tot = vqe.kernel()

The A gates conserve the particle number but not S_z when they act on an
alpha and a beta qubit (e.g. the default ordering puts 0a next to 0b).  The
variational minimum is then the lowest state of the N-electron space; it
lies below the target (nalpha, nbeta) sector only when a state with
S < |S_z| is lower in energy, which :meth:`VQE.kernel` reports.
'''

import warnings
import numpy as np
from scipy.optimize import minimize

from pycmf.qcsolver.mapping import (
    qubit_hamiltonian, default_qubit_order, reference_state, sector_indices,
    casci_guided_mapping, obdf_integrals, _as_nelec,
)
from pycmf.qcsolver.ansatz import hea_circuit, hea_brick
from pycmf.qcsolver.estimator import ideal_energy, NoisyEstimator, TrexZneEstimator


class VQE:
    '''Variational Quantum Eigensolver for downfolded active-space Hamiltonians.

    Parameters
    ----------
    obdf : OBDF, optional
        An OBDF object (restricted reference).  Alternatively use
        :meth:`from_integrals`.
    noise_params : dict or None
        If ``None``, use the ideal (statevector) estimator.
        If a dict, run a noisy simulation with these parameters.
    mitigation : str
        ``'readout'`` for analytic readout correction (default with noise),
        ``'trex_zne'`` for TREX + ZNE shot-based mitigation,
        ``'raw'`` for no mitigation.
    optimizer : str
        Scipy optimizer method for the ideal/noisy energy.
    shots : int
        Shots for TREX+ZNE estimator.
    repeats : int
        Independent repetitions for TREX+ZNE error bars.
    nstarts : int
        Number of random starting points for the optimiser.
    seed : int
        Random seed.
    nlayers : int
        Number of HEA layers.
    qubit_order : list of (int, str), 'casci' or None
        Custom qubit ordering (e.g. from casci_guided_mapping); ``'casci'``
        runs :func:`casci_guided_mapping`; None uses the default ordering.
    ansatz : str
        ``'brick'`` for brick-layer HEA (recommended for 8+ qubits),
        ``'paired'`` for the original paired HEA topology.

    Saved results
    -------------
    e_tot : float
        Total energy (best VQE energy).
    e_cas : float
        Active-space energy from VQE.
    e_exact : float
        Lowest eigenvalue of the qubit Hamiltonian in the target sector
        (equals CASCI with the same integrals).
    theta : ndarray
        Optimal circuit parameters.
    e_ideal : float or None
        Ideal VQE energy (if noise_params is not None, also computes ideal).
    e_noisy : float or None
        Noisy VQE energy (with mitigation).
    e_noisy_sem : float or None
        Standard error (TREX+ZNE only).
    circuit : QuantumCircuit
        The ansatz circuit.
    qubit_H : SparsePauliOp
        The qubit Hamiltonian.
    '''

    def __init__(self, obdf=None, noise_params=None, mitigation='readout',
                 optimizer='BFGS', shots=20000, repeats=5,
                 nstarts=4, seed=7, nlayers=2,
                 qubit_order=None, ansatz='brick'):
        if mitigation not in ('readout', 'trex_zne', 'raw'):
            raise ValueError(f'Unknown mitigation: {mitigation}')
        if ansatz not in ('brick', 'paired'):
            raise ValueError(f'Unknown ansatz: {ansatz}')
        self.obdf = obdf
        self.noise_params = noise_params
        self.mitigation = mitigation
        self.optimizer = optimizer
        self.shots = shots
        self.repeats = repeats
        self.nstarts = nstarts
        self.seed = seed
        self.nlayers = nlayers
        self.qubit_order = qubit_order
        self.ansatz = ansatz

        # To be set by from_integrals or extracted from obdf
        self._h1 = None
        self._h2 = None
        self._e_core = None
        self._nelec = None

        # Results
        self.e_tot = None
        self.e_cas = None
        self.e_exact = None
        self.theta = None
        self.e_ideal = None
        self.e_noisy = None
        self.e_noisy_sem = None
        self.circuit = None
        self.qubit_H = None

    @classmethod
    def from_integrals(cls, h1, h2, e_core, nelec, **kwargs):
        '''Create a VQE solver from raw integrals.

        Parameters
        ----------
        h1 : ndarray (norb, norb)
            One-electron integrals.
        h2 : ndarray (norb, norb, norb, norb)
            Two-electron integrals (chemists' notation).
        e_core : float
            Core energy (nuclear repulsion + frozen-core contribution).
        nelec : (int, int) or int
            (nalpha, nbeta); an int is split with nalpha >= nbeta.
        **kwargs
            Passed to :class:`VQE`.
        '''
        obj = cls(**kwargs)
        obj._h1 = np.asarray(h1)
        obj._h2 = np.asarray(h2)
        obj._e_core = float(e_core)
        obj._nelec = _as_nelec(nelec)
        return obj

    def _extract_integrals(self):
        '''Get integrals from OBDF or stored values.'''
        if self._h1 is not None:
            return self._h1, self._h2, self._e_core, self._nelec
        if self.obdf is None:
            raise RuntimeError('No OBDF object or integrals provided.')
        return obdf_integrals(self.obdf)

    @staticmethod
    def _optimize(f, starts, method='BFGS'):
        '''Multi-start optimisation with polish step.'''
        opts = ({'maxiter': 1000, 'gtol': 1e-7} if method == 'BFGS'
                else {'maxiter': 1200, 'rhobeg': 0.3, 'tol': 1e-7})
        best = None
        for x0 in starts:
            x0 = np.asarray(x0, float)
            res = minimize(f, x0, method=method, options=opts)
            if best is None or res.fun < best.fun:
                best = res
        # Polish with Powell
        polish = minimize(f, best.x, method='Powell',
                          options={'xtol': 1e-7, 'ftol': 1e-10,
                                   'maxiter': 300, 'maxfev': 5000})
        if polish.fun < best.fun:
            best = polish
        if not best.success:
            warnings.warn(f'VQE optimizer not fully converged: {best.message}')
        return best

    def kernel(self):
        '''Run the VQE calculation.

        Returns the total energy.
        '''
        h1, h2, e_core, nelec = self._extract_integrals()
        norb = h1.shape[0]

        # Qubit ordering: CASCI-guided, user-supplied, or default
        if isinstance(self.qubit_order, str):
            if self.qubit_order != 'casci':
                raise ValueError(f'Unknown qubit_order: {self.qubit_order}')
            qubit_order, _ = casci_guided_mapping(
                h1=h1, h2=h2, e_core=e_core, nelec=nelec, verbose=False)
        elif self.qubit_order is not None:
            qubit_order = [tuple(o) for o in self.qubit_order]
        else:
            qubit_order = default_qubit_order(norb)
        nqubits = len(qubit_order)

        # Build qubit Hamiltonian
        H, nq = qubit_hamiltonian(h1, h2, e_core, qubit_order)
        self.qubit_H = H

        # Build ansatz
        ref_bits = reference_state(nelec, qubit_order)
        if self.ansatz == 'brick':
            qc = hea_brick(nqubits, ref_bits, nlayers=self.nlayers)
        else:
            qc = hea_circuit(nqubits, ref_bits, nlayers=self.nlayers)
        self.circuit = qc

        # Verify mapping: exact sector diagonalisation should match CASCI
        sec = sector_indices(nqubits, nelec, qubit_order)
        H_mat = H.to_matrix()
        e_exact = float(np.linalg.eigvalsh(H_mat[np.ix_(sec, sec)])[0])
        self.e_exact = e_exact

        rng = np.random.default_rng(self.seed)
        starts = [rng.uniform(-np.pi, np.pi, qc.num_parameters)
                  for _ in range(self.nstarts)]

        # Ideal VQE
        def f_ideal(x):
            return ideal_energy(qc, H, x)
        res_ideal = self._optimize(f_ideal, starts, self.optimizer)
        self.e_ideal = float(res_ideal.fun)

        if res_ideal.fun < e_exact - 1e-6:
            warnings.warn(
                f'Ideal VQE lies {e_exact - res_ideal.fun:.3e} Ha below the '
                f'{nelec} sector minimum: the A gates between alpha and beta '
                'qubits do not conserve S_z, and a state with a different S_z '
                'is lower in energy.')
        elif res_ideal.fun - e_exact > 1e-5:
            warnings.warn(
                f'Ideal VQE misses exact sector eigenvalue by '
                f'{res_ideal.fun - e_exact:.3e} Ha.  '
                f'The ansatz may not be expressive enough.')

        if self.noise_params is None:
            # Pure ideal run
            self.theta = np.asarray(res_ideal.x)
            self.e_cas = self.e_ideal - e_core
            self.e_tot = self.e_ideal
            return self.e_tot

        # Noisy VQE
        if self.mitigation == 'trex_zne':
            noisy_est = TrexZneEstimator(
                qc, H, self.noise_params, shots=self.shots,
                repeats=self.repeats, seed=self.seed)
            # Evaluated at the ideal optimum (no noisy optimisation)
            mean, sem = noisy_est.evaluate(res_ideal.x)
            self.e_noisy = mean
            self.e_noisy_sem = sem
            self.theta = np.asarray(res_ideal.x)
        else:
            noisy_est = NoisyEstimator(qc, H, self.noise_params, seed=self.seed)

            def f_noisy(x):
                return noisy_est.energy(x, self.mitigation)
            # Optimise on the noisy surface with ideal optimum as seed
            noisy_starts = [res_ideal.x] + [
                rng.uniform(-np.pi, np.pi, qc.num_parameters)
                for _ in range(2)
            ]
            res_noisy = self._optimize(f_noisy, noisy_starts, 'BFGS')
            self.e_noisy = float(res_noisy.fun)
            self.theta = np.asarray(res_noisy.x)

        self.e_tot = self.e_noisy
        self.e_cas = self.e_tot - e_core
        return self.e_tot

    def summary(self):
        '''Return a summary dict of the VQE results.'''
        return dict(
            e_ideal=self.e_ideal,
            e_exact=self.e_exact,
            e_noisy=self.e_noisy,
            e_noisy_sem=self.e_noisy_sem,
            e_tot=self.e_tot,
            mitigation=self.mitigation,
            nparams=self.circuit.num_parameters if self.circuit else None,
            ncx=self.circuit.count_ops().get('cx', 0) if self.circuit else None,
        )
