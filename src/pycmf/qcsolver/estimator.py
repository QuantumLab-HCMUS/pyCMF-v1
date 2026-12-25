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
Energy estimators for VQE: ideal, noisy, and noise-mitigated.

ideal_energy
    Exact statevector expectation value.
NoisyEstimator
    Density-matrix simulation with grouped Pauli measurement, plus
    analytic or calibrated readout-error correction.
TrexZneEstimator
    Shot-based simulation with T-REx (twirled readout) and ZNE
    (zero-noise extrapolation via gate folding); needs qiskit-ibm-runtime.
'''

import warnings
import numpy as np

try:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from qiskit_aer import AerSimulator
except ImportError as _err:
    raise ImportError(
        'qcsolver.estimator requires qiskit and qiskit-aer.') from _err

from pycmf.qcsolver.noise import build_noise_model, noise_parameters, readout_matrix


def ideal_energy(qc, H, x):
    '''Exact expectation value <psi(x)|H|psi(x)> via statevector.'''
    return float(Statevector(qc.assign_parameters(x)).expectation_value(H).real)


def _popcount(n):
    return bin(n).count('1')  # int.bit_count needs Python >= 3.10


class NoisyEstimator:
    '''Density-matrix estimator with qubit-wise-commuting Pauli grouping.

    Parameters
    ----------
    qc : QuantumCircuit
        Parameterised ansatz.
    H : SparsePauliOp
        Qubit Hamiltonian.
    noise_params : dict
        Noise model parameters (see :mod:`pycmf.qcsolver.noise`); keys not
        given take their :data:`~pycmf.qcsolver.noise.DEFAULT_NOISE` values,
        for the simulated noise and for the readout correction alike.
    shots : int or None
        Number of measurement shots.  ``None`` for exact density-matrix
        probabilities (infinite shots).
    seed : int
        Random seed for the simulator.
    '''

    def __init__(self, qc, H, noise_params, shots=None, seed=7):
        self.qc = qc
        self.H = H
        self.n = qc.num_qubits
        self.shots = shots
        self.rng = np.random.default_rng(seed)
        nz = noise_parameters(noise_params)
        self.sim = AerSimulator(
            method='density_matrix',
            noise_model=build_noise_model(nz),
            max_parallel_threads=1,
        )
        self.M = readout_matrix(self.n, nz['p_meas_1_given_0'], nz['p_meas_0_given_1'])
        self.T = None

        self.groups = H.group_commuting(qubit_wise=True)
        self.circs = [self._meas_circuit(g) for g in self.groups]
        self.weights = [
            np.real(g.coeffs) @ self._parity_table(g) for g in self.groups
        ]
        self._effective_weights = {'raw': self.weights}

    def _finish(self, qc, shots):
        if shots is None:
            qc.save_probabilities()
        else:
            qc.measure_all()
        return qc

    def _meas_circuit(self, group):
        basis = ['Z'] * self.n
        for p in group.paulis:
            for q in range(self.n):
                if p.x[q]:
                    basis[q] = 'Y' if p.z[q] else 'X'
        qc = self.qc.copy()
        for q, b in enumerate(basis):
            if b == 'Y':
                qc.sdg(q)
            if b in ('X', 'Y'):
                qc.h(q)
        return self._finish(qc, self.shots)

    def _parity_table(self, group):
        rows = []
        for p in group.paulis:
            mask = sum(1 << q for q in range(self.n) if p.x[q] or p.z[q])
            rows.append([
                1 - 2 * (_popcount(j & mask) % 2)
                for j in range(2 ** self.n)
            ])
        return np.asarray(rows)

    def _distributions(self, circuits, shots):
        result = self.sim.run(
            circuits, shots=shots or 1,
            seed_simulator=int(self.rng.integers(1, 2**31)),
        ).result()
        if not result.success:
            raise RuntimeError(f'Aer failed: {result.status}')
        out = []
        for k in range(len(circuits)):
            if shots is None:
                # saved probabilities carry no readout error: apply it here
                prob = self.M @ np.asarray(result.data(k)['probabilities'])
            else:
                counts = result.get_counts(k)
                prob = np.zeros(2 ** self.n)
                total = sum(counts.values())
                for bits, count in counts.items():
                    prob[int(bits.replace(' ', ''), 2)] = count / total
            out.append(prob)
        return out

    def calibration_matrix(self):
        '''Compute or return the cached calibration matrix T.'''
        if self.T is None:
            circs = []
            for j in range(2 ** self.n):
                c = QuantumCircuit(self.n)
                for q in range(self.n):
                    if (j >> q) & 1:
                        c.x(q)
                circs.append(self._finish(c, self.shots))
            self.T = np.asarray(self._distributions(circs, self.shots)).T
        return self.T

    def _weights_for(self, mode):
        if mode not in ('raw', 'readout', 'calibrated'):
            raise ValueError(f'Unknown correction mode: {mode}')
        if mode not in self._effective_weights:
            matrix = self.M if mode == 'readout' else self.calibration_matrix()
            cond = np.linalg.cond(matrix)
            if not np.isfinite(cond) or cond > 1e8:
                raise RuntimeError(
                    f'Ill-conditioned {mode} matrix: cond={cond:.3g}')
            if cond > 100:
                warnings.warn(
                    f'{mode} correction amplifies statistical errors: cond={cond:.3g}')
            self._effective_weights[mode] = [
                np.linalg.solve(matrix.T, w) for w in self.weights
            ]
        return self._effective_weights[mode]

    def evaluate(self, x, modes=('raw', 'readout')):
        '''Compute energy for parameter vector *x* under each correction mode.

        Returns a dict ``{mode: energy}``.
        '''
        weights = {mode: self._weights_for(mode) for mode in modes}
        probs = self._distributions(
            [c.assign_parameters(x) for c in self.circs], self.shots)
        return {
            mode: float(sum(w @ p for w, p in zip(ws, probs)))
            for mode, ws in weights.items()
        }

    def energy(self, x, mode='raw'):
        '''Single-mode energy evaluation.'''
        return self.evaluate(x, (mode,))[mode]

    def state_diagnostics(self, x, sector_indices=None):
        '''Noise diagnostics from the pre-measurement density matrix.

        Returns dict with ``e_state`` (noisy energy), ``p_sector``
        (probability in the target sector), and ``e_projected``
        (sector-projected energy).
        '''
        c = self.qc.assign_parameters(x)
        c.save_density_matrix()
        result = self.sim.run(c, shots=1).result()
        if not result.success:
            raise RuntimeError(f'Aer failed: {result.status}')
        rho = np.asarray(result.data(0)['density_matrix'])
        H = self.H.to_matrix()
        if sector_indices is not None:
            block = rho[np.ix_(sector_indices, sector_indices)]
            weight = float(np.trace(block).real)
            e_proj = (float(np.trace(
                H[np.ix_(sector_indices, sector_indices)] @ block).real / weight)
                if weight > 1e-12 else None)
        else:
            weight = None
            e_proj = None
        return dict(
            e_state=float(np.trace(H @ rho).real),
            p_sector=weight,
            e_projected=e_proj,
        )


class TrexZneEstimator:
    '''Shot-based estimator with T-REx readout mitigation and ZNE.

    Parameters
    ----------
    qc : QuantumCircuit
        Parameterised ansatz.
    H : SparsePauliOp
        Qubit Hamiltonian.
    noise_params : dict
        Noise parameters.
    shots : int
        Shots per circuit execution.
    repeats : int
        Independent repetitions for error bars (must be >= 2).
    seed : int
        Random seed.
    noise_factors : tuple of int
        ZNE noise amplification factors.
    extrapolator : str
        ZNE extrapolation method.
    '''

    def __init__(self, qc, H, noise_params, shots=20000, repeats=5,
                 seed=42, noise_factors=(1, 3, 5),
                 extrapolator='polynomial_degree_2'):
        if repeats < 2:
            raise ValueError('repeats must be >= 2 to estimate a standard error')
        self.shots = shots
        self.repeats = repeats
        self.noise_factors = noise_factors
        self.extrapolator = extrapolator
        self.rng = np.random.default_rng(seed)

        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

        self.backend = AerSimulator(
            method='density_matrix',
            noise_model=build_noise_model(noise_params),
            max_parallel_threads=1,
        )
        self.pm = generate_preset_pass_manager(
            backend=self.backend, optimization_level=0)
        self.qc = qc
        self.H = H

    def _once(self, isa, obs):
        try:
            from qiskit_ibm_runtime.executor_estimator import Estimator
        except ImportError as err:
            raise ImportError('TrexZneEstimator requires qiskit-ibm-runtime '
                              '(with executor_estimator).') from err
        est = Estimator(mode=self.backend)
        est.options.default_shots = self.shots
        est.options.simulator.seed_simulator = int(self.rng.integers(1, 2**31))
        est.options.resilience_level = 1
        est.options.resilience.zne_mitigation = True
        z = est.options.resilience.zne
        z.amplifier = 'gate_folding'
        z.noise_factors = self.noise_factors
        z.extrapolator = self.extrapolator
        return float(est.run([(isa, obs)]).result()[0].data.evs)

    def evaluate(self, x):
        '''Evaluate energy with TREX + ZNE.

        Returns (mean, standard_error).
        '''
        isa = self.pm.run(self.qc.assign_parameters(x))
        obs = self.H.apply_layout(isa.layout)
        vals = np.array([self._once(isa, obs) for _ in range(self.repeats)])
        return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(vals)))


def fold_cx(qc, factor):
    '''Copy of *qc* with every CNOT replaced by ``factor`` CNOTs (odd factor):
    the circuit is unchanged without noise, the CNOT noise is amplified.'''
    if factor < 1 or factor % 2 != 1:
        raise ValueError('ZNE fold factors must be odd positive integers')
    out = qc.copy_empty_like()
    for inst in qc.data:
        out.append(inst.operation, inst.qubits, inst.clbits)
        if inst.operation.name == 'cx':
            for _ in range(factor - 1):
                out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def _qwc_groups(paulis):
    '''Qubit-wise commuting groups: list of (basis, indices); basis[q] is 'X', 'Y',
    'Z' or None.  Identity strings are left out (their expectation value is 1).'''
    from qiskit.quantum_info import SparsePauliOp
    labels = paulis.to_labels()
    pos = {}
    for k, lab in enumerate(labels):
        pos.setdefault(lab, []).append(k)
    keep = [k for k, p in enumerate(paulis) if p.x.any() or p.z.any()]
    if not keep:
        return []
    uniq = list(dict.fromkeys(labels[k] for k in keep))
    groups = []
    for g in SparsePauliOp(uniq).group_commuting(qubit_wise=True):
        basis = [None] * paulis.num_qubits
        idx = []
        for p, lab in zip(g.paulis, g.paulis.to_labels()):
            for q in range(paulis.num_qubits):
                if p.x[q] or p.z[q]:
                    basis[q] = ('Y' if p.z[q] else 'X') if p.x[q] else 'Z'
            idx += pos[lab]
        groups.append((basis, idx))
    return groups


class PauliEstimator:
    '''Expectation values of a fixed list of Pauli strings for a parameterised
    circuit: exact (statevector) or noisy (density matrix with the noise model of
    :mod:`pycmf.qcsolver.noise`), qubit-wise commuting measurement groups.

    Parameters
    ----------
    qc : QuantumCircuit
        Parameterised state preparation (gates x, ry, rz, h, sdg, cx receive noise).
    observables : SparsePauliOp
        Pauli strings to evaluate (coefficients are used by :meth:`energy`).
    noise_params : dict or None
        None for an ideal device; otherwise overrides of
        :data:`~pycmf.qcsolver.noise.DEFAULT_NOISE` (``{}`` = default noise).
    shots : int or None
        None for exact probabilities; otherwise multinomial sampling per group.
    seed : int
        Seed for the shot sampling.
    zne_factors : tuple of odd int
        CNOT fold factors for zero-noise extrapolation.
    zne_degree : int or None
        Degree of the polynomial fit in the fold factor (default: Richardson,
        ``len(zne_factors) - 1``).

    Modes: ``'raw'`` (no correction), ``'readout'`` (inverse of the readout
    matrix of the noise model), ``'zne'`` (readout correction and CNOT-folding
    extrapolation to zero noise).
    '''

    def __init__(self, qc, observables, noise_params=None, shots=None, seed=7,
                 zne_factors=(1, 3, 5), zne_degree=None):
        self.qc = qc
        self.n = qc.num_qubits
        self.observables = observables
        self.paulis = observables.paulis
        self.coeffs = np.real(np.asarray(observables.coeffs))
        self.noisy = noise_params is not None
        self.shots = shots
        self.rng = np.random.default_rng(seed)
        self.zne_factors = tuple(zne_factors)
        self.zne_degree = len(self.zne_factors) - 1 if zne_degree is None else zne_degree
        if self.zne_degree >= len(self.zne_factors):
            raise ValueError('zne_degree must be smaller than the number of fold factors')
        self.groups = _qwc_groups(self.paulis)
        self.identity = np.array([not (p.x.any() or p.z.any()) for p in self.paulis])
        # parity masks over the measured bits
        self.masks = [np.array([sum(1 << q for q in range(self.n)
                                    if self.paulis[k].x[q] or self.paulis[k].z[q])
                                for k in idx]) for _, idx in self.groups]
        states = np.arange(2 ** self.n)
        self.signs = [np.array([1 - 2 * (np.array([_popcount(j & m) for j in states]) % 2)
                                for m in masks]) for masks in self.masks]
        if self.noisy:
            nz = noise_parameters(noise_params)
            self.noise_params = nz
            self.sim = AerSimulator(method='density_matrix',
                                    noise_model=build_noise_model(nz),
                                    max_parallel_threads=1)
            p10, p01 = nz['p_meas_1_given_0'], nz['p_meas_0_given_1']
            self.M = readout_matrix(self.n, p10, p01)
            single = np.array([[1 - p10, p01], [p10, 1 - p01]])
            if abs(np.linalg.det(single)) < 1e-8:
                self.Minv = None
            else:
                inv = np.linalg.inv(single)
                self.Minv = np.array([[1.0]])
                for _ in range(self.n):
                    self.Minv = np.kron(inv, self.Minv)
        self._circuits = {}
        self.ncircuits = 0   # circuit executions so far (one per basis and fold factor)

    def _measurement_circuits(self, factor):
        if factor not in self._circuits:
            base = fold_cx(self.qc, factor) if factor != 1 else self.qc
            circs = []
            for basis, _ in self.groups:
                c = base.copy()
                for q, b in enumerate(basis):
                    if b == 'Y':
                        c.sdg(q)
                    if b in ('X', 'Y'):
                        c.h(q)
                if self.noisy:
                    c.save_probabilities()
                circs.append(c)
            self._circuits[factor] = circs
        return self._circuits[factor]

    def _probabilities(self, x, factor):
        circs = [c.assign_parameters(x) for c in self._measurement_circuits(factor)]
        self.ncircuits += len(circs)
        if self.noisy:
            result = self.sim.run(circs, shots=1).result()
            if not result.success:
                raise RuntimeError(f'Aer failed: {result.status}')
            probs = [self.M @ np.asarray(result.data(k)['probabilities'])
                     for k in range(len(circs))]
        else:
            probs = [Statevector(c).probabilities() for c in circs]
        if self.shots is not None:
            out = []
            for p in probs:
                p = np.clip(p, 0, None)
                out.append(self.rng.multinomial(self.shots, p / p.sum()) / self.shots)
            probs = out
        return probs

    def _expect_once(self, x, factor, correct):
        vals = np.ones(len(self.paulis))
        for g, p in enumerate(self._probabilities(x, factor)):
            if correct:
                if self.Minv is None:
                    raise RuntimeError('Readout matrix is singular')
                p = self.Minv @ p
            vals[self.groups[g][1]] = self.signs[g] @ p
        return vals

    def expectations(self, x, mode='raw'):
        '''Expectation values of all observables (identity strings give 1).'''
        if mode not in ('raw', 'readout', 'zne'):
            raise ValueError(f'Unknown mode: {mode}')
        if not self.noisy or mode == 'raw':
            return self._expect_once(x, 1, False)
        if mode == 'readout':
            return self._expect_once(x, 1, True)
        vals = np.array([self._expect_once(x, f, True) for f in self.zne_factors])
        coef = np.polyfit(np.asarray(self.zne_factors, dtype=float), vals, self.zne_degree)
        return coef[-1]

    def energy(self, x, mode='raw'):
        '''sum_k c_k <P_k> with the coefficients of *observables*.'''
        return float(self.coeffs @ self.expectations(x, mode))
