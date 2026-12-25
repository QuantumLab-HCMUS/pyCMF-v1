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
Noise model builder for quantum-circuit simulations.

Builds a Qiskit Aer ``NoiseModel`` from physically motivated parameters:
depolarising errors, thermal relaxation (T1/T2), and readout bit-flip.

Default noise parameters approximate a superconducting-qubit device circa 2024.
'''

import numpy as np

try:
    from qiskit_aer.noise import (
        NoiseModel, QuantumError, depolarizing_error,
        thermal_relaxation_error, ReadoutError,
    )
    from qiskit.quantum_info import SuperOp
except ImportError as _err:
    raise ImportError(
        'qcsolver.noise requires qiskit-aer.  Install it with:\n'
        '  pip install qiskit-aer') from _err


#: Default noise parameters (superconducting-qubit device).
DEFAULT_NOISE = dict(
    p_dep_1q=1e-3,
    p_dep_2q=1e-2,
    T1=100e-6,
    T2=80e-6,
    t_1q=50e-9,
    t_2q=300e-9,
    p_meas_1_given_0=0.02,
    p_meas_0_given_1=0.03,
    virtual_z=False,
)

#: Single-qubit gates that receive noise.
GATES_1Q = ['x', 'rz', 'ry', 'h', 'sdg']


def noise_parameters(noise_params=None):
    ''':data:`DEFAULT_NOISE` updated with *noise_params*.'''
    nz = dict(DEFAULT_NOISE)
    if noise_params is not None:
        unknown = set(noise_params) - set(DEFAULT_NOISE)
        if unknown:
            raise ValueError(f'Unknown noise parameters: {sorted(unknown)}')
        nz.update(noise_params)
    return nz


def build_noise_model(noise_params=None):
    '''Build a Qiskit Aer noise model.

    Parameters
    ----------
    noise_params : dict, optional
        Override any key in :data:`DEFAULT_NOISE`.

    Returns
    -------
    NoiseModel
    '''
    nz = noise_parameters(noise_params)

    for key in ('p_dep_1q', 'p_dep_2q', 'p_meas_1_given_0', 'p_meas_0_given_1'):
        if not np.isfinite(nz[key]) or not 0 <= nz[key] <= 1:
            raise ValueError(f'{key} must be in [0, 1]')
    if any(not np.isfinite(nz[k]) or nz[k] < 0 for k in ('t_1q', 't_2q')):
        raise ValueError('Gate times must be finite and nonnegative')
    if nz['T1'] is not None:
        if nz['T2'] is None or not (0 < nz['T2'] <= 2 * nz['T1']):
            raise ValueError('Require 0 < T2 <= 2*T1, or T1=None to disable thermal noise')

    nm = NoiseModel()

    def gate_error(nq, p, duration):
        err = depolarizing_error(p, nq) if p > 0 else None
        if nz['T1'] is not None and duration > 0:
            tr = thermal_relaxation_error(nz['T1'], nz['T2'], duration)
            if nq == 2:
                tr = tr.expand(tr)
            err = tr if err is None else err.compose(tr)
        return None if err is None else QuantumError(SuperOp(err))

    e1 = gate_error(1, nz['p_dep_1q'], nz['t_1q'])
    e2 = gate_error(2, nz['p_dep_2q'], nz['t_2q'])

    oneq = [g for g in GATES_1Q
            if not (nz.get('virtual_z', False) and g in ('rz', 'sdg'))]
    if e1 is not None:
        nm.add_all_qubit_quantum_error(e1, oneq)
    if e2 is not None:
        nm.add_all_qubit_quantum_error(e2, ['cx'])

    p10, p01 = nz['p_meas_1_given_0'], nz['p_meas_0_given_1']
    if p10 or p01:
        nm.add_all_qubit_readout_error(
            ReadoutError([[1 - p10, p10], [p01, 1 - p01]]))
    return nm


def readout_matrix(nqubits, p10, p01):
    '''Analytic readout error matrix M for independent bit-flips.

    ``M[i, j]`` = Pr(measure bitstring *i* | true state is *j*), with qubit
    *q* at bit *q* of the index (Qiskit little-endian order).
    '''
    M = np.array([[1.0]])
    single = np.array([[1 - p10, p01], [p10, 1 - p01]])
    for _ in range(nqubits):
        M = np.kron(single, M)
    return M
