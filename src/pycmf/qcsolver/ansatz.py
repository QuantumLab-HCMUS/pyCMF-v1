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
Parameterised quantum circuits for VQE.

The hardware-efficient ansatz (HEA) uses particle-conserving two-qubit
gates (the "A gate" of Anselmetti et al., New J. Phys. 23, 113010, 2021)
to stay within the correct number-symmetry sector.

The A gate is a real Givens rotation in the single-excitation subspace::

    A(t) = [[1,  0,       0,     0],
             [0,  cos t,  sin t,  0],
             [0,  sin t, -cos t,  0],
             [0,  0,       0,     1]]

decomposed into 3 CNOTs + single-qubit rotations.  The fixed A(0) used as a
bridge in :func:`hea_circuit` needs a single CNOT.
'''

import numpy as np

try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
except ImportError as _err:
    raise ImportError(
        'qcsolver.ansatz requires qiskit.  Install it with:\n'
        '  pip install qiskit') from _err


def a_matrix(theta, phi=0.0):
    '''Unitary matrix of the A gate in the basis |q1 q2> (q1 most significant).

    ``add_a_gate(qc, theta, phi, q1, q2)`` reproduces this matrix exactly
    (no global phase); Qiskit's ``Operator`` lists it with the qubit order
    reversed (little-endian).
    '''
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [1, 0, 0, 0],
        [0, c, np.exp(1j * phi) * s, 0],
        [0, np.exp(-1j * phi) * s, -c, 0],
        [0, 0, 0, 1],
    ])


def add_a_gate(qc, theta, phi, q1, q2):
    '''Append the A(t, p) gate to circuit *qc* on qubits (*q1*, *q2*).

    Decomposition: 3 CNOTs + single-qubit gates.
    '''
    qc.cx(q2, q1)
    qc.rz(-(phi + np.pi), q2)
    qc.ry(-(theta + np.pi / 2), q2)
    qc.cx(q1, q2)
    qc.ry(theta + np.pi / 2, q2)
    qc.rz(phi + np.pi, q2)
    qc.cx(q2, q1)


def add_a_zero(qc, q1, q2):
    '''A(0, 0) gate with a single CNOT (the "bridge").'''
    qc.rz(np.pi, q1)
    qc.h(q2)
    qc.cx(q1, q2)
    qc.h(q2)
    qc.global_phase += np.pi / 2


def hea_brick(nqubits, ref_bits, nlayers=2, label='theta'):
    '''Brick-layer HEA with alternating even/odd parameterised A-gate layers.

    Unlike :func:`hea_circuit`, every A gate is parameterised (no fixed
    ``A(0)`` bridges).  The topology alternates between even-index pairs
    ``(0,1), (2,3), ...`` and odd-index pairs ``(1,2), (3,4), ...``.

    This topology works well for 8+ qubits where the original HEA
    topology with fixed bridges gets stuck at a local minimum.

    Parameters
    ----------
    nqubits : int
        Number of qubits (must be >= 2).
    ref_bits : list of int
        Reference-state bit pattern.
    nlayers : int
        Number of brick layers.
    label : str
        Name prefix for the circuit parameters.

    Returns
    -------
    qc : QuantumCircuit
        Parameterised circuit.
    '''
    if nqubits < 2:
        raise ValueError('Brick-layer HEA requires at least 2 qubits')
    if len(ref_bits) != nqubits:
        raise ValueError(f'ref_bits length {len(ref_bits)} != nqubits {nqubits}')

    n_even = nqubits // 2           # pairs (0,1), (2,3), ...
    n_odd = (nqubits - 1) // 2      # pairs (1,2), (3,4), ...
    nparams = nlayers * (n_even + n_odd)
    theta = ParameterVector(label, nparams)

    qc = QuantumCircuit(nqubits)
    for q, b in enumerate(ref_bits):
        if b:
            qc.x(q)

    p = 0
    for _ in range(nlayers):
        # Even layer: (0,1), (2,3), ...
        for i in range(0, nqubits - 1, 2):
            add_a_gate(qc, theta[p], 0.0, i, i + 1)
            p += 1
        # Odd layer: (1,2), (3,4), ...
        for i in range(1, nqubits - 1, 2):
            add_a_gate(qc, theta[p], 0.0, i, i + 1)
            p += 1

    return qc


def hea_circuit(nqubits, ref_bits, nlayers=2, label='theta'):
    '''Hardware-efficient ansatz with A-gate layers.

    For 4 qubits and 2 layers this produces the "Fig. 3" circuit of the
    H2 benchmark: two layers of A gates on (0,1) and (2,3), each followed
    by an A(0) bridge on (1,2): 14 CNOTs and 4 parameters.

    Parameters
    ----------
    nqubits : int
        Number of qubits (must be even, >= 4).
    ref_bits : list of int
        Reference-state bit pattern.
    nlayers : int
        Number of A-gate layers.
    label : str
        Name prefix for the circuit parameters.

    Returns
    -------
    qc : QuantumCircuit
        Parameterised circuit.
    '''
    if nqubits < 4 or nqubits % 2 != 0:
        raise ValueError('HEA requires an even number of qubits >= 4')
    if len(ref_bits) != nqubits:
        raise ValueError(f'ref_bits length {len(ref_bits)} != nqubits {nqubits}')

    # Number of A gates per layer: pairs (0,1), (2,3), ...
    npairs = nqubits // 2
    nparams = npairs * nlayers
    theta = ParameterVector(label, nparams)

    qc = QuantumCircuit(nqubits)

    # Prepare reference state
    for q, b in enumerate(ref_bits):
        if b:
            qc.x(q)

    # Layered structure
    pidx = 0
    for layer in range(nlayers):
        # A gates on each pair
        for pair in range(npairs):
            q1, q2 = 2 * pair, 2 * pair + 1
            add_a_gate(qc, theta[pidx], 0.0, q1, q2)
            pidx += 1
        # Bridge gates between pairs (odd bonds: 1-2, 3-4, ...)
        for pair in range(npairs - 1):
            q1, q2 = 2 * pair + 1, 2 * pair + 2
            add_a_zero(qc, q1, q2)

    return qc
