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
LUCJ circuits and bitstring sampling for SQD on an active-space Hamiltonian.

The state is HF -> LUCJ (one repetition, amplitudes from CCSD on the active
Hamiltonian itself, in its own orbital basis).  Qubits follow ffsim's
Jordan-Wigner order (0..norb-1 alpha, norb..2norb-1 beta), so a measured
bitstring is [beta | alpha] as qiskit-addon-sqd expects.

The device is a ladder: an alpha and a beta line with alpha-beta rungs on
every fourth orbital, the interaction pattern of LUCJ on heavy-hex
hardware (the rung ancillas of heavy-hex are omitted).  Noise follows
the simple model used in the OBDF-Guide studies: depolarising errors p1 on
one-qubit and p2 on two-qubit gates and a symmetric readout flip pr, all
multiplied by ``scale`` (scale 1: p1 = 1e-4, p2 = 5e-3, pr = 2e-2).
'''

import numpy

try:
    import ffsim
    from qiskit import QuantumCircuit, QuantumRegister
    from qiskit.primitives import BackendSamplerV2
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.transpiler import CouplingMap
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
except ImportError as _err:  # pragma: no cover
    raise ImportError('qcsolver.lucj requires ffsim, qiskit and qiskit-aer.  Install them with:\n'
                      '  pip install ffsim qiskit qiskit-aer') from _err

BASIS_GATES = ['cp', 'cx', 'rz', 'sx', 'p', 'x', 'swap']


def active_ccsd(h1, h2, nelec, conv_tol=1e-9, max_cycle=200):
    '''CCSD of the active Hamiltonian in its own (non-canonical) orbitals.
    Returns (t1, t2, e_corr, converged).'''
    from pyscf import ao2mo, cc, gto, scf
    norb = h1.shape[0]
    nocc = int(nelec[0])
    if nelec[0] != nelec[1]:
        raise NotImplementedError('closed-shell active spaces only')
    mol = gto.M(verbose=0)
    mol.nelectron = 2 * nocc
    mol.incore_anyway = True
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *args: numpy.asarray(h1)
    mf.get_ovlp = lambda *args: numpy.eye(norb)
    mf._eri = ao2mo.restore(8, numpy.asarray(h2), norb)
    mo_occ = numpy.zeros(norb)
    mo_occ[:nocc] = 2
    dm = numpy.diag(mo_occ)
    fock = mf.get_fock(dm=dm)
    mf.mo_coeff = numpy.eye(norb)
    mf.mo_occ = mo_occ
    mf.mo_energy = numpy.diag(fock).copy()
    mf.e_tot = mf.energy_tot(dm=dm)
    mf.converged = True
    mycc = cc.CCSD(mf)
    mycc.conv_tol = conv_tol
    mycc.max_cycle = max_cycle
    mycc.kernel()
    return mycc.t1, mycc.t2, mycc.e_corr, mycc.converged


def lucj_pairs(norb):
    '''Alpha-alpha pairs (p, p+1) and alpha-beta pairs (p, p) every fourth orbital.'''
    return [(p, p + 1) for p in range(norb - 1)], [(p, p) for p in range(0, norb, 4)]


def lucj_operator(t1, t2, norb, n_reps=1):
    return ffsim.UCJOpSpinBalanced.from_t_amplitudes(t2, t1=t1, n_reps=n_reps,
                                                      interaction_pairs=lucj_pairs(norb))


def lucj_circuit(ucj_op, norb, nelec):
    '''HF -> LUCJ, measured on all qubits.'''
    qubits = QuantumRegister(2 * norb, name='q')
    circ = QuantumCircuit(qubits)
    circ.append(ffsim.qiskit.PrepareHartreeFockJW(norb, tuple(nelec)), qubits)
    circ.append(ffsim.qiskit.UCJOpSpinBalancedJW(ucj_op), qubits)
    circ.measure_all()
    return circ


def ladder_backend(norb, seed=1234):
    '''Generic backend whose coupling map is the LUCJ ladder (2 norb qubits).'''
    edges = []
    for p in range(norb - 1):
        edges += [(p, p + 1), (norb + p, norb + p + 1)]
    edges += [(p, norb + p) for p in range(0, norb, 4)]
    edges += [(b, a) for a, b in edges]
    return GenericBackendV2(2 * norb, coupling_map=CouplingMap(edges), basis_gates=BASIS_GATES, seed=seed)


def transpile_lucj(circuit, norb, optimization_level=3, seed=1234):
    '''Compile to the ladder with the identity layout (no routing needed).'''
    backend = ladder_backend(norb, seed)
    pm = generate_preset_pass_manager(optimization_level=optimization_level, backend=backend,
                                      initial_layout=list(range(2 * norb)), seed_transpiler=seed)
    pm.pre_init = ffsim.qiskit.PRE_INIT
    return pm.run(circuit)


def two_qubit_count(circuit):
    return sum(1 for ins in circuit.data if len(ins.qubits) == 2)


def noise_model(scale=1.0):
    '''Depolarising (p1, p2) and readout (pr) noise; scale 1: 1e-4, 5e-3, 2e-2.'''
    nm = NoiseModel()
    p1 = min(1e-4 * scale, 1.0)
    p2 = min(5e-3 * scale, 1.0)
    pr = min(2e-2 * scale, 0.5)
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ['rz', 'sx', 'x', 'p'])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cp', 'cx', 'swap'])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - pr, pr], [pr, 1 - pr]]))
    return nm


def sample_aer(isa_circuit, shots, noise_scale=0.0, seed=None, method='statevector', threads=0):
    '''Sample with Qiskit Aer; returns a qiskit BitArray ([beta | alpha] rows).'''
    opts = dict(method=method, seed_simulator=seed, max_parallel_threads=threads)
    if noise_scale > 0:
        opts['noise_model'] = noise_model(noise_scale)
    sim = AerSimulator(**opts)
    job = BackendSamplerV2(backend=sim).run([isa_circuit], shots=shots)
    return job.result()[0].data.meas


def sample_ffsim(ucj_op, norb, nelec, shots, seed=None):
    '''Exact noiseless samples of HF -> LUCJ from the ffsim state vector.'''
    from qiskit.primitives import BitArray
    vec = ffsim.apply_unitary(ffsim.hartree_fock_state(norb, tuple(nelec)), ucj_op, norb=norb,
                              nelec=tuple(nelec))
    bits = ffsim.sample_state_vector(vec, norb=norb, nelec=tuple(nelec), shots=shots,
                                     bitstring_type=ffsim.BitstringType.BIT_ARRAY,
                                     seed=numpy.random.default_rng(seed))
    return BitArray.from_bool_array(numpy.asarray(bits, dtype=bool), order='big')
