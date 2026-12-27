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
Quantum-circuit solvers for active-space Hamiltonians produced by OBDF.

The ``qcsolver`` subpackage maps the downfolded Hamiltonian onto qubits
(Jordan-Wigner) and solves it with variational quantum eigensolver (VQE)
circuits, optionally including realistic noise models and error mitigation.

Requires the optional dependencies ``openfermion``, ``qiskit`` and
``qiskit-aer`` (``pip install pycmf[qc]``); ``qiskit-ibm-runtime`` is needed
only for the TREX + ZNE estimator.

Modules
-------
mapping
    Fermion-to-qubit mapping (Jordan-Wigner), spin-orbital ordering,
    and CASCI-guided qubit mapping optimisation.
ansatz
    Parameterised quantum circuits: hardware-efficient ansatz (HEA)
    with original and brick-layer topologies.
noise
    Noise model builder for depolarising + thermal relaxation + readout.
estimator
    Energy estimators: ideal (statevector), noisy (density-matrix), and
    noise-mitigated (TREX + ZNE); PauliEstimator for lists of Pauli strings
    with readout correction and CNOT-folding ZNE.
vqe
    VQE driver that ties mapping, ansatz and estimator together.
pair
    Seniority-zero (pair, hard-core boson) encoding: pair Hamiltonian, pair
    RDMs, orbital gradient and rotation, SPA circuits (pair and Jordan-Wigner).
spa
    SPA-VQE with active-space orbital optimisation (SPA-OO) on OBDF
    Hamiltonians built on OBMP2 natural orbitals; natural and localized
    natural orbitals (LNO) for SPA without orbital optimisation.
adapt
    ADAPT-VQE with spin-adapted fermionic pools (SD, GSD) and operator
    selection by gradient or by the curvature H_kk (two-level model).
oo_adapt
    OO-ADAPT-VQE on the bare Hamiltonian (ADAPT as the CASSCF solver), one
    OBDF downfolding at the optimised orbitals, ADAPT-VQE on H_OBDF with OBDF
    gradient screening (closed shells and high-spin open shells).
sqd
    OBDF-Guide SQD (two-phase configuration recovery guided by the OBMP2
    amplitudes, vectorised) with the original SQD, Hamstring (CIPSI-EN-SQD)
    and selected-CI baselines; needs ``qiskit-addon-sqd``.
    Import it as ``from pycmf.qcsolver import sqd``.
lucj
    LUCJ circuits, noise model and Aer sampling for SQD; needs ``ffsim``.
"""

from pycmf.qcsolver.vqe import VQE
from pycmf.qcsolver.adapt import ADAPTVQE
from pycmf.qcsolver.mapping import casci_guided_mapping, compute_locality
from pycmf.qcsolver.ansatz import hea_brick
from pycmf.qcsolver.spa import SPAOO, obdf_active_space, pair_orbitals, bare_integrals

__all__ = [
    'VQE',
    'ADAPTVQE',
    'casci_guided_mapping',
    'compute_locality',
    'hea_brick',
    'SPAOO',
    'obdf_active_space',
    'pair_orbitals',
    'bare_integrals',
]
