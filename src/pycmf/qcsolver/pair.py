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
Seniority-zero (electron-pair) tools for the separable pair approximation.

In the pair (hard-core boson) encoding one qubit holds one spatial orbital,
|1> = doubly occupied, |0> = empty.  A state with all electrons paired
(seniority zero) is represented exactly, and only the seniority-zero block of
the Hamiltonian is needed:

    H_pair = E_core + sum_p eps_p N_p + sum_{p<q} W_pq N_p N_q
                    + sum_{p<q} P_pq (b_p^+ b_q + b_q^+ b_p)

    eps_p = 2 h_pp + (pp|pp),   W_pq = 4 (pp|qq) - 2 (pq|qp),   P_pq = (pq|pq)

with N_p = (1 - Z_p)/2 and b_p^+ b_q + h.c. = (X_p X_q + Y_p Y_q)/2.  The
off-diagonal one-electron integrals change the seniority and drop out.

Reduced density matrices are spin summed in the PySCF convention,
``dm2[p,q,r,s] = <p^+ r^+ s q>``, so that

    E = E_core + sum_pq h_pq dm1_pq + 1/2 sum_pqrs (pq|rs) dm2_pqrs.
'''

import itertools
import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment

from pyscf import lib

try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.quantum_info import SparsePauliOp
except ImportError as _err:
    raise ImportError('qcsolver.pair requires qiskit.') from _err

from pycmf.qcsolver.mapping import default_qubit_order


def _label(n, ops):
    '''Qiskit label (qubit 0 rightmost) with ``ops = {qubit: 'X'|'Y'|'Z'}``.'''
    lab = ['I'] * n
    for q, p in ops.items():
        lab[q] = p
    return ''.join(reversed(lab))


def pair_coefficients(h1, h2):
    '''(eps, W, P) of the seniority-zero Hamiltonian; W and P have zero diagonals.'''
    h1 = np.asarray(h1)
    h2 = np.asarray(h2)
    J = np.einsum('ppqq->pq', h2)
    K = np.einsum('pqqp->pq', h2)
    P = np.einsum('pqpq->pq', h2).copy()
    eps = 2 * np.diag(h1) + np.diag(J)
    W = 4 * J - 2 * K
    np.fill_diagonal(W, 0)
    np.fill_diagonal(P, 0)
    return eps, W, P


def pair_hamiltonian(h1, h2, e_core):
    '''Seniority-zero block of the active-space Hamiltonian as a qubit operator.

    Args:
        h1 : (n, n) one-electron integrals of the active space
        h2 : (n, n, n, n) two-electron integrals, chemists' notation
        e_core : constant (core energy including nuclear repulsion)

    Returns:
        SparsePauliOp on n qubits (qubit p = spatial orbital p)
    '''
    eps, W, P = pair_coefficients(h1, h2)
    n = eps.size
    terms = {_label(n, {}): float(e_core)}

    def add(lab, c):
        terms[lab] = terms.get(lab, 0.) + c

    for p in range(n):
        add(_label(n, {}), eps[p] / 2)
        add(_label(n, {p: 'Z'}), -eps[p] / 2)
    for p, q in itertools.combinations(range(n), 2):
        w = W[p, q] / 4
        add(_label(n, {}), w)
        add(_label(n, {p: 'Z'}), -w)
        add(_label(n, {q: 'Z'}), -w)
        add(_label(n, {p: 'Z', q: 'Z'}), w)
        add(_label(n, {p: 'X', q: 'X'}), P[p, q] / 2)
        add(_label(n, {p: 'Y', q: 'Y'}), P[p, q] / 2)
    return SparsePauliOp.from_list(list(terms.items())).simplify(atol=1e-14)


def pair_observables(n):
    '''Pauli strings measured for the pair RDMs: Z_p, Z_pZ_q, X_pX_q, Y_pY_q (p<q).

    They form three qubit-wise commuting groups (Z, X and Y basis).
    '''
    labs = [_label(n, {p: 'Z'}) for p in range(n)]
    for kind in ('ZZ', 'XX', 'YY'):
        labs += [_label(n, {p: kind[0], q: kind[1]})
                 for p, q in itertools.combinations(range(n), 2)]
    return SparsePauliOp(labs)


def pair_rdms(expect, n):
    '''Spin-summed 1- and 2-RDM from the expectation values of :func:`pair_observables`.'''
    expect = np.asarray(expect, dtype=float)
    pq = list(itertools.combinations(range(n), 2))
    npq = len(pq)
    z = expect[:n]
    zz = expect[n:n + npq]
    xx = expect[n + npq:n + 2 * npq]
    yy = expect[n + 2 * npq:n + 3 * npq]
    occ = (1 - z) / 2                                    # <N_p>
    dm1 = np.diag(2 * occ)
    dm2 = np.zeros((n,) * 4)
    for p in range(n):
        dm2[p, p, p, p] = 2 * occ[p]
    for k, (p, q) in enumerate(pq):
        nn = (1 - z[p] - z[q] + zz[k]) / 4               # <N_p N_q>
        hop = (xx[k] + yy[k]) / 4                        # <b_p^+ b_q>
        dm2[p, p, q, q] = dm2[q, q, p, p] = 4 * nn
        dm2[p, q, q, p] = dm2[q, p, p, q] = -2 * nn
        dm2[p, q, p, q] = dm2[q, p, q, p] = 2 * hop
    return dm1, dm2


def energy_from_rdms(h1, h2, e_core, dm1, dm2):
    '''E = E_core + tr(h1 dm1) + 1/2 (pq|rs) dm2_pqrs.'''
    return float(e_core + np.einsum('pq,pq', h1, dm1)
                 + .5 * np.einsum('pqrs,pqrs', h2, dm2))


def rotate_integrals(h1, h2, u):
    '''Integrals in the rotated orbitals phi'_i = sum_p phi_p u_pi.'''
    h1 = u.T.dot(h1).dot(u)
    h2 = lib.einsum('pqrs,pi,qj,rk,sl->ijkl', h2, u, u, u, u)
    return h1, h2


def generalized_fock(h1, h2, dm1, dm2):
    '''F_pq = sum_r h_pr dm1_qr + sum_rst (pr|st) dm2_qrst.'''
    return h1.dot(dm1.T) + lib.einsum('prst,qrst->pq', h2, dm2)


def orbital_gradient(h1, h2, dm1, dm2):
    '''Antisymmetric matrix g_pq = dE/dkappa_pq at kappa = 0 for U = exp(kappa).

    With kappa[p,q] = x, kappa[q,p] = -x (p > q), dE/dx = g[p,q] = 2 (F_pq - F_qp).
    '''
    f = generalized_fock(h1, h2, dm1, dm2)
    return 2 * (f - f.T)


def _kappa(x, n):
    k = np.zeros((n, n))
    k[np.tril_indices(n, -1)] = x
    return k - k.T


def orbital_step(h1, h2, e_core, dm1, dm2, gtol=1e-9, max_iter=200):
    '''Rotation U = exp(kappa) of the active orbitals that minimises the energy of
    fixed RDMs: the state keeps its expansion coefficients in the rotated basis.

    Returns ``(u, e_new)``.
    '''
    n = h1.shape[0]
    idx = np.tril_indices(n, -1)
    npar = idx[0].size
    if npar == 0:
        return np.eye(n), energy_from_rdms(h1, h2, e_core, dm1, dm2)
    units = []
    for k in range(npar):
        e = np.zeros(npar)
        e[k] = 1.
        units.append(_kappa(e, n))

    def fun(x):
        kap = _kappa(x, n)
        u = scipy.linalg.expm(kap)
        a1, a2 = rotate_integrals(h1, h2, u)
        e = energy_from_rdms(a1, a2, e_core, dm1, dm2)
        # dE/dU[mu,p] = 2 (h U dm1)[mu,p] + 2 sum_qrs (mu q|r s)' dm2_pqrs
        h2u = lib.einsum('mqrs,qj,rk,sl->mjkl', h2, u, u, u)
        gu = 2 * h1.dot(u).dot(dm1) + 2 * lib.einsum('mjkl,pjkl->mp', h2u, dm2)
        grad = np.array([np.sum(gu * scipy.linalg.expm_frechet(kap, ek, compute_expm=False))
                         for ek in units])
        return e, grad

    res = scipy.optimize.minimize(fun, np.zeros(npar), jac=True, method='BFGS',
                                  options={'gtol': gtol, 'maxiter': max_iter})
    return scipy.linalg.expm(_kappa(res.x, n)), float(res.fun)


def sector_states(n, npair):
    '''Bit patterns (qubit p = bit p) with npair doubly occupied orbitals.'''
    return np.array([sum(1 << p for p in c)
                     for c in itertools.combinations(range(n), npair)])


def doci_energy(h1, h2, e_core, npair):
    '''Exact ground state in the pair space (DOCI) of the given orbitals.'''
    H = pair_hamiltonian(h1, h2, e_core)
    n = h1.shape[0]
    idx = sector_states(n, npair)
    m = H.to_matrix(sparse=True)[idx][:, idx].toarray().real
    return float(np.linalg.eigvalsh(m)[0])


def pair_excitation_energies(h1, h2, npair):
    '''Diagonal energy change Delta_ia for moving the pair in occupied i to virtual a
    (reference: the first npair orbitals doubly occupied).'''
    eps, W, _ = pair_coefficients(h1, h2)
    occ = np.arange(npair)
    vir = np.arange(npair, eps.size)
    wocc = W[:, occ].sum(axis=1)
    d = np.empty((occ.size, vir.size))
    for ii, i in enumerate(occ):
        for aa, a in enumerate(vir):
            d[ii, aa] = eps[a] - eps[i] + (wocc[a] - W[a, i]) - wocc[i]
    return d


def pair_amplitudes(h1, h2, npair):
    '''First-order amplitudes t_ia = -P_ia / Delta_ia of the pair excitations i->a.'''
    _, _, P = pair_coefficients(h1, h2)
    return -P[:npair, npair:] / pair_excitation_energies(h1, h2, npair)


def spa_energy(h1, h2, e_core, pairs, theta):
    '''Energy of the SPA state, computed classically.

    In the pair encoding the SPA state is a product of two-qubit states
    cos(theta_k/2)|i_k> + sin(theta_k/2)|a_k>, so <N_p N_q> factorises between
    different pairs and pair hopping only acts inside a pair.
    '''
    eps, W, P = pair_coefficients(h1, h2)
    occ, vir = (np.asarray(x) for x in zip(*pairs))
    theta = np.asarray(theta, dtype=float)
    c2 = np.cos(theta / 2) ** 2
    s2 = 1 - c2
    n = np.zeros(eps.size)
    n[occ] = c2
    n[vir] = s2
    return float(e_core + eps.dot(n) + .5 * n.dot(W).dot(n)
                 - (W[occ, vir] * c2 * s2).sum() + (P[occ, vir] * np.sin(theta)).sum())


def _best_pairing(h1, h2, npair, max_assign=20000):
    '''Assignment of virtual orbitals to the occupied ones with the lowest
    SPA energy (exhaustive; angles optimised for every assignment).'''
    import scipy.optimize
    n = h1.shape[0]
    t = pair_amplitudes(h1, h2, npair)
    nassign = 1
    for k in range(npair):
        nassign *= n - npair - k
    if nassign > max_assign:
        raise ValueError(f'{nassign} pair assignments; use pairing="pt".')
    best = None
    for vir in itertools.permutations(range(npair, n), npair):
        pairs = list(zip(range(npair), vir))
        t0 = np.array([2 * np.arctan(t[i, a - npair]) for i, a in pairs])
        for x0 in (t0, np.full(npair, .1), np.full(npair, -.1)):
            r = scipy.optimize.minimize(lambda x: spa_energy(h1, h2, 0., pairs, x), x0,
                                        method='BFGS', options={'gtol': 1e-9})
            if best is None or r.fun < best[0] - 1e-12:
                best = (r.fun, pairs, r.x)
    return [(int(i), int(a)) for i, a in best[1]], best[2]


def spa_pairing(h1, h2, npair, method='pt'):
    '''Pair every occupied orbital with one virtual orbital of the active space.

    method : 'pt'    maximise sum (P_ia / Delta_ia)^2, the first-order weights of
                     the pair excitations i->a (polynomial cost).  Unreliable
                     when some Delta_ia are close to zero (stretched bonds,
                     degenerate pi orbitals)
             'best'  lowest SPA energy over all assignments, from the classical
                     SPA energy (:func:`spa_energy`; nvir!/(nvir-npair)! assignments)
             'doci'  maximise the weights of the single pair excitations in the
                     exact pair-space ground state (exponential cost; reference)

    Returns ``(pairs, theta0)``: list of (i, a) and starting SPA angles.
    '''
    n = h1.shape[0]
    nvir = n - npair
    if nvir < npair:
        raise ValueError('SPA needs at least as many active virtual orbitals as pairs '
                         f'(npair={npair}, nvir={nvir}).')
    if method == 'best':
        return _best_pairing(h1, h2, npair)
    t = pair_amplitudes(h1, h2, npair)
    if method == 'pt':
        score = t ** 2
    elif method == 'doci':
        H = pair_hamiltonian(h1, h2, 0.)
        idx = sector_states(n, npair)
        m = H.to_matrix(sparse=True)[idx][:, idx].toarray().real
        c = np.linalg.eigh(m)[1][:, 0]
        pos = {int(s): k for k, s in enumerate(idx)}
        ref = (1 << npair) - 1
        score = np.empty((npair, nvir))
        for i in range(npair):
            for a in range(nvir):
                s = (ref & ~(1 << i)) | (1 << (npair + a))
                score[i, a] = c[pos[s]] ** 2
    else:
        raise ValueError(f'Unknown pairing method: {method}')
    rows, cols = linear_sum_assignment(-score)
    pairs = [(int(i), int(npair + a)) for i, a in zip(rows, cols)]
    theta0 = np.array([2 * np.arctan(t[i, a - npair]) for i, a in pairs])
    return pairs, theta0


def spa_circuit(n, pairs, label='theta'):
    '''SPA in the pair encoding: per pair (i, a) one RY and one CNOT,
    cos(theta/2)|i> + sin(theta/2)|a>.'''
    th = ParameterVector(label, len(pairs))
    qc = QuantumCircuit(n)
    for k, (i, a) in enumerate(pairs):
        qc.ry(th[k], a)
        qc.cx(a, i)
        qc.x(i)
    return qc


def spa_circuit_jw(n, pairs, qubit_order=None, label='theta'):
    '''The same SPA state on 2n Jordan-Wigner qubits (three CNOTs per pair).

    With :func:`~pycmf.qcsolver.mapping.default_qubit_order` the alpha and beta
    qubits of an orbital enclose only complete pairs, so the JW signs of all pair
    determinants agree and the energy equals that of :func:`spa_circuit` at the
    same angles.
    '''
    if qubit_order is None:
        qubit_order = default_qubit_order(n)
    q = {o: k for k, o in enumerate(qubit_order)}
    th = ParameterVector(label, len(pairs))
    qc = QuantumCircuit(2 * n)
    for k, (i, a) in enumerate(pairs):
        ia, ib, aa, ab = q[(i, 'a')], q[(i, 'b')], q[(a, 'a')], q[(a, 'b')]
        qc.ry(th[k], aa)
        qc.cx(aa, ia)
        qc.x(ia)
        qc.cx(ia, ib)
        qc.cx(aa, ab)
    return qc
