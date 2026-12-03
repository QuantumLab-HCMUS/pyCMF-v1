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
Fermion-to-qubit mapping for active-space Hamiltonians.

The default spin-orbital ordering interleaves spatial orbitals:
    qubit 0 <- orbital 1 alpha
    qubit 1 <- orbital 0 alpha
    qubit 2 <- orbital 0 beta
    qubit 3 <- orbital 1 beta

This places the two occupied spin-orbitals (0a, 0b) adjacent, which
reduces the CNOT depth of excitation-preserving circuits.

The Jordan-Wigner transformation is performed via OpenFermion.
'''

import numpy as np

try:
    from openfermion import InteractionOperator, jordan_wigner
    from openfermion.chem.molecular_data import spinorb_from_spatial
except ImportError as _err:
    raise ImportError(
        'qcsolver requires openfermion.  Install it with:\n'
        '  pip install openfermion') from _err

try:
    from qiskit.quantum_info import SparsePauliOp
except ImportError as _err:
    raise ImportError(
        'qcsolver requires qiskit.  Install it with:\n'
        '  pip install qiskit') from _err


def _as_nelec(nelec):
    '''(nalpha, nbeta) from an int (high spin for an odd count) or a pair.'''
    if isinstance(nelec, (int, np.integer)):
        nelec = int(nelec)
        return (nelec - nelec // 2, nelec // 2)
    return tuple(int(n) for n in nelec)


def obdf_integrals(obdf):
    '''(h1, h2, e_core, nelec) of a restricted OBDF active space.

    ``h2`` is returned as a full 4-index array in chemists' notation.
    The qubit solvers use one set of spatial integrals for both spins, so
    an unrestricted OBDF (separate alpha/beta integrals) is rejected.
    '''
    if obdf.h1eff is None:
        obdf.build()
    h1 = np.asarray(obdf.h1eff)
    if h1.ndim != 2 or isinstance(obdf.h2eff, (tuple, list)):
        raise NotImplementedError(
            'qcsolver needs a restricted (spin-free) active-space Hamiltonian; '
            'got an unrestricted OBDF.')
    n = h1.shape[0]
    h2 = np.asarray(obdf.h2eff)
    if h2.ndim != 4:
        from pyscf import ao2mo
        h2 = ao2mo.restore(1, h2, n)
    return h1, h2, float(obdf.e_core), _as_nelec(obdf.nelecas)


def default_qubit_order(norb):
    '''Interleaved spin-orbital ordering for *norb* spatial orbitals.

    Returns a list of ``(spatial_index, spin)`` with spin ``'a'`` or ``'b'``.
    For two orbitals this is ``[(1,'a'), (0,'a'), (0,'b'), (1,'b')]``.
    '''
    if norb < 1:
        raise ValueError('norb must be >= 1')
    order = []
    for i in reversed(range(norb)):
        order.append((i, 'a'))
    for i in range(norb):
        order.append((i, 'b'))
    return order


def _check_order(qubit_order, norb):
    if sorted(qubit_order) != sorted((i, s) for i in range(norb) for s in 'ab'):
        raise ValueError('qubit_order must contain every (orbital, spin) of '
                         f'{norb} spatial orbitals exactly once')


def qubit_hamiltonian(h1, h2, e_nuc, qubit_order=None):
    '''Map a spatial active-space Hamiltonian to a qubit Hamiltonian.

    Parameters
    ----------
    h1 : ndarray (norb, norb)
        One-electron integrals in the active MO basis.
    h2 : ndarray (norb, norb, norb, norb)
        Two-electron integrals in chemists' notation ``(pq|rs)``.
    e_nuc : float
        Nuclear repulsion (or E_core from OBDF).
    qubit_order : list of (int, str), optional
        Spin-orbital to qubit mapping.  Each entry is ``(spatial_index, 'a'|'b')``.
        Defaults to :func:`default_qubit_order`.

    Returns
    -------
    H : SparsePauliOp
        Qubit Hamiltonian.
    nqubits : int
        Number of qubits.
    '''
    h1 = np.asarray(h1)
    h2 = np.asarray(h2)
    norb = h1.shape[0]
    if h1.shape != (norb, norb):
        raise ValueError(f'h1 must be square, got {h1.shape}')
    if h2.shape != (norb, norb, norb, norb):
        raise ValueError(f'h2 shape mismatch: expected ({norb},)*4, got {h2.shape}')

    if qubit_order is None:
        qubit_order = default_qubit_order(norb)
    _check_order(qubit_order, norb)

    nqubits = len(qubit_order)
    # OpenFermion convention: two_body_tensor[p,q,r,s] = (ps|qr) = <pq|rs>
    # PySCF/pyCMF h2 is in chemists' notation (pq|rs), so:
    two_body = np.asarray(h2.transpose(0, 2, 3, 1), order='C')
    h1s, h2s = spinorb_from_spatial(h1, two_body)

    # re-order spin-orbitals to match qubit_order
    perm = [2 * p + int(s == 'b') for p, s in qubit_order]
    h1s = h1s[np.ix_(perm, perm)]
    h2s = h2s[np.ix_(perm, perm, perm, perm)]

    qop = jordan_wigner(InteractionOperator(float(e_nuc), h1s, 0.5 * h2s))
    terms = []
    for term, c in qop.terms.items():
        label = ['I'] * nqubits
        for q, pauli in term:
            label[q] = pauli
        terms.append((''.join(reversed(label)), c))
    H = SparsePauliOp.from_list(terms).simplify(atol=1e-12)
    if np.max(np.abs(H.coeffs.imag)) > 1e-10:
        raise RuntimeError('Non-real Pauli coefficients')
    return SparsePauliOp(H.paulis, H.coeffs.real), nqubits


def reference_state(nelec, qubit_order):
    '''Reference occupation bitstring for the given electron count.

    Parameters
    ----------
    nelec : (int, int)
        (nalpha, nbeta) electrons.
    qubit_order : list of (int, str)
        Qubit ordering.

    Returns
    -------
    bits : list of int
        ``bits[q]`` is 1 if qubit *q* is occupied in the reference.
    '''
    na, nb = _as_nelec(nelec)
    occ_a = set(range(na))
    occ_b = set(range(nb))
    bits = []
    for p, s in qubit_order:
        if s == 'a' and p in occ_a:
            bits.append(1)
        elif s == 'b' and p in occ_b:
            bits.append(1)
        else:
            bits.append(0)
    return bits


def sector_indices(nqubits, nelec, qubit_order=None):
    '''Indices of computational-basis states in the correct particle-number sector.

    For *nqubits* = 4 and *nelec* = (1, 1), these are the states with
    exactly one alpha and one beta electron.

    Parameters
    ----------
    nqubits : int
        Number of qubits.
    nelec : (int, int)
        (nalpha, nbeta) electrons.
    qubit_order : list of (int, str), optional
        Qubit ordering.  When ``None``, assumes the default layout where
        the first half of qubits are alpha and the second half are beta.
        For non-standard orderings, explicitly identifies which qubits
        carry alpha vs beta spin.
    '''
    na, nb = _as_nelec(nelec)
    if qubit_order is None:
        # Default convention: first half alpha, second half beta
        alpha_qubits = list(range(nqubits // 2))
        beta_qubits = list(range(nqubits // 2, nqubits))
    else:
        alpha_qubits = [q for q, (_, s) in enumerate(qubit_order) if s == 'a']
        beta_qubits = [q for q, (_, s) in enumerate(qubit_order) if s == 'b']
    indices = []
    for j in range(2 ** nqubits):
        na_count = sum((j >> q) & 1 for q in alpha_qubits)
        nb_count = sum((j >> q) & 1 for q in beta_qubits)
        if na_count == na and nb_count == nb:
            indices.append(j)
    return indices


# ---------------------------------------------------------------------------
# CASCI-guided qubit mapping
# ---------------------------------------------------------------------------

def _extract_excitations(ci, ncas, nelec, threshold=0.01):
    '''Extract excitations and weights from a CASCI CI vector.

    Parameters
    ----------
    ci : ndarray
        CI coefficient matrix from PySCF ``fci.direct_spin1``
        (shape: ndeta x ndetb, strings in PySCF's ``cistring`` order).
    ncas : int
        Number of active spatial orbitals.
    nelec : (int, int)
        (nalpha, nbeta) in the active space.

    Returns
    -------
    excitations : list of (ann, cre, weight)
        Each entry is (annihilated_spinorbs, created_spinorbs, |c|^2),
        relative to the determinant with the largest weight.
    '''
    from pyscf.fci import cistring
    na, nb = _as_nelec(nelec)
    ci = np.asarray(ci)

    def occ(strs):
        return [frozenset(i for i in range(ncas) if (s >> i) & 1) for s in strs]

    # Strings in the same order as the rows/columns of the PySCF CI matrix
    alpha_strings = occ(cistring.make_strings(range(ncas), na))
    beta_strings = occ(cistring.make_strings(range(ncas), nb))
    ci = ci.reshape(len(alpha_strings), len(beta_strings))

    # Find reference determinant (largest |c|)
    ia_ref, ib_ref = np.unravel_index(np.argmax(np.abs(ci)), ci.shape)
    ref_a = alpha_strings[ia_ref]
    ref_b = beta_strings[ib_ref]

    excitations = []
    for ia, sa in enumerate(alpha_strings):
        for ib, sb in enumerate(beta_strings):
            w = float(abs(ci[ia, ib]) ** 2)
            if w < threshold:
                continue
            if ia == ia_ref and ib == ib_ref:
                continue  # skip reference
            ann = ([(o, 'a') for o in sorted(ref_a - sa)]
                   + [(o, 'b') for o in sorted(ref_b - sb)])
            cre = ([(o, 'a') for o in sorted(sa - ref_a)]
                   + [(o, 'b') for o in sorted(sb - ref_b)])
            excitations.append((ann, cre, w))

    return excitations


def compute_locality(ordering, excitations):
    '''Weighted average locality metric for a qubit ordering.

    For each excitation, locality is the span of qubit indices involved
    (max - min), i.e. the length of the Jordan-Wigner string it carries.
    A smaller value means the excitation maps to a more local qubit
    operator, which a brick-layer HEA can capture with fewer layers.

    Parameters
    ----------
    ordering : list of (int, str)
        Spin-orbital to qubit mapping: ``ordering[q] = (spatial_idx, spin)``.
    excitations : list of (ann, cre, weight)
        From :func:`_extract_excitations`.

    Returns
    -------
    avg_locality : float
        Weight-averaged locality.
    '''
    orb_to_qubit = {o: q for q, o in enumerate(ordering)}
    total_loc, total_w = 0.0, 0.0
    for ann, cre, w in excitations:
        qubits = [orb_to_qubit[o] for o in ann + cre]
        if qubits:
            total_loc += w * (max(qubits) - min(qubits))
            total_w += w
    return total_loc / total_w if total_w > 0 else 0.0


def casci_guided_mapping(h1=None, h2=None, e_core=None, nelec=None,
                         obdf=None, threshold=0.01, verbose=True):
    '''Optimise qubit ordering using the CASCI CI vector from OBDF.

    Uses a brute-force search over all (2n)! permutations for n <= 5
    spatial orbitals (10 qubits; n = 5 means 3.6 million orderings and
    takes minutes), and a greedy heuristic for larger systems.  The
    ordering only changes the circuit, not the energy of the exact
    sector eigenvalue.

    Either pass raw integrals (h1, h2, e_core, nelec) **or** an OBDF
    object (restricted reference).

    Parameters
    ----------
    h1, h2 : ndarray, optional
        One- and two-electron integrals in the active MO basis.
    e_core : float, optional
        Core energy.
    nelec : (int, int), optional
        Active electrons.
    obdf : OBDF, optional
        An OBDF object (alternative to raw integrals).
    threshold : float
        CI weight threshold for excitation extraction.
    verbose : bool
        Print optimisation progress.

    Returns
    -------
    optimal_order : list of (int, str)
        Optimised qubit ordering.
    info : dict
        ``default_locality``, ``optimal_locality``, ``improvement``,
        ``n_orderings_searched``, ``excitations``, ``e_casci``.
    '''
    from itertools import permutations

    # Get integrals
    if obdf is not None:
        h1, h2, e_core, nelec = obdf_integrals(obdf)
    elif h1 is None or h2 is None or nelec is None:
        raise ValueError('Provide either (h1, h2, e_core, nelec) or obdf.')

    h1 = np.asarray(h1)
    ncas = h1.shape[0]
    nelec = _as_nelec(nelec)

    # Solve CASCI to get CI vector
    from pyscf import fci
    e_casci, ci = fci.direct_spin1.kernel(h1, np.asarray(h2), ncas, nelec)
    if e_core is not None:
        e_casci += e_core

    # Extract excitations
    excitations = _extract_excitations(ci, ncas, nelec, threshold)
    default_order = default_qubit_order(ncas)
    if not excitations:
        if verbose:
            print('No significant excitations found; using default ordering.')
        return default_order, dict(default_locality=0, optimal_locality=0,
                                   improvement=1.0, n_orderings_searched=0,
                                   excitations=[], e_casci=e_casci)

    # Default ordering locality
    default_loc = compute_locality(default_order, excitations)

    # Enumerate all spin-orbitals
    all_spinorbs = [(i, s) for i in range(ncas) for s in ('a', 'b')]
    nso = len(all_spinorbs)

    if ncas <= 5:
        # Brute-force: (2n)! permutations
        n_total = 1
        for k in range(1, nso + 1):
            n_total *= k
        if verbose:
            print(f'Brute-force search over {n_total} orderings '
                  f'({ncas} spatial orbitals, {nso} qubits)')

        best_loc = default_loc
        best_order = default_order
        for perm in permutations(range(nso)):
            ordering = [all_spinorbs[p] for p in perm]
            loc = compute_locality(ordering, excitations)
            if loc < best_loc - 1e-12:
                best_loc = loc
                best_order = ordering
        n_searched = n_total
    else:
        # Greedy heuristic for large systems
        if verbose:
            print(f'Greedy heuristic for {ncas} spatial orbitals ({nso} qubits)')

        # Sort excitations by weight (most important first)
        sorted_exc = sorted(excitations, key=lambda x: -x[2])

        # Place spin-orbitals greedily
        placed = {}  # spinorb -> qubit position
        centre = nso // 2

        for ann, cre, w in sorted_exc:
            involved = ann + cre
            unplaced = [o for o in involved if o not in placed]
            if not unplaced:
                continue

            # Find centre of already-placed orbitals from this excitation
            placed_positions = [placed[o] for o in involved if o in placed]
            if placed_positions:
                target = int(np.mean(placed_positions))
            else:
                target = centre

            # Place each unplaced orbital at nearest available position
            available = sorted(set(range(nso)) - set(placed.values()),
                               key=lambda p: abs(p - target))
            for orb in unplaced:
                if available:
                    placed[orb] = available.pop(0)

        # Place remaining spin-orbitals
        remaining = [o for o in all_spinorbs if o not in placed]
        available = sorted(set(range(nso)) - set(placed.values()))
        for orb, pos in zip(remaining, available):
            placed[orb] = pos

        # Build ordering; keep the default one if the heuristic is worse
        inv = {pos: orb for orb, pos in placed.items()}
        best_order = [inv[q] for q in range(nso)]
        best_loc = compute_locality(best_order, excitations)
        if best_loc > default_loc:
            best_order, best_loc = default_order, default_loc
        n_searched = 1  # greedy = single pass

    improvement = default_loc / best_loc if best_loc > 0 else float('inf')

    if verbose:
        print(f'Default locality:  {default_loc:.2f}')
        print(f'Optimal locality:  {best_loc:.2f}')
        print(f'Improvement:       {improvement:.2f}x')
        print(f'Default ordering:  {default_order}')
        print(f'Optimal ordering:  {best_order}')

    info = dict(
        default_locality=default_loc,
        optimal_locality=best_loc,
        improvement=improvement,
        n_orderings_searched=n_searched,
        excitations=excitations,
        e_casci=e_casci,
    )
    return best_order, info
