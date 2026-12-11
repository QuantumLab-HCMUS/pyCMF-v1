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
OBDF-guided two-phase sample-based quantum diagonalisation (OBDF-Guide SQD).

Configuration recovery of SQD [1] repairs sampled bitstrings with the wrong
particle number using only the mean orbital occupancies.  OBDF-Guide adds a
reference built from the OBMP2 amplitudes of the downfolded Hamiltonian:

Phase I (burn-in)
    A half bitstring with the wrong electron count is repaired by choosing
    the set C of bits to flip with probability

        P(C) = lam1 P_occ(C) + lam2 P_ref(C),

    P_occ from the occupancies (as in SQD) and P_ref from the reference
    amplitude pi(s_C) of the repaired string.  The reference is T1/T2 of OBMP2
    applied to the dominant strings of the current wave function Psi
    (T2.Psi), rebuilt after every diagonalisation.
Phase II (stir)
    Every string receives a certainty
        q = max(w/(w+tau), q_out, pi^2/(pi^2+tau)),
    w its marginal weight in Psi and q_out the first-order evidence from
    outside the subspace ('pt1': 2x2 estimate on the candidate space of
    pyscf.fci.selected_ci; 'prior': none).  Strings with q >= sure_q enter
    the subspace permanently; the others (q >= q_min) are stirred into the
    sample through a second channel that takes a fraction ``stir_mix`` of
    every batch.

The subspace is the product A x B of the alpha and beta strings and is
diagonalised with ``qiskit_addon_sqd.fermion.solve_sci_batch``.  The
original occupancy-only SQD is available as :func:`sqd_baseline`.

Bitstring convention (qiskit-addon-sqd): a row is [beta | alpha]; column c of
a half is spatial orbital norb-1-c; an integer string has bit p = orbital p.

This module is a port of the reference implementation of T. N. Tran
(``make_two_phase_inferred_sqd``), restricted to the options used in the
production runs; with the same input and seed it reproduces the reference
step by step (same random-number stream).

Usage::

    >>> mp = pycmf.OBMP2(mf).run()
    >>> ham = pycmf.OBDF(mp, ncas=10, nelecas=6).build()
    >>> from pycmf.qcsolver.sqd import OBDFGuideSQD, uniform_bit_array
    >>> sqd = OBDFGuideSQD(ham, phase2='prior', samples_per_batch=1000)
    >>> e_tot = sqd.kernel(uniform_bit_array(10000, 2 * ham.ncas, seed=86), seed=95)

Reference:
    [1] J. Robledo-Moreno et al., Sci. Adv. 11, eadu9991 (2025)
'''

import math
from itertools import combinations

import numpy
from pyscf import lib
from pyscf.fci import cistring, direct_spin1, selected_ci
from pyscf.lib import logger

try:
    from qiskit_addon_sqd.counts import (bit_array_to_arrays, bitstring_matrix_to_integers,
                                         generate_bit_array_uniform)
    from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian, solve_sci_batch
    from qiskit_addon_sqd.subsampling import postselect_by_hamming_right_and_left, subsample
except ImportError as _err:  # pragma: no cover
    raise ImportError('qcsolver.sqd requires qiskit-addon-sqd.  Install it with:\n'
                      '  pip install qiskit-addon-sqd') from _err


# ---------------------------------------------------------------------------
# Inputs taken from OBMP2 / OBDF
# ---------------------------------------------------------------------------

def active_fock(h1, h2, nocc):
    '''Fock matrix of the active Hamiltonian for the closed-shell reference
    occupying the lowest *nocc* orbitals; ``h2`` in chemists' notation.'''
    h1 = numpy.asarray(h1)
    h2 = numpy.asarray(h2)
    return (h1 + 2.0 * numpy.einsum('pqkk->pq', h2[:, :, :nocc, :nocc])
            - numpy.einsum('pkkq->pq', h2[:, :nocc, :nocc, :]))


def fock_t1(h1, h2, nocc):
    '''First-order singles t_ia = F_ia / (F_ii - F_aa) from the Fock matrix of
    the active (OBDF) Hamiltonian.'''
    f = active_fock(h1, h2, nocc)
    e = numpy.diag(f).real
    return numpy.asarray(f[:nocc, nocc:]).real / (e[:nocc, None] - e[None, nocc:])


def obdf_sqd_inputs(obdf):
    '''Everything OBDF-Guide needs from a restricted OBDF object.

    Returns a dict with h1, h2 (chemists' notation), e_core, norb, nelec,
    t2 (opposite-spin OBMP2 amplitudes t[i,a,j,b] restricted to the active
    space), t1 (from the active Fock matrix) and occupancies (diagonal of
    the correlated OBMP2 density on the active orbitals, rescaled to the
    number of active electrons per spin).
    '''
    from pycmf.qcsolver.mapping import obdf_integrals
    h1, h2, e_core, nelec = obdf_integrals(obdf)
    nelec = (int(nelec[0]), int(nelec[1]))
    if nelec[0] != nelec[1]:
        raise NotImplementedError('OBDF-Guide SQD needs a closed-shell active space.')
    mp = obdf.mp
    _, _, nocc_mp = mp._channels()
    act = numpy.asarray(obdf._active_indices(nocc_mp)[1][0])
    nocc = nocc_mp[0]
    occ_act = act[act < nocc]
    vir_act = act[act >= nocc] - nocc
    if len(occ_act) != nelec[0] or numpy.any(act[:len(occ_act)] >= nocc):
        raise ValueError('active space must list its occupied orbitals first')
    im = mp.get_intermediates(with_amplitudes=True)
    t2 = [t for x, y, t, same in im.blocks if not same]
    if len(t2) != 1:
        raise RuntimeError('expected one opposite-spin amplitude block')
    t2 = numpy.asarray(t2[0])[numpy.ix_(occ_act, vir_act, occ_act, vir_act)]
    rdm1 = mp.make_rdm1(ao_repr=False, correlated=True)
    occ = numpy.clip(numpy.real(numpy.diag(rdm1))[act] / 2.0, 0.0, 1.0)
    total = occ.sum()
    occ_a = numpy.clip(occ * (nelec[0] / total), 0.0, 1.0)
    occ_b = numpy.clip(occ * (nelec[1] / total), 0.0, 1.0)
    return dict(h1=h1, h2=h2, e_core=e_core, norb=h1.shape[0], nelec=nelec,
                t2=t2, t1=fock_t1(h1, h2, nelec[0]), occupancies=(occ_a, occ_b))


def uniform_bit_array(shots, nbits, seed):
    '''Uniformly random bitstrings (the "no circuit" data of SQD tests).'''
    return generate_bit_array_uniform(shots, nbits, rand_seed=seed)


# ---------------------------------------------------------------------------
# OBDF reference (prior)
# ---------------------------------------------------------------------------

def prior_tables(t2, t1=None, strw='l2', decimals=10):
    '''Amplitude tables of the reference.

    s1[h,p]          single step h -> p of one spin string: the l2 norm over
                     the partner excitation (strw='l2') or the largest partner
                     amplitude (strw='max'), combined with |t1|
    tss[h,p,h',p']   same-spin pair |t[h,p,h',p'] - t[h,p',h',p]|
    '''
    t2 = numpy.asarray(t2, dtype=float)
    if strw == 'l2':
        s1 = numpy.minimum(numpy.sqrt(numpy.sum(t2 ** 2, axis=(2, 3))), 1.0)
    elif strw == 'max':
        s1 = numpy.max(numpy.abs(t2), axis=(2, 3))
    else:
        raise ValueError(f'strw must be l2 or max, got {strw!r}')
    if t1 is not None:
        s1 = numpy.maximum(s1, numpy.abs(numpy.asarray(t1, dtype=float)))
    tss = numpy.abs(t2 - t2.transpose(0, 3, 2, 1))
    return numpy.round(s1, decimals), numpy.round(tss, decimals)


def _best_split(holes, particles, s1, tss, memo):
    '''Largest product of amplitudes that pairs holes with particles in
    singles (1h1p) and same-spin doubles (2h2p).'''
    if len(holes) == 0:
        return 1.0
    key = (holes, particles)
    if key in memo:
        return memo[key]
    h0, rest = holes[0], holes[1:]
    best = 0.0
    for k, p in enumerate(particles):
        a = s1[h0, p]
        if a > 0.0:
            best = max(best, a * _best_split(rest, particles[:k] + particles[k + 1:], s1, tss, memo))
    for m, h1 in enumerate(rest):
        rest2 = rest[:m] + rest[m + 1:]
        for k1 in range(len(particles)):
            for k2 in range(k1 + 1, len(particles)):
                a = tss[h0, particles[k1], h1, particles[k2]]
                if a > 0.0:
                    left = tuple(particles[n] for n in range(len(particles)) if n != k1 and n != k2)
                    best = max(best, a * _best_split(rest2, left, s1, tss, memo))
    memo[key] = best
    return best


def string_prior(s, nocc, norb, s1, tss, memo):
    '''Reference amplitude of the spin string *s* relative to Hartree-Fock.'''
    holes = tuple(i for i in range(nocc) if not (s >> i) & 1)
    particles = tuple(p - nocc for p in range(nocc, norb) if (s >> p) & 1)
    if len(holes) != len(particles):
        return 0.0
    return _best_split(holes, particles, s1, tss, memo)


def hf_reference(tables, nocc, norb, eps):
    '''{string: pi} of every string with reference amplitude >= eps (the
    OBMP2 wave function Phi_0 + T Phi_0), grown level by level from HF.'''
    s1, tss = tables
    memo = {}
    hf = (1 << nocc) - 1
    kept = {hf: 1.0}
    frontier = [hf]
    for _ in range(min(nocc, norb - nocc)):
        new = {}
        for s in frontier:
            for i in range(nocc):
                if not (s >> i) & 1:
                    continue
                for p in range(nocc, norb):
                    if (s >> p) & 1:
                        continue
                    child = s ^ (1 << i) ^ (1 << p)
                    if child in kept or child in new:
                        continue
                    pi = string_prior(child, nocc, norb, s1, tss, memo)
                    if pi >= eps:
                        new[child] = pi
        if len(new) == 0:
            break
        kept.update(new)
        frontier = sorted(new)
    return kept


def psi_reference(sci_state, tables, nocc, norb, eps, seed_w, seed_max, n_steps):
    '''T1/T2 of OBMP2 applied to the dominant strings of Psi.

    Seeds are the strings with marginal weight w >= seed_w (at most
    seed_max per spin, pi = sqrt(w)).  A step applies one single or one
    same-spin double of A = T - T^+ (occupied-HF -> virtual-HF or back);
    pi(child) = max over parents of pi(parent) |amplitude|, kept when
    >= eps.  Returns ({'alpha': {s: pi}, 'beta': {s: pi}}, (nseed_a, nseed_b)).
    '''
    s1, tss = tables
    amp2 = numpy.abs(numpy.asarray(sci_state.amplitudes)) ** 2
    tot = max(float(amp2.sum()), 1e-300)
    hf = (1 << int(nocc)) - 1
    out, n_seed = {}, []
    for label, strs, w in (('alpha', numpy.asarray(sci_state.ci_strs_a), amp2.sum(axis=1) / tot),
                           ('beta', numpy.asarray(sci_state.ci_strs_b), amp2.sum(axis=0) / tot)):
        order = numpy.argsort(w)[::-1][:int(seed_max)]
        kept = {int(strs[k]): float(numpy.sqrt(w[k])) for k in order if w[k] >= seed_w}
        if len(kept) == 0:
            kept = {hf: 1.0}
        n_seed.append(len(kept))
        frontier = dict(kept)
        for _ in range(int(n_steps)):
            new = {}

            def add(c, v):
                if v >= eps and v > kept.get(c, 0.0) and v > new.get(c, 0.0):
                    new[c] = v

            for s, pi in frontier.items():
                occ_lo = [p for p in range(nocc) if (s >> p) & 1]
                emp_lo = [p for p in range(nocc) if not (s >> p) & 1]
                occ_hi = [p for p in range(nocc, norb) if (s >> p) & 1]
                emp_hi = [p for p in range(nocc, norb) if not (s >> p) & 1]
                for x in occ_lo:
                    for y in emp_hi:
                        a = s1[x, y - nocc]
                        if a > 0.0:
                            add(s ^ (1 << x) ^ (1 << y), pi * a)
                for x in occ_hi:
                    for y in emp_lo:
                        a = s1[y, x - nocc]
                        if a > 0.0:
                            add(s ^ (1 << x) ^ (1 << y), pi * a)
                for x1, x2 in combinations(occ_lo, 2):
                    for y1, y2 in combinations(emp_hi, 2):
                        a = tss[x1, y1 - nocc, x2, y2 - nocc]
                        if a > 0.0:
                            add(s ^ (1 << x1) ^ (1 << x2) ^ (1 << y1) ^ (1 << y2), pi * a)
                for x1, x2 in combinations(occ_hi, 2):
                    for y1, y2 in combinations(emp_lo, 2):
                        a = tss[y1, x1 - nocc, y2, x2 - nocc]
                        if a > 0.0:
                            add(s ^ (1 << x1) ^ (1 << x2) ^ (1 << y1) ^ (1 << y2), pi * a)
            if len(new) == 0:
                break
            kept.update(new)
            frontier = new
        out[label] = kept
    return out, tuple(n_seed)


def _clean_reference(ref):
    '''Integer keys, float values, strictly positive amplitudes only.'''
    return {int(s): float(pi) for s, pi in ref.items() if pi > 0.0}


# ---------------------------------------------------------------------------
# Configuration recovery with the reference
# ---------------------------------------------------------------------------

def flip_probs(occ_cols, n_target, eps=0.01):
    '''Per-column flip probabilities 0->1 and 1->0 of qiskit-addon-sqd.'''
    occ = numpy.asarray(occ_cols, dtype=float)
    ncol = occ.shape[0]

    def p01(ratio, x):
        if ratio == 1.0:
            hi = numpy.full_like(x, eps)
        else:
            slope = (1 - eps) / (1 - ratio)
            hi = x * slope + (1 - slope)
        return numpy.where(x < ratio, x * eps / ratio, hi)

    ratio = n_target / ncol
    return (numpy.clip(p01(ratio, occ), 0.0, 1.0),
            numpy.clip(p01(1 - ratio, 1 - occ), 0.0, 1.0))


def _half_to_string(half):
    norb = half.shape[0]
    s = 0
    for c in numpy.flatnonzero(half):
        s |= 1 << (norb - 1 - int(c))
    return s


def _string_to_half(s, norb):
    return numpy.array([(s >> (norb - 1 - c)) & 1 for c in range(norb)], dtype=bool)


class _HalfFixer:
    '''Repairs half bitstrings with the mixture lam1 P_occ + lam2 P_ref.
    The distribution over flip sets is cached per distinct half (one
    random draw per half, so the random stream is unchanged).'''

    def __init__(self, p01, p10, n_target, ref, strength, floor, lam1, lam2):
        self.p01, self.p10, self.n_target = p01, p10, n_target
        self.ref, self.strength, self.floor = ref, strength, floor
        self.lam1, self.lam2 = lam1, lam2
        self.cache = {}

    def _distribution(self, half):
        norb = half.shape[0]
        diff = int(half.sum()) - self.n_target
        grow = diff < 0
        base = _half_to_string(half)
        flippable = [c for c in range(norb) if (grow and not half[c]) or (not grow and half[c])]
        combos = list(combinations(flippable, abs(diff)))
        arr = numpy.array(combos, dtype=numpy.int64).reshape(-1, abs(diff))
        occ_w = numpy.where(half, self.p10, self.p01)[arr].prod(axis=1)
        masks = numpy.left_shift(1, norb - 1 - arr).sum(axis=1)
        ref_w = numpy.array([(self.ref.get(base ^ int(m), self.floor) + 1e-12) ** self.strength
                             for m in masks])
        parts = [(lam, w / w.sum()) for lam, w in ((self.lam1, occ_w), (self.lam2, ref_w))
                 if lam > 0.0 and w.sum() > 0.0]
        if len(parts) == 0:
            best = min(self.ref.keys(), key=lambda s: bin(s ^ base).count('1'))
            return combos, None, _string_to_half(best, norb)
        total = sum(lam * w for lam, w in parts) / sum(lam for lam, _ in parts)
        return combos, total / total.sum(), None

    def __call__(self, half, rng):
        if int(half.sum()) == self.n_target:
            return half
        key = half.tobytes()
        if key not in self.cache:
            self.cache[key] = self._distribution(half)
        combos, p, fixed = self.cache[key]
        if p is None:
            return fixed
        new = half.copy()
        new[list(combos[rng.choice(len(combos), p=p)])] ^= True
        return new


def recover_rows(raw_bitstrings, raw_probs, occupancies, nelec, references, strength, floor,
                 lam1, lam2, rng):
    '''Repair every half with the wrong particle number (the other half is
    kept).  Returns (rows, merged probabilities, number of repaired halves).'''
    n_alpha, n_beta = nelec
    norb = raw_bitstrings.shape[1] // 2
    pa = flip_probs(numpy.asarray(occupancies[0], dtype=float)[::-1], n_alpha)
    pb = flip_probs(numpy.asarray(occupancies[1], dtype=float)[::-1], n_beta)
    fix_a = _HalfFixer(*pa, n_alpha, references['alpha'], strength, floor, lam1, lam2)
    fix_b = _HalfFixer(*pb, n_beta, references['beta'], strength, floor, lam1, lam2)
    merged = {}
    n_fixed = 0
    for row in range(len(raw_bitstrings)):
        bits = numpy.asarray(raw_bitstrings[row], dtype=bool)
        hb, ha = bits[:norb], bits[norb:]
        if int(hb.sum()) != n_beta:
            hb = fix_b(hb, rng)
            n_fixed += 1
        if int(ha.sum()) != n_alpha:
            ha = fix_a(ha, rng)
            n_fixed += 1
        key = numpy.concatenate([hb, ha]).tobytes()
        merged[key] = merged.get(key, 0.0) + float(raw_probs[row])
    matrix = numpy.array([numpy.frombuffer(k, dtype=bool) for k in merged])
    probs = numpy.array(list(merged.values()), dtype=float)
    return matrix, probs / probs.sum(), n_fixed


# ---------------------------------------------------------------------------
# Subspace bookkeeping
# ---------------------------------------------------------------------------

def _keep_first(strings):
    strings = numpy.asarray(strings, dtype=numpy.int64)
    if len(strings) == 0:
        return strings
    _, first = numpy.unique(strings, return_index=True)
    first.sort()
    return strings[first]


def _spin_strings(samples, norb):
    '''Alpha and beta strings of the rows, most frequent first.'''
    if len(samples) == 0:
        return numpy.array([], dtype=numpy.int64), numpy.array([], dtype=numpy.int64)
    sa, ca = numpy.unique(bitstring_matrix_to_integers(samples[:, norb:]), return_counts=True)
    sb, cb = numpy.unique(bitstring_matrix_to_integers(samples[:, :norb]), return_counts=True)
    return (numpy.asarray(sa[numpy.argsort(ca)[::-1]], dtype=numpy.int64),
            numpy.asarray(sb[numpy.argsort(cb)[::-1]], dtype=numpy.int64))


def _both_sure(matrix, norb, sure_a, sure_b):
    if len(matrix) == 0:
        return numpy.zeros(0, dtype=bool)
    ia = bitstring_matrix_to_integers(matrix[:, norb:])
    ib = bitstring_matrix_to_integers(matrix[:, :norb])
    return numpy.array([(int(a) in sure_a) and (int(b) in sure_b) for a, b in zip(ia, ib)],
                       dtype=bool)


def carryover(sci_state, threshold):
    '''Strings of determinants with |c| > threshold, by decreasing marginal weight.'''
    amp = numpy.asarray(sci_state.amplitudes)
    absv = numpy.abs(amp.reshape(-1))
    idx = numpy.argsort(absv)
    idx = idx[numpy.searchsorted(absv, threshold, sorter=idx):]
    ia, ib = numpy.divmod(idx, amp.shape[1])
    ia, ib = numpy.unique(ia), numpy.unique(ib)
    sa = numpy.asarray(sci_state.ci_strs_a)[ia]
    sb = numpy.asarray(sci_state.ci_strs_b)[ib]
    wa = numpy.sum(numpy.abs(amp[ia]) ** 2, axis=1)
    wb = numpy.sum(numpy.abs(amp[:, ib]) ** 2, axis=0)
    return sa[numpy.argsort(wa)[::-1]], sb[numpy.argsort(wb)[::-1]]


def hf_weight(sci_state, n_alpha, n_beta):
    '''|c_HF|^2 / |c|^2 in the subspace (0 when HF is absent).'''
    sa = numpy.asarray(sci_state.ci_strs_a, dtype=numpy.int64)
    sb = numpy.asarray(sci_state.ci_strs_b, dtype=numpy.int64)
    ia = numpy.where(sa == (1 << int(n_alpha)) - 1)[0]
    ib = numpy.where(sb == (1 << int(n_beta)) - 1)[0]
    if len(ia) == 0 or len(ib) == 0:
        return 0.0
    amp = numpy.asarray(sci_state.amplitudes)
    return float(abs(amp[ia[0], ib[0]]) ** 2 / max(float(numpy.sum(numpy.abs(amp) ** 2)), 1e-300))


def hf_weight_meanfield(occupancies, n_alpha, n_beta):
    '''Mean-field estimate of the HF weight from the occupancies.'''
    w = 1.0
    for occ, n in ((occupancies[0], n_alpha), (occupancies[1], n_beta)):
        occ = numpy.clip(numpy.asarray(occ, dtype=float), 0.0, 1.0)
        w *= float(numpy.prod(occ[:int(n)]) * numpy.prod(1.0 - occ[int(n):]))
    return w


# ---------------------------------------------------------------------------
# Evidence for phase II
# ---------------------------------------------------------------------------

def _pt1_from_sigma(psi, sigma, hdiag, in_space, strs_a, strs_b, form, floor=1e-6):
    e_var = float(numpy.dot(psi.ravel(), sigma.ravel()))
    first = numpy.logical_and(~in_space, numpy.abs(sigma) > 1e-14)
    v = sigma[first]
    delta = hdiag[first] - e_var
    if form == '2x2':
        root = numpy.sqrt(delta ** 2 / 4.0 + v ** 2)
        e_d = numpy.where(delta >= 0.0, -v ** 2 / (delta / 2.0 + root), delta / 2.0 - root)
        r2 = (e_d / v) ** 2
        weight = r2 / (1.0 + r2)
    elif form == 'en':
        den = -delta
        den[numpy.abs(den) < floor] = -floor
        e_d = v ** 2 / den
        weight = (v / den) ** 2
    else:
        raise ValueError(f'pt1_form must be 2x2 or en, got {form!r}')
    c1 = numpy.zeros(sigma.shape)
    c1[first] = weight
    return dict(e_var=e_var, e_pt2=float(numpy.sum(e_d)), strings_a=strs_a, strings_b=strs_b,
                w_a=numpy.sum(psi ** 2, axis=1), w_b=numpy.sum(psi ** 2, axis=0),
                m_a=numpy.sum(c1, axis=1), m_b=numpy.sum(c1, axis=0))


def pt1_evidence(sci_state, h1, h2, norb, nelec, cand_sel, cand_cut, form='2x2'):
    '''First-order weights of the strings connected to Psi.

    The candidate space (A u A') x (B u B') is that of
    ``selected_ci.enlarge_space`` (|h| |c_row| > cand_sel); sigma = H Psi is
    exact there.'''
    nelec = (int(nelec[0]), int(nelec[1]))
    sa = numpy.asarray(sci_state.ci_strs_a, dtype=numpy.int64)
    sb = numpy.asarray(sci_state.ci_strs_b, dtype=numpy.int64)
    amp = numpy.real(numpy.asarray(sci_state.amplitudes))
    myci = selected_ci.SelectedCI()
    myci.select_cutoff = float(cand_sel)
    myci.ci_coeff_cutoff = float(cand_cut)
    h2e = direct_spin1.absorb_h1e(h1, h2, norb, nelec, 0.5)
    big = myci.enlarge_space(selected_ci._as_SCIvector(amp, (sa, sb)), h2e, norb, nelec)
    ca = numpy.unique(numpy.concatenate((sa, numpy.asarray(big._strs[0], dtype=numpy.int64))))
    cb = numpy.unique(numpy.concatenate((sb, numpy.asarray(big._strs[1], dtype=numpy.int64))))
    rows = numpy.searchsorted(ca, sa)
    cols = numpy.searchsorted(cb, sb)
    psi = numpy.zeros((len(ca), len(cb)))
    psi[numpy.ix_(rows, cols)] = amp
    psi /= numpy.linalg.norm(psi)
    in_space = numpy.zeros(psi.shape, dtype=bool)
    in_space[numpy.ix_(rows, cols)] = True
    sigma = numpy.asarray(selected_ci.contract_2e(
        h2e, selected_ci._as_SCIvector(psi, (ca, cb)), norb, nelec)).reshape(psi.shape)
    hdiag = numpy.asarray(selected_ci.make_hdiag(h1, h2, (ca, cb), norb, nelec)).reshape(psi.shape)
    info = _pt1_from_sigma(psi, sigma, hdiag, in_space, ca, cb, form)
    info['n_cand'] = (len(ca), len(cb))
    return info


def prior_evidence(sci_state, energy):
    '''Marginal weights of the subspace strings only (no outside evidence).'''
    amp2 = numpy.abs(numpy.asarray(sci_state.amplitudes)) ** 2
    tot = max(float(amp2.sum()), 1e-300)
    sa = numpy.asarray(sci_state.ci_strs_a, dtype=numpy.int64)
    sb = numpy.asarray(sci_state.ci_strs_b, dtype=numpy.int64)
    return dict(e_var=float(energy), e_pt2=0.0, strings_a=sa, strings_b=sb,
                w_a=amp2.sum(axis=1) / tot, w_b=amp2.sum(axis=0) / tot,
                m_a=numpy.zeros(len(sa)), m_b=numpy.zeros(len(sb)))


def certainty(info, tau, pt1_trust, references, prior_trust):
    '''q(s) = max(w/(w+tau), pt1_trust m/(m+tau), prior_trust pi^2/(pi^2+tau)).
    Returns {'alpha': (strings, q, w, m, q_ref), 'beta': ...}.'''
    out = {}
    for label, k in (('alpha', 'a'), ('beta', 'b')):
        strings = numpy.asarray(info['strings_' + k], dtype=numpy.int64)
        w = numpy.asarray(info['w_' + k], dtype=float)
        m = numpy.asarray(info['m_' + k], dtype=float)
        q = numpy.maximum(w / (w + tau), pt1_trust * m / (m + tau))
        q_ref = numpy.zeros(len(strings))
        ref = references[label]
        if len(ref) > 0 and prior_trust > 0.0:
            index = {int(s): i for i, s in enumerate(strings)}
            xs, xq = [], []
            for s, pi in ref.items():
                qr = prior_trust * pi ** 2 / (pi ** 2 + tau)
                i = index.get(int(s))
                if i is None:
                    xs.append(int(s))
                    xq.append(qr)
                else:
                    q_ref[i] = qr
            q = numpy.maximum(q, q_ref)
            if xs:
                strings = numpy.concatenate((strings, numpy.array(xs, dtype=numpy.int64)))
                q = numpy.concatenate((q, xq))
                q_ref = numpy.concatenate((q_ref, xq))
                w = numpy.concatenate((w, numpy.zeros(len(xs))))
                m = numpy.concatenate((m, numpy.zeros(len(xs))))
        keep = q > 0.0
        out[label] = (strings[keep], q[keep], w[keep], m[keep], q_ref[keep])
    return out


def _stir_channel(data_matrix, data_probs, proposals, norb, n_copies, rng):
    '''Every proposal t (spin s) replaces the spin-s half of n_copies data
    rows drawn with the measured probabilities; weight q_t / n_copies.'''
    rows = {}
    if len(data_matrix) == 0:
        return numpy.zeros((0, 2 * norb), dtype=bool), numpy.zeros(0)
    for label, (strings, q) in proposals.items():
        if len(strings) == 0:
            continue
        src = rng.choice(len(data_matrix), size=(len(strings), n_copies), p=data_probs)
        for k in range(len(strings)):
            half = _string_to_half(int(strings[k]), norb)
            for j in range(n_copies):
                row = data_matrix[src[k, j]].copy()
                if label == 'alpha':
                    row[norb:] = half
                else:
                    row[:norb] = half
                key = row.tobytes()
                rows[key] = rows.get(key, 0.0) + float(q[k]) / n_copies
    if len(rows) == 0:
        return numpy.zeros((0, 2 * norb), dtype=bool), numpy.zeros(0)
    return (numpy.array([numpy.frombuffer(k, dtype=bool) for k in rows]),
            numpy.array(list(rows.values()), dtype=float))


def _draw_rows(matrix, weights, n_draw, rng):
    nz = numpy.flatnonzero(weights > 0)
    if n_draw <= 0 or len(nz) == 0:
        return matrix[:0]
    if n_draw >= len(nz):
        return matrix[nz]
    p = weights[nz] / weights[nz].sum()
    return matrix[rng.choice(nz, size=n_draw, replace=False, p=p)]


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

class OBDFGuideSQD(lib.StreamObject):
    '''Two-phase OBDF-guided SQD.

    Attributes:
        phase2 : str
            'prior' (reference only outside the subspace) or 'pt1' (2x2
            first-order evidence on the candidate space plus the reference).
        samples_per_batch, num_batches : int
        lam1, lam2 : float
            Weights of the occupancy and reference terms in the recovery;
            lam2 is scaled by the HF weight while the reference is T.HF.
        ref0 : str
            Reference of the first iteration: 'hf' (T.HF) or 'data' (T.Psi_data,
            Psi_data from the valid measured bitstrings; falls back to 'hf'
            when there are none).
    Saved results:
        e_tot, converged, history (one dict per iteration), dim (D_a, D_b),
        sci_state.
    '''

    def __init__(self, obdf=None, phase2='prior', samples_per_batch=1000, num_batches=1, **kwargs):
        self.obdf = obdf
        self.verbose = obdf.verbose if obdf is not None else 0
        self.stdout = obdf.stdout if obdf is not None else None
        self.phase2 = phase2
        self.samples_per_batch = samples_per_batch
        self.num_batches = num_batches
        self.lam1 = 0.2
        self.lam2 = 0.8
        self.strength = 1.0
        self.fix_floor = 1e-4
        self.phase1_min = 1
        self.phase1_max = 3
        self.phase1_dn_tol = 1e-3
        self.phase2_min = 1
        self.phase2_max = 100
        self.sure_tau = 1e-6
        self.sure_q = 0.5
        self.pt1_trust = 1.0
        self.prior_trust = 1.0
        self.q_min = 1e-3
        self.stir_mix = 0.5
        self.stir_copies = 1
        self.carryover_threshold = 1e-5
        self.energy_tol = 1e-5
        self.occupancies_tol = 1e-5
        self.max_iterations = 1000
        self.ref_eps = 1e-5
        self.ref_seed_w = 1e-3
        self.ref_seed_max = 50
        self.ref_seed_steps = 'nelec'
        self.ref0 = 'data'
        self.strw = 'l2'
        self.ref_adapt = 'hf'
        self.ref_pow = 1.0
        self.black_ref = True
        self.pt1_cand_sel = 1e-4
        self.pt1_cand_cut = 1e-5
        self.pt1_form = '2x2'
        self._inputs = None
        for k, v in kwargs.items():
            if not hasattr(self, k):
                raise TypeError(f'unknown option {k}')
            setattr(self, k, v)
        self.e_tot = None
        self.converged = False
        self.history = []
        self.sci_state = None
        self.dim = None

    @classmethod
    def from_inputs(cls, inputs, **kwargs):
        '''Build from a dict with the keys of :func:`obdf_sqd_inputs`.'''
        verbose = kwargs.pop('verbose', 0)
        obj = cls(None, **kwargs)
        obj.verbose = verbose
        obj._inputs = inputs
        return obj

    def inputs(self):
        if self._inputs is None:
            if self.obdf is None:
                raise RuntimeError('No OBDF object or inputs given.')
            self._inputs = obdf_sqd_inputs(self.obdf)
        return self._inputs

    def check_sanity(self):
        if self.phase2 not in ('prior', 'pt1'):
            raise ValueError(f'phase2 must be prior or pt1, got {self.phase2!r}')
        if self.ref0 not in ('hf', 'data'):
            raise ValueError(f'ref0 must be hf or data, got {self.ref0!r}')
        if self.ref_adapt not in ('hf', 'none'):
            raise ValueError(f'ref_adapt must be hf or none, got {self.ref_adapt!r}')
        return self

    def _ref_scale(self, w_hf):
        if self.ref_adapt == 'none':
            return 1.0
        return float(min(max(w_hf, 0.0), 1.0) ** self.ref_pow)

    def kernel(self, bit_array, seed=None):
        '''Run on the measured ``bit_array``; returns the total energy.'''
        self.check_sanity()
        log = logger.new_logger(self)
        inp = self.inputs()
        h1, h2, norb = inp['h1'], inp['h2'], inp['norb']
        na, nb = inp['nelec']
        nelec = (na, nb)
        tables = prior_tables(inp['t2'], inp['t1'], strw=self.strw)
        kept = hf_reference(tables, na, norb, self.ref_eps)
        n_steps = na if self.ref_seed_steps == 'nelec' else int(self.ref_seed_steps)
        spb = self.samples_per_batch

        rng = numpy.random.default_rng(seed)
        raw, raw_p = bit_array_to_arrays(bit_array)
        occs = inp['occupancies']
        w_hf = hf_weight_meanfield(occs, na, nb) if self.ref_adapt == 'hf' else 1.0
        best = current = None
        carry_a = numpy.array([], dtype=numpy.int64)
        carry_b = numpy.array([], dtype=numpy.int64)
        sure_a, sure_b = {}, {}
        empty = (numpy.array([], dtype=numpy.int64), numpy.array([]))
        proposals = {'alpha': empty, 'beta': empty}
        refs = {'alpha': _clean_reference(kept), 'beta': _clean_reference(kept)}
        from_psi = False

        valid_m, valid_p = postselect_by_hamming_right_and_left(raw, raw_p, hamming_right=na,
                                                                 hamming_left=nb)
        self.valid_fraction = float(valid_p.sum() / max(raw_p.sum(), 1e-300)) if len(valid_p) else 0.0
        if self.ref0 == 'data' and valid_m.size:
            rng0 = (numpy.random.default_rng(numpy.random.SeedSequence([int(seed), 20261206]))
                    if isinstance(seed, (int, numpy.integer)) else numpy.random.default_rng(seed))
            sub0 = list(subsample(valid_m, valid_p, samples_per_batch=spb, num_batches=1,
                                  rand_seed=rng0))[0]
            sa0, sb0 = _spin_strings(sub0, norb)
            sa0, sb0 = _keep_first(sa0), _keep_first(sb0)
            res0 = solve_sci_batch([(numpy.sort(sa0), numpy.sort(sb0))], h1, h2, norb, nelec)
            psi0 = min(res0, key=lambda r: r.energy)
            r0, _ = psi_reference(psi0.sci_state, tables, na, norb, self.ref_eps,
                                  self.ref_seed_w, self.ref_seed_max, n_steps)
            refs = {k: _clean_reference(v) for k, v in r0.items()}
            from_psi = True
            log.info('ref0 = data: Psi_data from %d valid rows, %d x %d strings',
                     len(valid_p), len(sa0), len(sb0))

        phase, done1, done2 = 1, 0, 0
        e_hist = []
        self.history = history = []
        self.converged = False
        for _ in range(self.max_iterations):
            rec = {'phase': phase}
            if phase == 1:
                forced_a, forced_b = carry_a, carry_b
            else:
                forced_a = numpy.concatenate((numpy.array(sorted(sure_a, key=lambda s: -sure_a[s]),
                                                          dtype=numpy.int64), carry_a))
                forced_b = numpy.concatenate((numpy.array(sorted(sure_b, key=lambda s: -sure_b[s]),
                                                          dtype=numpy.int64), carry_b))
            guar_a = set(int(s) for s in _keep_first(forced_a))
            guar_b = set(int(s) for s in _keep_first(forced_b))
            fix_refs = refs
            if self.black_ref:
                fix_refs = {}
                for label, g in (('alpha', guar_a), ('beta', guar_b)):
                    red = {s: pi for s, pi in refs[label].items() if s not in g}
                    fix_refs[label] = red if len(red) > 0 else refs[label]

            s_ref = 1.0 if from_psi else self._ref_scale(w_hf)
            lam2 = self.lam2 * s_ref
            lam1 = self.lam1 + self.lam2 * (1.0 - s_ref)
            data_m, data_p, n_fixed = recover_rows(raw, raw_p, occs, nelec, fix_refs, self.strength,
                                                   self.fix_floor, lam1, lam2, rng)
            rec['n_fixed'] = n_fixed
            rec['lam'] = (lam1, lam2)

            ci_strings = []
            if phase == 1:
                for samples in subsample(data_m, data_p, samples_per_batch=spb,
                                         num_batches=self.num_batches, rand_seed=rng):
                    s_a, s_b = _spin_strings(samples, norb)
                    ci_strings.append((numpy.sort(_keep_first(numpy.concatenate((carry_a, s_a)))),
                                       numpy.sort(_keep_first(numpy.concatenate((carry_b, s_b))))))
            else:
                keep = ~_both_sure(data_m, norb, guar_a, guar_b)
                data_m, data_p = data_m[keep], data_p[keep]
                if len(data_p) > 0:
                    data_p = data_p / data_p.sum()
                stir_m, stir_w = _stir_channel(data_m, data_p, proposals, norb, self.stir_copies, rng)
                n_stir = int(round(self.stir_mix * spb)) if len(stir_m) > 0 else 0
                n_stir = min(n_stir, int(numpy.count_nonzero(stir_w > 0)))
                for _b in range(self.num_batches):
                    pick_s = _draw_rows(stir_m, stir_w, n_stir, rng)
                    pick_d = _draw_rows(data_m, data_p, spb - n_stir, rng)
                    samples = (numpy.concatenate((pick_s, pick_d))
                               if len(pick_s) + len(pick_d) > 0 else pick_d)
                    s_a, s_b = _spin_strings(samples, norb)
                    ci_strings.append((numpy.sort(_keep_first(numpy.concatenate((forced_a, s_a)))),
                                       numpy.sort(_keep_first(numpy.concatenate((forced_b, s_b))))))

            results = solve_sci_batch(ci_strings, h1, h2, norb, nelec)
            res = min(results, key=lambda r: r.energy)
            if best is None or res.energy < best.energy:
                best = res
            dn = None
            if current is not None:
                dn = float(numpy.linalg.norm(numpy.ravel(occs) - numpy.ravel(res.orbital_occupancies),
                                             ord=numpy.inf))
            e_hist.append(float(res.energy))
            conv = (dn is not None and len(e_hist) >= 2 and abs(e_hist[-1] - e_hist[-2]) < self.energy_tol
                    and dn < self.occupancies_tol)
            rec['energy'] = float(res.energy) + inp['e_core']
            rec['dim'] = (len(res.sci_state.ci_strs_a), len(res.sci_state.ci_strs_b))
            current = res
            occs = res.orbital_occupancies
            if self.ref_adapt == 'hf':
                w_hf = hf_weight(res.sci_state, na, nb)
            r_psi, n_seed = psi_reference(res.sci_state, tables, na, norb, self.ref_eps,
                                          self.ref_seed_w, self.ref_seed_max, n_steps)
            refs = {k: _clean_reference(v) for k, v in r_psi.items()}
            from_psi = True
            carry_a, carry_b = carryover(res.sci_state, self.carryover_threshold)
            carry_set = {'alpha': set(int(s) for s in carry_a), 'beta': set(int(s) for s in carry_b)}

            do_infer = stop = False
            if phase == 1:
                done1 += 1
                if done1 >= self.phase1_max or conv:
                    do_infer = True
                elif done1 >= self.phase1_min and dn is not None and dn < self.phase1_dn_tol:
                    do_infer = True
            else:
                done2 += 1
                do_infer = True

            if do_infer:
                if self.phase2 == 'prior':
                    info = prior_evidence(res.sci_state, res.energy)
                else:
                    info = pt1_evidence(res.sci_state, h1, h2, norb, nelec, self.pt1_cand_sel,
                                        self.pt1_cand_cut, self.pt1_form)
                cert = certainty(info, self.sure_tau, self.pt1_trust, refs,
                                 self.prior_trust * (1.0 if from_psi else self._ref_scale(w_hf)))
                n_new = 0
                new_prop = {}
                for label, sure in (('alpha', sure_a), ('beta', sure_b)):
                    strings, q, w, m, q_ref = cert[label]
                    is_sure = q >= self.sure_q
                    for s, qs in zip(strings[is_sure], q[is_sure]):
                        if int(s) not in sure:
                            sure[int(s)] = float(qs)
                            n_new += 1
                    cand = numpy.logical_and(~is_sure, q >= self.q_min)
                    cs, cq = strings[cand], q[cand]
                    ok = numpy.array([int(s) not in sure and int(s) not in carry_set[label]
                                      for s in cs], dtype=bool)
                    new_prop[label] = (cs[ok], cq[ok])
                proposals = new_prop
                rec['e_pt2'] = info['e_pt2']
                rec['n_sure'] = (len(sure_a), len(sure_b))
                if phase == 1:
                    phase = 2
                elif done2 >= self.phase2_max:
                    stop = True
                elif done2 >= self.phase2_min and conv and n_new == 0:
                    stop = True
                    self.converged = True
            history.append(rec)
            log.info('SQD iter %3d (phase %d)  E = %.10f  D = %d x %d', len(history), rec['phase'],
                     rec['energy'], *rec['dim'])
            if stop:
                break

        self.e_tot = float(best.energy) + inp['e_core']
        self.sci_state = best.sci_state
        self.dim = (len(best.sci_state.ci_strs_a), len(best.sci_state.ci_strs_b))
        log.note('OBDF-Guide SQD (%s): E = %.12f  D = %d', self.phase2, self.e_tot,
                 self.dim[0] * self.dim[1])
        return self.e_tot


def sqd_baseline(inputs, bit_array, samples_per_batch=1000, num_batches=1, energy_tol=1e-5,
                 occupancies_tol=1e-5, max_iterations=1000, carryover_threshold=1e-5, seed=None):
    '''Original SQD (occupancy-only recovery, qiskit-addon-sqd) on the same
    input; returns (e_tot, D, history of (energy, D)).'''
    hist = []

    def cb(results):
        r = min(results, key=lambda x: x.energy)
        hist.append((float(r.energy) + inputs['e_core'],
                     int(numpy.prod(numpy.shape(r.sci_state.amplitudes)))))

    res = diagonalize_fermionic_hamiltonian(
        inputs['h1'], inputs['h2'], bit_array, samples_per_batch=samples_per_batch,
        norb=inputs['norb'], nelec=inputs['nelec'], num_batches=num_batches,
        energy_tol=energy_tol, occupancies_tol=occupancies_tol, max_iterations=max_iterations,
        initial_occupancies=inputs['occupancies'], carryover_threshold=carryover_threshold,
        callback=cb, seed=seed)
    d = len(res.sci_state.ci_strs_a) * len(res.sci_state.ci_strs_b)
    return float(res.energy) + inputs['e_core'], d, hist


def sci_scan(inputs, cuts, d_stop=None, nroots=4, warm=True):
    '''Classical selected CI (pyscf) over decreasing cut-offs; the lowest root
    with S^2 < 0.5 is kept.  Returns a list of dict(cut, D, E).'''
    from pyscf import ao2mo
    norb, nelec = inputs['norb'], inputs['nelec']
    h1 = numpy.ascontiguousarray(numpy.real(inputs['h1']))
    h2 = ao2mo.restore(1, numpy.real(inputs['h2']), norb)
    rows, ci0 = [], None
    for cut in cuts:
        sci = selected_ci.SCI()
        sci.select_cutoff = sci.ci_coeff_cutoff = float(cut)
        sci.conv_tol = 1e-10
        sci.nroots = nroots
        sci.verbose = 0
        es, cs = sci.kernel(h1, h2, norb, nelec, ci0=ci0 if warm else None, ecore=inputs['e_core'])
        es = numpy.atleast_1d(es)
        cs = list(cs) if isinstance(cs, (list, tuple)) else [cs]
        if warm:
            ci0 = selected_ci._as_SCIvector(numpy.asarray(
                [numpy.asarray(c).reshape(len(c._strs[0]), len(c._strs[1])) for c in cs]), cs[0]._strs)
        pick = None
        for e, c in zip(es, cs):
            if selected_ci.spin_square(c, norb, nelec)[0] < 0.5:
                pick = (float(e), c)
                break
        if pick is None:
            pick = (float(es[0]), cs[0])
        e, c = pick
        d = len(c._strs[0]) * len(c._strs[1])
        rows.append(dict(cut=float(cut), D=d, E=e))
        if d_stop is not None and d >= d_stop:
            break
    return rows


def compare_same_d(rows, d, e):
    '''SCI energy at dimension *d* and SCI dimension at energy *e*
    (interpolated in ln D on the running minimum of the SCI curve).'''
    D = numpy.asarray([r['D'] for r in rows], dtype=float)
    E = numpy.asarray([r['E'] for r in rows], dtype=float)
    o = numpy.argsort(D)
    D, E = D[o], numpy.minimum.accumulate(E[o])
    out = {}
    if len(D) and D[0] <= d <= D[-1]:
        out['e_sci_same_d'] = float(numpy.interp(math.log(d), numpy.log(D), E))
    if len(D) and E[-1] <= e <= E[0]:
        out['d_sci_same_e'] = float(numpy.exp(numpy.interp(e, E[::-1], numpy.log(D)[::-1])))
    return out


def full_space_dim(norb, nelec):
    return cistring.num_strings(norb, nelec[0]) * cistring.num_strings(norb, nelec[1])
