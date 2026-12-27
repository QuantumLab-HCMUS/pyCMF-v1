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
OBDF-guided two-phase sample-based quantum diagonalisation (OBDF-Guide SQD).

Configuration recovery of SQD [1] repairs sampled bitstrings with the wrong
particle number using only the mean orbital occupancies.  OBDF-Guide adds a
reference built from the OBMP2 amplitudes of the downfolded Hamiltonian:

Phase I (burn-in)
    A spin string h with the wrong electron count is replaced by a string t
    with the right count (t a superset of h when electrons are missing, a
    subset when there are too many) drawn from

        P(t|h) = lam1 P_occ(t|h) + lam2 P_ref(t),

    P_occ the product of the per-orbital flip probabilities of SQD and P_ref
    proportional to the reference amplitude pi(t).  The reference is T1/T2 of
    OBMP2 applied to the dominant strings of the current wave function Psi
    (T2.Psi), rebuilt after every diagonalisation.
Phase II (stir)
    Every string receives a certainty
        q = max(w/(w+tau), q_out, pi^2/(pi^2+tau)),
    w its marginal weight in Psi and q_out the first-order evidence from
    outside the subspace ('pt1': 2x2 estimate on the candidate space of
    pyscf.fci.selected_ci; 'prior': none).  Strings with q >= sure_q enter
    the subspace permanently; the others (q >= q_min) are stirred into the
    sample through a second channel that takes a fraction ``stir_mix`` of
    every batch.  Strings of determinants with |c| > carryover_threshold are
    carried over in both phases.

``prior_trust = 0`` removes the reference from both phases (recovery by the
occupancies only, no reference evidence in q); this is the 'pt1np' variant.

The subspace is the product A x B of the alpha and beta strings.  Rows of
measured data are kept as pairs of integers (alpha, beta) with bit p =
orbital p.  Baselines on the same input: :func:`sqd_baseline` (original SQD
of qiskit-addon-sqd), :func:`hamstring_sqd` (CIPSI-EN-SQD [2]) and
:func:`sci_scan` (pyscf selected CI over decreasing cut-offs).

This module is a vectorised rewrite of the reference implementation of
T. N. Tran (``make_two_phase_inferred_sqd``).  The algorithm and its
defaults are those of the production runs (December 2026); the random
stream differs from the reference, so single runs agree only statistically.

Usage::

    >>> mp = pycmf.OBMP2(mf).run()
    >>> ham = pycmf.OBDF(mp, ncas=10, nelecas=6).build()
    >>> from pycmf.qcsolver.sqd import OBDFGuideSQD, uniform_bit_array
    >>> sqd = OBDFGuideSQD(ham, phase2='pt1', samples_per_batch=50)
    >>> e_tot = sqd.kernel(uniform_bit_array(10000, 2 * ham.ncas, seed=86), seed=95)

References:
    [1] J. Robledo-Moreno et al., Sci. Adv. 11, eadu9991 (2025)
    [2] Ham et al., J. Chem. Theory Comput. (2026), doi:10.1021/acs.jctc.6c01125
"""

import math
from functools import lru_cache
from itertools import combinations

import numpy
from pyscf import ao2mo, lib
from pyscf.fci import cistring, direct_spin1, selected_ci
from pyscf.lib import logger

try:
    from qiskit_addon_sqd.counts import (
        bit_array_to_arrays,
        bitstring_matrix_to_integers,
        generate_bit_array_uniform,
    )
    from qiskit_addon_sqd.fermion import SCIState, diagonalize_fermionic_hamiltonian
except ImportError as _err:  # pragma: no cover
    raise ImportError(
        'qcsolver.sqd requires qiskit-addon-sqd.  Install it with:\n  pip install qiskit-addon-sqd'
    ) from _err

INT = numpy.int64


# ---------------------------------------------------------------------------
# Inputs taken from OBMP2 / OBDF
# ---------------------------------------------------------------------------


def active_fock(h1, h2, nocc):
    """Fock matrix of the active Hamiltonian for the closed-shell reference
    occupying the lowest *nocc* orbitals; ``h2`` in chemists' notation."""
    h1 = numpy.asarray(h1)
    h2 = numpy.asarray(h2)
    return (
        h1
        + 2.0 * numpy.einsum('pqkk->pq', h2[:, :, :nocc, :nocc])
        - numpy.einsum('pkkq->pq', h2[:, :nocc, :nocc, :])
    )


def fock_t1(h1, h2, nocc):
    """First-order singles t_ia = F_ia / (F_ii - F_aa) from the Fock matrix of
    the active (OBDF) Hamiltonian."""
    f = active_fock(h1, h2, nocc)
    e = numpy.diag(f).real
    return numpy.asarray(f[:nocc, nocc:]).real / (e[:nocc, None] - e[None, nocc:])


def obdf_sqd_inputs(obdf):
    """Everything OBDF-Guide needs from a restricted OBDF object.

    Returns a dict with h1, h2 (chemists' notation), e_core, norb, nelec,
    t2 (opposite-spin OBMP2 amplitudes t[i,a,j,b] restricted to the active
    space), t1 (from the active Fock matrix) and occupancies (diagonal of
    the correlated OBMP2 density on the active orbitals, rescaled to the
    number of active electrons per spin).
    """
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
    if len(occ_act) != nelec[0] or numpy.any(act[: len(occ_act)] >= nocc):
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
    return dict(
        h1=h1,
        h2=h2,
        e_core=e_core,
        norb=h1.shape[0],
        nelec=nelec,
        t2=t2,
        t1=fock_t1(h1, h2, nelec[0]),
        occupancies=(occ_a, occ_b),
    )


def uniform_bit_array(shots, nbits, seed):
    """Uniformly random bitstrings (the "no circuit" data of SQD tests)."""
    return generate_bit_array_uniform(shots, nbits, rand_seed=seed)


def full_space_dim(norb, nelec):
    return cistring.num_strings(norb, nelec[0]) * cistring.num_strings(norb, nelec[1])


# ---------------------------------------------------------------------------
# Integer strings
# ---------------------------------------------------------------------------


def popcount(x):
    """Number of set bits of non-negative int64 values (SWAR)."""
    x = numpy.asarray(x, dtype=numpy.uint64)
    x = x - ((x >> numpy.uint64(1)) & numpy.uint64(0x5555555555555555))
    x = (x & numpy.uint64(0x3333333333333333)) + ((x >> numpy.uint64(2)) & numpy.uint64(0x3333333333333333))
    x = (x + (x >> numpy.uint64(4))) & numpy.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * numpy.uint64(0x0101010101010101)) >> numpy.uint64(56)).astype(INT)


def _bits(s, norb):
    """(len(s), norb) 0/1 matrix, column p = orbital p."""
    return ((numpy.asarray(s, dtype=INT)[:, None] >> numpy.arange(norb, dtype=INT)) & 1).astype(float)


@lru_cache(maxsize=16)
def _strings(norb, n):
    return numpy.asarray(cistring.make_strings(range(norb), n), dtype=INT)


def bit_array_rows(bit_array, norb):
    """Measured data as (alpha strings, beta strings, probabilities); a row of
    qiskit-addon-sqd is [beta | alpha] with column c = orbital norb-1-c."""
    m, p = bit_array_to_arrays(bit_array)
    return (
        bitstring_matrix_to_integers(m[:, norb:]).astype(INT),
        bitstring_matrix_to_integers(m[:, :norb]).astype(INT),
        numpy.asarray(p, dtype=float),
    )


def merge_rows(a, b, w):
    """Sum the weights of identical (alpha, beta) rows."""
    if len(a) == 0:
        return a, b, w
    pairs, inv = numpy.unique(numpy.stack((a, b), axis=1), axis=0, return_inverse=True)
    return pairs[:, 0], pairs[:, 1], numpy.bincount(inv.ravel(), weights=w)


def _draw(weights, n, rng):
    """Indices of n rows drawn without replacement with the given weights
    (all rows with nonzero weight when n is larger)."""
    nz = numpy.flatnonzero(weights > 0)
    if n <= 0 or len(nz) == 0:
        return nz[:0]
    if n >= len(nz):
        return nz
    return rng.choice(nz, size=n, replace=False, p=weights[nz] / weights[nz].sum())


def _ref_arrays(ref):
    """Sorted keys and values of a reference {string: pi}."""
    if len(ref) == 0:
        return numpy.zeros(0, dtype=INT), numpy.zeros(0)
    k = numpy.fromiter(ref.keys(), dtype=INT, count=len(ref))
    v = numpy.fromiter(ref.values(), dtype=float, count=len(ref))
    o = numpy.argsort(k)
    return k[o], v[o]


def _lookup(keys, query):
    """Position of every query in the sorted keys, -1 when absent."""
    query = numpy.asarray(query, dtype=INT)
    if len(keys) == 0:
        return numpy.full(len(query), -1)
    i = numpy.minimum(numpy.searchsorted(keys, query), len(keys) - 1)
    return numpy.where(keys[i] == query, i, -1)


# ---------------------------------------------------------------------------
# OBDF reference (prior)
# ---------------------------------------------------------------------------


def prior_tables(t2, t1=None, strw='l2', decimals=10):
    """Amplitude tables of the reference.

    s1[h,p]          single step h -> p of one spin string: the l2 norm over
                     the partner excitation (strw='l2') or the largest partner
                     amplitude (strw='max'), combined with |t1|
    tss[h,p,h',p']   same-spin pair |t[h,p,h',p'] - t[h,p',h',p]|
    """
    t2 = numpy.asarray(t2, dtype=float)
    if strw == 'l2':
        s1 = numpy.minimum(numpy.sqrt(numpy.sum(t2**2, axis=(2, 3))), 1.0)
    elif strw == 'max':
        s1 = numpy.max(numpy.abs(t2), axis=(2, 3))
    else:
        raise ValueError(f'strw must be l2 or max, got {strw!r}')
    if t1 is not None:
        s1 = numpy.maximum(s1, numpy.abs(numpy.asarray(t1, dtype=float)))
    tss = numpy.abs(t2 - t2.transpose(0, 3, 2, 1))
    return numpy.round(s1, decimals), numpy.round(tss, decimals)


def _best_split(holes, particles, s1, tss, memo):
    """Largest product of amplitudes that pairs holes with particles in
    singles (1h1p) and same-spin doubles (2h2p)."""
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
            best = max(best, a * _best_split(rest, particles[:k] + particles[k + 1 :], s1, tss, memo))
    for m, h1 in enumerate(rest):
        rest2 = rest[:m] + rest[m + 1 :]
        for k1, k2 in combinations(range(len(particles)), 2):
            a = tss[h0, particles[k1], h1, particles[k2]]
            if a > 0.0:
                left = particles[:k1] + particles[k1 + 1 : k2] + particles[k2 + 1 :]
                best = max(best, a * _best_split(rest2, left, s1, tss, memo))
    memo[key] = best
    return best


def string_prior(s, nocc, norb, s1, tss, memo):
    """Reference amplitude of the spin string *s* relative to Hartree-Fock."""
    holes = tuple(i for i in range(nocc) if not (s >> i) & 1)
    particles = tuple(p - nocc for p in range(nocc, norb) if (s >> p) & 1)
    if len(holes) != len(particles):
        return 0.0
    return _best_split(holes, particles, s1, tss, memo)


def hf_reference(tables, nocc, norb, eps):
    """{string: pi} of every string with reference amplitude >= eps (the
    OBMP2 wave function Phi_0 + T Phi_0), grown level by level from HF."""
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
                    child = s ^ (1 << i) ^ (1 << p)
                    if (s >> p) & 1 or child in kept or child in new:
                        continue
                    pi = string_prior(child, nocc, norb, s1, tss, memo)
                    if pi >= eps:
                        new[child] = pi
        if len(new) == 0:
            break
        kept.update(new)
        frontier = sorted(new)
    return kept


def _excitation_masks(nocc, norb, s1, tss):
    """XOR masks and amplitudes of the steps of A = T - T^+ (singles and
    same-spin doubles between the HF occupied and virtual blocks), as four
    groups (occupied-low, empty-high, amplitude) for the vectorised walk."""
    singles = [
        ((1 << i), (1 << p), s1[i, p - nocc])
        for i in range(nocc)
        for p in range(nocc, norb)
        if s1[i, p - nocc] > 0.0
    ]
    doubles = [
        ((1 << i) | (1 << j), (1 << p) | (1 << q), tss[i, p - nocc, j, q - nocc])
        for i, j in combinations(range(nocc), 2)
        for p, q in combinations(range(nocc, norb), 2)
        if tss[i, p - nocc, j, q - nocc] > 0.0
    ]
    steps = singles + doubles
    if not steps:
        return numpy.zeros(0, dtype=INT), numpy.zeros(0, dtype=INT), numpy.zeros(0)
    lo, hi, amp = zip(*steps)
    return numpy.asarray(lo, dtype=INT), numpy.asarray(hi, dtype=INT), numpy.asarray(amp)


def psi_reference(sci_state, tables, nocc, norb, eps, seed_w, seed_max, n_steps, masks=None):
    """T1/T2 of OBMP2 applied to the dominant strings of Psi.

    Seeds are the strings with marginal weight w >= seed_w (at most
    seed_max per spin, pi = sqrt(w)).  A step applies one single or one
    same-spin double of A = T - T^+ (occupied-HF -> virtual-HF or back);
    pi(child) = max over parents of pi(parent) |amplitude|, kept when
    >= eps.  Returns ({'alpha': {s: pi}, 'beta': {s: pi}}, (nseed_a, nseed_b)).
    """
    lo, hi, amp = masks if masks is not None else _excitation_masks(nocc, norb, *tables)
    amp2 = numpy.abs(numpy.asarray(sci_state.amplitudes)) ** 2
    tot = max(float(amp2.sum()), 1e-300)
    hf = (1 << int(nocc)) - 1
    out, n_seed = {}, []
    for label, strs, w in (
        ('alpha', numpy.asarray(sci_state.ci_strs_a, dtype=INT), amp2.sum(axis=1) / tot),
        ('beta', numpy.asarray(sci_state.ci_strs_b, dtype=INT), amp2.sum(axis=0) / tot),
    ):
        order = numpy.argsort(w)[::-1][: int(seed_max)]
        order = order[w[order] >= seed_w]
        keys, vals = (
            (strs[order], numpy.sqrt(w[order]))
            if len(order)
            else (numpy.array([hf], dtype=INT), numpy.ones(1))
        )
        n_seed.append(len(keys))
        o = numpy.argsort(keys)
        keys, vals = keys[o], vals[o]
        fk, fv = keys, vals
        for _ in range(int(n_steps)):
            if len(fk) == 0 or len(amp) == 0:
                break
            s = fk[:, None]
            # forward (occupied-low -> empty-high) and backward steps
            fwd = ((s & lo) == lo) & ((s & hi) == 0)
            bwd = ((s & hi) == hi) & ((s & lo) == 0)
            ok = fwd | bwd
            ii, kk = numpy.nonzero(ok)
            child = fk[ii] ^ lo[kk] ^ hi[kk]
            val = fv[ii] * amp[kk]
            keep = val >= eps
            child, val = child[keep], val[keep]
            if len(child) == 0:
                break
            o = numpy.lexsort((-val, child))
            child, val = child[o], val[o]
            first = numpy.ones(len(child), dtype=bool)
            first[1:] = child[1:] != child[:-1]
            child, val = child[first], val[first]
            pos = _lookup(keys, child)
            old = numpy.where(pos >= 0, vals[numpy.maximum(pos, 0)], 0.0)
            better = val > old
            fk, fv = child[better], val[better]
            if len(fk) == 0:
                break
            upd = pos[better] >= 0
            vals = vals.copy()
            vals[pos[better][upd]] = fv[upd]
            keys = numpy.concatenate((keys, fk[~upd]))
            vals = numpy.concatenate((vals, fv[~upd]))
            o = numpy.argsort(keys)
            keys, vals = keys[o], vals[o]
        out[label] = dict(zip(keys.tolist(), vals.tolist()))
    return out, tuple(n_seed)


# ---------------------------------------------------------------------------
# Configuration recovery with the reference
# ---------------------------------------------------------------------------


def flip_probs(occ, n_target, eps=0.01):
    """Per-orbital flip probabilities 0->1 and 1->0 of qiskit-addon-sqd."""
    occ = numpy.asarray(occ, dtype=float)
    ratio = n_target / occ.shape[0]

    def p01(r, x):
        if r == 1.0:
            hi = numpy.full_like(x, eps)
        else:
            slope = (1 - eps) / (1 - r)
            hi = x * slope + (1 - slope)
        return numpy.where(x < r, x * eps / r, hi)

    return numpy.clip(p01(ratio, occ), 0.0, 1.0), numpy.clip(p01(1 - ratio, 1 - occ), 0.0, 1.0)


def fix_strings(s, n, occ, ref, strength, floor, lam1, lam2, rng, chunk=4_000_000):
    """Replace every spin string with the wrong electron count by a string
    drawn from lam1 P_occ(t|h) + lam2 P_ref(t) (independent draw per entry).
    Returns (new strings, number of repaired entries)."""
    s = numpy.asarray(s, dtype=INT)
    occ = numpy.asarray(occ, dtype=float)
    norb = len(occ)
    out = s.copy()
    uniq, inv = numpy.unique(s, return_inverse=True)
    inv = inv.ravel()
    bad = numpy.flatnonzero(popcount(uniq) != n)
    if len(bad) == 0:
        return out, 0
    T = _strings(norb, n)
    bt = _bits(T, norb)
    p01, p10 = flip_probs(occ, n)
    logp = [numpy.log(numpy.maximum(p, 1e-300)) for p in (p01, p10)]
    zero = [(p <= 0.0).astype(float) for p in (p01, p10)]
    keys, vals = _ref_arrays(ref)
    pos = _lookup(keys, T)
    r = (numpy.where(pos >= 0, vals[numpy.maximum(pos, 0)], floor) + 1e-12) ** strength
    rows = numpy.flatnonzero(numpy.isin(inv, bad))
    rows = rows[numpy.argsort(inv[rows], kind='stable')]
    row_h = inv[rows]
    step = max(1, chunk // len(T))
    for c0 in range(0, len(bad), step):
        hidx = bad[c0 : c0 + step]
        h = uniq[hidx]
        bh = _bits(h, norb)
        grow = (popcount(h) < n)[:, None]
        valid = numpy.where(grow, (h[:, None] & ~T[None, :]) == 0, (T[None, :] & ~h[:, None]) == 0)
        # sum of log p over the flipped orbitals: T\h (0->1) when growing, h\T (1->0) otherwise
        lsum = numpy.where(
            grow,
            (bt @ logp[0])[None, :] - (bh * logp[0]) @ bt.T,
            (bh @ logp[1])[:, None] - (bh * logp[1]) @ bt.T,
        )
        nzero = numpy.where(
            grow,
            (bt @ zero[0])[None, :] - (bh * zero[0]) @ bt.T,
            (bh @ zero[1])[:, None] - (bh * zero[1]) @ bt.T,
        )
        ok = valid & (nzero < 0.5)
        lsum = numpy.where(ok, lsum, -numpy.inf)
        top = lsum.max(axis=1, keepdims=True)
        w_occ = numpy.where(ok, numpy.exp(lsum - numpy.where(numpy.isfinite(top), top, 0.0)), 0.0)
        w_ref = numpy.where(valid, r[None, :], 0.0)
        num = numpy.zeros(w_occ.shape)
        den = numpy.zeros(len(h))
        for lam, w in ((lam1, w_occ), (lam2, w_ref)):
            sw = w.sum(axis=1)
            inc = (lam > 0.0) & (sw > 0.0)
            num += numpy.where(inc[:, None], lam * w / numpy.where(inc, sw, 1.0)[:, None], 0.0)
            den += numpy.where(inc, lam, 0.0)
        # entries of this chunk
        rr = rows[numpy.searchsorted(row_h, hidx[0]) : numpy.searchsorted(row_h, hidx[-1], side='right')]
        li = numpy.searchsorted(hidx, inv[rr])
        u = rng.random(len(rr))
        has = den[li] > 0.0
        if numpy.any(has):
            cdf = numpy.cumsum(num / numpy.where(den > 0, den, 1.0)[:, None], axis=1)
            cdf /= numpy.where(cdf[:, -1:] > 0, cdf[:, -1:], 1.0)
            flat = (cdf + numpy.arange(len(h))[:, None]).ravel()
            k = numpy.searchsorted(flat, li[has] + u[has], side='right') - li[has] * len(T)
            out[rr[has]] = T[numpy.minimum(k, len(T) - 1)]
        if not numpy.all(has):
            cand = keys if len(keys) else T
            for e in numpy.flatnonzero(~has):
                out[rr[e]] = cand[numpy.argmin(popcount(cand ^ s[rr[e]]))]
    return out, len(rows)


def recover_rows(a, b, p, occupancies, nelec, references, strength, floor, lam1, lam2, rng):
    """Repair every half with the wrong particle number (the other half is
    kept).  Returns (alpha, beta, merged probabilities, repaired halves)."""
    opts = (strength, floor, lam1, lam2, rng)
    fb, nb_fix = fix_strings(b, nelec[1], occupancies[1], references['beta'], *opts)
    fa, na_fix = fix_strings(a, nelec[0], occupancies[0], references['alpha'], *opts)
    ra, rb, w = merge_rows(fa, fb, numpy.asarray(p, dtype=float))
    return ra, rb, w / w.sum(), na_fix + nb_fix


# ---------------------------------------------------------------------------
# Diagonalisation and wave-function analysis
# ---------------------------------------------------------------------------


class SubspaceResult:
    """Ground state in a product subspace (what the driver needs of
    qiskit_addon_sqd.fermion.SCIResult, without the 2-RDM)."""

    def __init__(self, energy, sci_state, orbital_occupancies):
        self.energy = energy
        self.sci_state = sci_state
        self.orbital_occupancies = orbital_occupancies


def solve_subspace(h1, h2, norb, nelec, strs_a, strs_b, ci0=None, tol=None):
    """Lowest root of H in strs_a x strs_b (pyscf kernel_fixed_space); ci0 a
    previous SCIState used as the starting vector when given."""
    sa = numpy.asarray(strs_a, dtype=INT)
    sb = numpy.asarray(strs_b, dtype=INT)
    myci = selected_ci.SelectedCI()
    guess = None
    if ci0 is not None:
        g = numpy.zeros((len(sa), len(sb)))
        ra = _lookup(sa, ci0.ci_strs_a)
        ia = numpy.flatnonzero(ra >= 0)
        rb = _lookup(sb, ci0.ci_strs_b)
        ib = numpy.flatnonzero(rb >= 0)
        g[numpy.ix_(ra[ia], rb[ib])] = numpy.real(numpy.asarray(ci0.amplitudes))[numpy.ix_(ia, ib)]
        if numpy.linalg.norm(g) > 0.5:
            # keep the default (lowest H_DD) guess as well: a warm vector alone can sit in another
            # symmetry sector than the ground state, and Davidson would never leave it
            hdiag = selected_ci.make_hdiag(h1, h2, (sa, sb), norb, nelec)
            cold = myci.get_init_guess((sa, sb), norb, nelec, 1, hdiag)
            vecs = [g.ravel() / numpy.linalg.norm(g)] + [numpy.asarray(c).ravel() for c in cold]
            guess = selected_ci._as_SCIvector(numpy.asarray(vecs).reshape(-1, len(sa), len(sb)), (sa, sb))
    e, vec = selected_ci.kernel_fixed_space(myci, h1, h2, norb, nelec, (sa, sb), ci0=guess, tol=tol)
    dm_a, dm_b = myci.make_rdm1s(vec, norb, nelec)
    state = SCIState(amplitudes=numpy.asarray(vec), ci_strs_a=sa, ci_strs_b=sb, norb=norb, nelec=nelec)
    return SubspaceResult(float(e), state, (numpy.diag(dm_a).copy(), numpy.diag(dm_b).copy()))


def marginal_weights(sci_state):
    amp2 = numpy.abs(numpy.asarray(sci_state.amplitudes)) ** 2
    tot = max(float(amp2.sum()), 1e-300)
    return amp2.sum(axis=1) / tot, amp2.sum(axis=0) / tot


def carryover(sci_state, threshold):
    """Strings of the determinants with |c| > threshold (sorted)."""
    big = numpy.abs(numpy.asarray(sci_state.amplitudes)) > threshold
    return (
        numpy.asarray(sci_state.ci_strs_a, dtype=INT)[big.any(axis=1)],
        numpy.asarray(sci_state.ci_strs_b, dtype=INT)[big.any(axis=0)],
    )


def hf_weight(sci_state, n_alpha, n_beta):
    """|c_HF|^2 / |c|^2 in the subspace (0 when HF is absent)."""
    ia = _lookup(numpy.asarray(sci_state.ci_strs_a, dtype=INT), [(1 << int(n_alpha)) - 1])[0]
    ib = _lookup(numpy.asarray(sci_state.ci_strs_b, dtype=INT), [(1 << int(n_beta)) - 1])[0]
    if ia < 0 or ib < 0:
        return 0.0
    amp = numpy.asarray(sci_state.amplitudes)
    return float(abs(amp[ia, ib]) ** 2 / max(float(numpy.sum(numpy.abs(amp) ** 2)), 1e-300))


def hf_weight_meanfield(occupancies, n_alpha, n_beta):
    """Mean-field estimate of the HF weight from the occupancies."""
    w = 1.0
    for occ, n in ((occupancies[0], n_alpha), (occupancies[1], n_beta)):
        occ = numpy.clip(numpy.asarray(occ, dtype=float), 0.0, 1.0)
        w *= float(numpy.prod(occ[: int(n)]) * numpy.prod(1.0 - occ[int(n) :]))
    return w


# ---------------------------------------------------------------------------
# Evidence for phase II
# ---------------------------------------------------------------------------


def _pt1_from_sigma(psi, sigma, hdiag, in_space, form, floor=1e-6):
    e_var = float(numpy.dot(psi.ravel(), sigma.ravel()))
    first = ~in_space & (numpy.abs(sigma) > 1e-14)
    v = sigma[first]
    delta = hdiag[first] - e_var
    if form == '2x2':
        root = numpy.sqrt(delta**2 / 4.0 + v**2)
        e_d = numpy.where(delta >= 0.0, -(v**2) / (delta / 2.0 + root), delta / 2.0 - root)
        r2 = (e_d / v) ** 2
        weight = r2 / (1.0 + r2)
    elif form == 'en':
        den = -delta
        den[numpy.abs(den) < floor] = -floor
        e_d = v**2 / den
        weight = (v / den) ** 2
    else:
        raise ValueError(f'pt1_form must be 2x2 or en, got {form!r}')
    c1 = numpy.zeros(sigma.shape)
    c1[first] = weight
    return e_var, float(numpy.sum(e_d)), c1


def pt1_evidence(sci_state, h1, h2, norb, nelec, cand_sel, cand_cut, form='2x2', h2e=None):
    """First-order weights of the strings connected to Psi.

    The candidate space (A u A') x (B u B') is that of
    ``selected_ci.enlarge_space`` (|h| |c_row| > cand_sel); sigma = H Psi is
    exact there."""
    sa = numpy.asarray(sci_state.ci_strs_a, dtype=INT)
    sb = numpy.asarray(sci_state.ci_strs_b, dtype=INT)
    amp = numpy.real(numpy.asarray(sci_state.amplitudes))
    myci = selected_ci.SelectedCI()
    myci.select_cutoff = float(cand_sel)
    myci.ci_coeff_cutoff = float(cand_cut)
    if h2e is None:
        h2e = direct_spin1.absorb_h1e(h1, h2, norb, nelec, 0.5)
    big = myci.enlarge_space(selected_ci._as_SCIvector(amp, (sa, sb)), h2e, norb, nelec)
    ca = numpy.union1d(sa, numpy.asarray(big._strs[0], dtype=INT))
    cb = numpy.union1d(sb, numpy.asarray(big._strs[1], dtype=INT))
    rows, cols = numpy.searchsorted(ca, sa), numpy.searchsorted(cb, sb)
    psi = numpy.zeros((len(ca), len(cb)))
    psi[numpy.ix_(rows, cols)] = amp
    psi /= numpy.linalg.norm(psi)
    in_space = numpy.zeros(psi.shape, dtype=bool)
    in_space[numpy.ix_(rows, cols)] = True
    sigma = numpy.asarray(
        selected_ci.contract_2e(h2e, selected_ci._as_SCIvector(psi, (ca, cb)), norb, nelec)
    ).reshape(psi.shape)
    hdiag = numpy.asarray(selected_ci.make_hdiag(h1, h2, (ca, cb), norb, nelec)).reshape(psi.shape)
    e_var, e_pt2, c1 = _pt1_from_sigma(psi, sigma, hdiag, in_space, form)
    return dict(
        e_var=e_var,
        e_pt2=e_pt2,
        strings_a=ca,
        strings_b=cb,
        w_a=numpy.sum(psi**2, axis=1),
        w_b=numpy.sum(psi**2, axis=0),
        m_a=c1.sum(axis=1),
        m_b=c1.sum(axis=0),
        n_cand=(len(ca), len(cb)),
    )


def prior_evidence(sci_state, energy):
    """Marginal weights of the subspace strings only (no outside evidence)."""
    wa, wb = marginal_weights(sci_state)
    sa = numpy.asarray(sci_state.ci_strs_a, dtype=INT)
    sb = numpy.asarray(sci_state.ci_strs_b, dtype=INT)
    return dict(
        e_var=float(energy),
        e_pt2=0.0,
        strings_a=sa,
        strings_b=sb,
        w_a=wa,
        w_b=wb,
        m_a=numpy.zeros(len(sa)),
        m_b=numpy.zeros(len(sb)),
    )


def certainty(info, tau, pt1_trust, references, prior_trust):
    """q(s) = max(w/(w+tau), pt1_trust m/(m+tau), prior_trust pi^2/(pi^2+tau)).
    Returns {'alpha': (strings, q), 'beta': (strings, q)}; strings of the
    reference outside the evidence space carry only the reference term."""
    out = {}
    for label, k in (('alpha', 'a'), ('beta', 'b')):
        strings = numpy.asarray(info['strings_' + k], dtype=INT)
        w = numpy.asarray(info['w_' + k], dtype=float)
        m = numpy.asarray(info['m_' + k], dtype=float)
        q = numpy.maximum(w / (w + tau), pt1_trust * m / (m + tau))
        keys, pis = _ref_arrays(references[label])
        if len(keys) and prior_trust > 0.0:
            qr = prior_trust * pis**2 / (pis**2 + tau)
            o = numpy.argsort(strings)
            pos = _lookup(strings[o], keys)
            inside = pos >= 0
            q[o[pos[inside]]] = numpy.maximum(q[o[pos[inside]]], qr[inside])
            strings = numpy.concatenate((strings, keys[~inside]))
            q = numpy.concatenate((q, qr[~inside]))
        keep = q > 0.0
        out[label] = (strings[keep], q[keep])
    return out


def stir_channel(a, b, p, proposals, n_copies, rng):
    """Every proposal t (spin s) replaces the spin-s half of n_copies data rows
    drawn with the measured probabilities; the row gets weight q_t / n_copies."""
    parts = []
    if len(a) == 0:
        return a[:0], b[:0], numpy.zeros(0)
    for label in ('alpha', 'beta'):
        strs, q = proposals[label]
        if len(strs) == 0:
            continue
        src = rng.choice(len(a), size=(len(strs), n_copies), p=p).ravel()
        new = numpy.repeat(strs, n_copies)
        rows = (new, b[src]) if label == 'alpha' else (a[src], new)
        parts.append((*rows, numpy.repeat(q / n_copies, n_copies)))
    if not parts:
        return a[:0], b[:0], numpy.zeros(0)
    return merge_rows(*(numpy.concatenate(x) for x in zip(*parts)))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


class OBDFGuideSQD(lib.StreamObject):
    """Two-phase OBDF-guided SQD.

    Attributes:
        phase2 : str
            'pt1' (2x2 first-order evidence on the candidate space plus the
            reference) or 'prior' (reference only outside the subspace).
        prior_trust : float
            Weight of the reference evidence; 0 removes the reference from
            both phases ('pt1np').
        samples_per_batch, num_batches : int
        lam1, lam2 : float
            Weights of the occupancy and reference terms in the recovery;
            lam2 is scaled by the HF weight while the reference is T.HF.
        ref0 : str
            Reference of the first iteration: 'hf' (T.HF) or 'data' (T.Psi_data,
            Psi_data from the valid measured bitstrings; falls back to 'hf'
            when there are none).
        warm_start : bool
            Start every diagonalisation from the previous wave function.
    Saved results:
        e_tot, converged, history (one dict per iteration), dim (D_a, D_b),
        sci_state, valid_fraction.
    """

    def __init__(self, obdf=None, phase2='pt1', samples_per_batch=1000, num_batches=1, **kwargs):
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
        self.ref0 = 'hf'
        self.strw = 'l2'
        self.ref_adapt = 'hf'
        self.ref_pow = 1.0
        self.black_ref = True
        self.pt1_cand_sel = 1e-4
        self.pt1_cand_cut = 1e-5
        self.pt1_form = '2x2'
        self.warm_start = True
        self.diag_tol = None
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
        self.valid_fraction = None

    @classmethod
    def from_inputs(cls, inputs, **kwargs):
        """Build from a dict with the keys of :func:`obdf_sqd_inputs`."""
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
        for name, allowed in (
            ('phase2', ('prior', 'pt1')),
            ('ref0', ('hf', 'data')),
            ('ref_adapt', ('hf', 'none')),
            ('pt1_form', ('2x2', 'en')),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f'{name} must be one of {allowed}, got {getattr(self, name)!r}')
        if self.phase2 == 'prior' and self.prior_trust <= 0.0:
            raise ValueError("phase2='prior' needs prior_trust > 0")
        return self

    def _ref_scale(self, w_hf):
        if self.prior_trust <= 0.0:
            return 0.0
        if self.ref_adapt == 'none':
            return 1.0
        return float(min(max(w_hf, 0.0), 1.0) ** self.ref_pow)

    def kernel(self, bit_array, seed=None):
        """Run on the measured ``bit_array``; returns the total energy."""
        self.check_sanity()
        log = logger.new_logger(self)
        inp = self.inputs()
        h1, h2, norb = inp['h1'], inp['h2'], inp['norb']
        na, nb = nelec = tuple(inp['nelec'])
        tables = prior_tables(inp['t2'], inp['t1'], strw=self.strw)
        masks = _excitation_masks(na, norb, *tables)
        kept = {int(s): float(v) for s, v in hf_reference(tables, na, norb, self.ref_eps).items() if v > 0}
        n_steps = na if self.ref_seed_steps == 'nelec' else int(self.ref_seed_steps)
        h2e = direct_spin1.absorb_h1e(h1, h2, norb, nelec, 0.5) if self.phase2 == 'pt1' else None
        spb = self.samples_per_batch

        rng = numpy.random.default_rng(seed)
        raw_a, raw_b, raw_p = bit_array_rows(bit_array, norb)
        occs = inp['occupancies']
        w_hf = hf_weight_meanfield(occs, na, nb) if self.ref_adapt == 'hf' else 1.0
        empty = numpy.zeros(0, dtype=INT)
        best = current = None
        carry_a = carry_b = sure_a = sure_b = empty
        proposals = {'alpha': (empty, numpy.zeros(0)), 'beta': (empty, numpy.zeros(0))}
        refs = {'alpha': kept, 'beta': kept}
        from_psi = False

        valid = (popcount(raw_a) == na) & (popcount(raw_b) == nb)
        self.valid_fraction = float(raw_p[valid].sum() / max(raw_p.sum(), 1e-300))
        if self.ref0 == 'data' and numpy.any(valid):
            rng0 = (
                numpy.random.default_rng(numpy.random.SeedSequence([int(seed), 20261206]))
                if isinstance(seed, (int, numpy.integer))
                else numpy.random.default_rng(seed)
            )
            pick = numpy.flatnonzero(valid)[_draw(raw_p[valid], spb, rng0)]
            psi0 = solve_subspace(h1, h2, norb, nelec, numpy.unique(raw_a[pick]), numpy.unique(raw_b[pick]))
            refs, _ = psi_reference(
                psi0.sci_state,
                tables,
                na,
                norb,
                self.ref_eps,
                self.ref_seed_w,
                self.ref_seed_max,
                n_steps,
                masks,
            )
            from_psi = True
            log.info('ref0 = data: Psi_data from %d valid rows', len(pick))

        phase, done1, done2 = 1, 0, 0
        e_hist = []
        self.history = history = []
        self.converged = False
        t0 = logger.process_clock(), logger.perf_counter()
        for _ in range(self.max_iterations):
            rec = {'phase': phase}
            forced_a = carry_a if phase == 1 else numpy.union1d(sure_a, carry_a)
            forced_b = carry_b if phase == 1 else numpy.union1d(sure_b, carry_b)
            fix_refs = refs
            if self.black_ref:
                fix_refs = {}
                for label, g in (('alpha', forced_a), ('beta', forced_b)):
                    gs = set(g.tolist())
                    red = {s: pi for s, pi in refs[label].items() if s not in gs}
                    fix_refs[label] = red if red else refs[label]
            s_ref = 0.0 if self.prior_trust <= 0.0 else (1.0 if from_psi else self._ref_scale(w_hf))
            lam1 = self.lam1 + self.lam2 * (1.0 - s_ref)
            lam2 = self.lam2 * s_ref
            da, db, dp, rec['n_fixed'] = recover_rows(
                raw_a, raw_b, raw_p, occs, nelec, fix_refs, self.strength, self.fix_floor, lam1, lam2, rng
            )
            rec['lam'] = (lam1, lam2)

            ci_strings = []
            if phase == 1:
                for _b in range(self.num_batches):
                    k = _draw(dp, spb, rng)
                    ci_strings.append((numpy.union1d(carry_a, da[k]), numpy.union1d(carry_b, db[k])))
            else:
                keep = ~(numpy.isin(da, forced_a) & numpy.isin(db, forced_b))
                da, db, dp = da[keep], db[keep], dp[keep]
                if len(dp):
                    dp = dp / dp.sum()
                sa_, sb_, sw = stir_channel(da, db, dp, proposals, self.stir_copies, rng)
                n_stir = min(int(round(self.stir_mix * spb)), int(numpy.count_nonzero(sw > 0)))
                for _b in range(self.num_batches):
                    ks, kd = _draw(sw, n_stir, rng), _draw(dp, spb - n_stir, rng)
                    ci_strings.append(
                        (
                            numpy.union1d(forced_a, numpy.concatenate((sa_[ks], da[kd]))),
                            numpy.union1d(forced_b, numpy.concatenate((sb_[ks], db[kd]))),
                        )
                    )

            guess = current.sci_state if (self.warm_start and current is not None) else None
            res = min(
                (solve_subspace(h1, h2, norb, nelec, sa, sb, guess, self.diag_tol) for sa, sb in ci_strings),
                key=lambda r: r.energy,
            )
            if best is None or res.energy < best.energy:
                best = res
            dn = None
            if current is not None:
                dn = float(numpy.max(numpy.abs(numpy.ravel(occs) - numpy.ravel(res.orbital_occupancies))))
            e_hist.append(res.energy)
            conv = (
                dn is not None
                and abs(e_hist[-1] - e_hist[-2]) < self.energy_tol
                and dn < self.occupancies_tol
            )
            rec['energy'] = res.energy + inp['e_core']
            rec['dim'] = (len(res.sci_state.ci_strs_a), len(res.sci_state.ci_strs_b))
            current = res
            occs = res.orbital_occupancies
            if self.ref_adapt == 'hf':
                w_hf = hf_weight(res.sci_state, na, nb)
            refs, _ = psi_reference(
                res.sci_state,
                tables,
                na,
                norb,
                self.ref_eps,
                self.ref_seed_w,
                self.ref_seed_max,
                n_steps,
                masks,
            )
            from_psi = True
            carry_a, carry_b = carryover(res.sci_state, self.carryover_threshold)

            stop = False
            if phase == 1:
                done1 += 1
                do_infer = (
                    done1 >= self.phase1_max
                    or conv
                    or (done1 >= self.phase1_min and dn is not None and dn < self.phase1_dn_tol)
                )
            else:
                done2 += 1
                do_infer = True
            if do_infer:
                if self.phase2 == 'prior':
                    info = prior_evidence(res.sci_state, res.energy)
                else:
                    info = pt1_evidence(
                        res.sci_state,
                        h1,
                        h2,
                        norb,
                        nelec,
                        self.pt1_cand_sel,
                        self.pt1_cand_cut,
                        self.pt1_form,
                        h2e,
                    )
                cert = certainty(info, self.sure_tau, self.pt1_trust, refs, self.prior_trust)
                n_new = 0
                for label, carry in (('alpha', carry_a), ('beta', carry_b)):
                    strings, q = cert[label]
                    sure = sure_a if label == 'alpha' else sure_b
                    is_sure = q >= self.sure_q
                    new_sure = numpy.setdiff1d(strings[is_sure], sure)
                    n_new += len(new_sure)
                    sure = numpy.union1d(sure, new_sure)
                    cand = ~is_sure & (q >= self.q_min)
                    cand &= ~numpy.isin(strings, sure) & ~numpy.isin(strings, carry)
                    proposals[label] = (strings[cand], q[cand])
                    if label == 'alpha':
                        sure_a = sure
                    else:
                        sure_b = sure
                rec['e_pt2'] = info['e_pt2']
                rec['n_sure'] = (len(sure_a), len(sure_b))
                if phase == 1:
                    phase = 2
                elif done2 >= self.phase2_max:
                    stop = True
                elif done2 >= self.phase2_min and conv and n_new == 0:
                    stop = self.converged = True
            history.append(rec)
            log.info(
                'SQD iter %3d (phase %d)  E = %.10f  D = %d x %d',
                len(history),
                rec['phase'],
                rec['energy'],
                *rec['dim'],
            )
            if stop:
                break

        self.e_tot = best.energy + inp['e_core']
        self.sci_state = best.sci_state
        self.dim = (len(best.sci_state.ci_strs_a), len(best.sci_state.ci_strs_b))
        log.timer('OBDF-Guide SQD', *t0)
        log.note('OBDF-Guide SQD (%s): E = %.12f  D = %d', self.phase2, self.e_tot, self.dim[0] * self.dim[1])
        return self.e_tot


# ---------------------------------------------------------------------------
# Baselines on the same input
# ---------------------------------------------------------------------------


def sqd_baseline(
    inputs,
    bit_array,
    samples_per_batch=1000,
    num_batches=1,
    energy_tol=1e-5,
    occupancies_tol=1e-5,
    max_iterations=1000,
    carryover_threshold=1e-5,
    seed=None,
):
    """Original SQD (occupancy-only recovery, qiskit-addon-sqd) on the same
    input; returns (e_tot, D, history of (energy, D))."""
    hist = []

    def cb(results):
        r = min(results, key=lambda x: x.energy)
        hist.append((float(r.energy) + inputs['e_core'], int(numpy.size(r.sci_state.amplitudes))))

    res = diagonalize_fermionic_hamiltonian(
        inputs['h1'],
        inputs['h2'],
        bit_array,
        samples_per_batch=samples_per_batch,
        norb=inputs['norb'],
        nelec=inputs['nelec'],
        num_batches=num_batches,
        energy_tol=energy_tol,
        occupancies_tol=occupancies_tol,
        max_iterations=max_iterations,
        initial_occupancies=inputs['occupancies'],
        carryover_threshold=carryover_threshold,
        callback=cb,
        seed=seed,
    )
    d = len(res.sci_state.ci_strs_a) * len(res.sci_state.ci_strs_b)
    return float(res.energy) + inputs['e_core'], d, hist


def _pair_index(norb):
    pairs = list(combinations(range(norb), 2))
    return (
        numpy.asarray([(1 << i) | (1 << j) for i, j in pairs], dtype=INT),
        numpy.asarray(pairs, dtype=INT),
    )


def excitations(strs, norb, v_pair=None, eps=0.0, singles_only=False):
    """Same-spin singles of every string and same-spin doubles ij -> ab with
    v_pair[ab, ij] = |(ai|bj) - (aj|bi)| > eps (all doubles when v_pair is
    None).  Returns the sorted new strings (may include strings of strs)."""
    strs = numpy.asarray(strs, dtype=INT)
    if len(strs) == 0:
        return strs
    one = numpy.left_shift(1, numpy.arange(norb, dtype=INT))
    s = strs[:, None, None]
    sgl = s ^ one[None, :, None] ^ one[None, None, :]
    ok = ((s & one[None, :, None]) != 0) & ((s & one[None, None, :]) == 0)
    out = [sgl[ok]]
    if not singles_only:
        pm, _ = _pair_index(norb)
        occ = (strs[:, None] & pm[None, :]) == pm[None, :]
        emp = (strs[:, None] & pm[None, :]) == 0
        for k in range(len(strs)):
            io, iv = numpy.flatnonzero(occ[k]), numpy.flatnonzero(emp[k])
            if len(io) == 0 or len(iv) == 0:
                continue
            new = strs[k] ^ pm[io][None, :] ^ pm[iv][:, None]
            if v_pair is not None:
                new = new[v_pair[numpy.ix_(iv, io)] > eps]
            out.append(new.ravel())
    return numpy.unique(numpy.concatenate(out))


def string_scores(strs_in, ctil, cand, h1, eri, e_var, norb, a_cut, chunk=2_000_000):
    """Delta E_I = (sum_k h_Ik c~_k)^2 / |E - H_II^sigma| of every candidate
    string (Ham et al. eq. 1; same-spin, no fermion sign); 0 for strings
    already in strs_in."""
    strs_in = numpy.asarray(strs_in, dtype=INT)
    cand = numpy.asarray(cand, dtype=INT)
    de = numpy.zeros(len(cand))
    new = ~numpy.isin(cand, strs_in)
    keep = numpy.asarray(ctil) >= a_cut
    K, ck, I = strs_in[keep], numpy.asarray(ctil)[keep], cand[new]
    if len(K) == 0 or len(I) == 0:
        return de
    num = numpy.zeros(len(I))
    log2 = lambda x: numpy.rint(numpy.log2(x.astype(float))).astype(INT)  # noqa: E731
    step = max(1, chunk // len(K))
    for s in range(0, len(I), step):
        Ic = I[s : s + step]
        pc = popcount(Ic[:, None] ^ K[None, :])
        for order in (2, 4):
            ii, kk = numpy.nonzero(pc == order)
            if len(ii) == 0:
                continue
            hole, part = K[kk] & ~Ic[ii], Ic[ii] & ~K[kk]
            if order == 2:
                val = h1[log2(part), log2(hole)]
            else:
                h_lo, p_lo = hole & -hole, part & -part
                i, j, a, b = log2(h_lo), log2(hole ^ h_lo), log2(p_lo), log2(part ^ p_lo)
                val = eri[a, i, b, j] - eri[a, j, b, i]
            num[s : s + step] += numpy.bincount(ii, weights=val * ck[kk], minlength=len(Ic))
    occ = _bits(I, norb)
    jk = numpy.einsum('iijj->ij', eri) - numpy.einsum('ijji->ij', eri)
    h_ii = occ @ numpy.diag(h1) + 0.5 * numpy.einsum('ni,ij,nj->n', occ, jk, occ)
    de[new] = num**2 / numpy.maximum(numpy.abs(e_var - h_ii), 1e-12)
    return de


def _solve_spin_pure(h1, eri, norb, nelec, sa, sb, nroots):
    """Lowest root with |S^2 - S^2_target| < 0.5 among nroots (conv_tol 1e-10)."""
    myci = selected_ci.SelectedCI()
    myci.conv_tol = 1e-10
    nr = int(max(1, min(nroots, len(sa) * len(sb))))
    es, cs = selected_ci.kernel_fixed_space(
        myci, h1, eri, norb, nelec, (sa, sb), nroots=nr, tol=1e-10, max_cycle=200
    )
    es, cs = numpy.atleast_1d(es), (list(cs) if nr > 1 else [cs])
    s = 0.5 * abs(nelec[0] - nelec[1])
    first = None
    for e, c in zip(es, cs):
        c2 = numpy.asarray(c, dtype=float).reshape(len(sa), len(sb))
        s2 = float(selected_ci.spin_square(selected_ci._as_SCIvector(c2, (sa, sb)), norb, nelec)[0])
        first = first or (float(e), c2)
        if abs(s2 - s * (s + 1)) < 0.5:
            return float(e), c2
    return first


def hamstring_sqd(
    inputs,
    bit_array,
    samples_per_batch=1000,
    seed=None,
    seed_iterations=5,
    eps=5e-3,
    eps_en=1e-6,
    a_cut=3e-3,
    max_iterations=9,
    cuts=(),
    cut_iterations=3,
    d_stop=0,
    nroots=3,
    carryover_threshold=1e-5,
    occupancies=None,
):
    """CIPSI-EN-SQD of Ham et al. (one root) on the same data.

    (0) seed: original SQD (``seed_iterations`` iterations, initial
        occupancies ``occupancies`` or those of *inputs*);
    (c) optional scan of decreasing EN cut-offs ``cuts`` (> eps_en), each
        at most ``cut_iterations`` selection steps without the forced singles,
        stopping once D >= d_stop (> 0); gives more points on E(D);
    (1) one broad expansion: all singles and the doubles with
        |(ai|bj) - (aj|bi)| > eps of the strings with c~ >= 1% of max c~;
    (2) selection steps: candidates = singles + doubles of the strings with
        c~ >= a_cut, accepted when Delta E_I > eps_en, plus all singles of the
        max(1%, 10) strings of largest c~; until no string is added or
        max_iterations.
    Returns dict(e_tot, D, history=[(E, D), ...], converged)."""
    norb, nelec = inputs['norb'], tuple(inputs['nelec'])
    h1 = numpy.ascontiguousarray(numpy.real(inputs['h1']))
    eri = numpy.ascontiguousarray(ao2mo.restore(1, numpy.real(inputs['h2']), norb))
    _, pairs = _pair_index(norb)
    v_pair = numpy.abs(
        eri[pairs[:, None, 0], pairs[None, :, 0], pairs[:, None, 1], pairs[None, :, 1]]
        - eri[pairs[:, None, 0], pairs[None, :, 1], pairs[:, None, 1], pairs[None, :, 0]]
    )
    occ0 = inputs['occupancies'] if occupancies is None else occupancies
    res = diagonalize_fermionic_hamiltonian(
        h1,
        eri,
        bit_array,
        samples_per_batch=samples_per_batch,
        norb=norb,
        nelec=nelec,
        num_batches=1,
        energy_tol=0.0,
        occupancies_tol=0.0,
        max_iterations=seed_iterations,
        initial_occupancies=occ0,
        carryover_threshold=carryover_threshold,
        seed=seed,
    )
    strs = [
        numpy.unique(numpy.asarray(res.sci_state.ci_strs_a, dtype=INT)),
        numpy.unique(numpy.asarray(res.sci_state.ci_strs_b, dtype=INT)),
    ]
    hist = []

    def diag():
        e, c = _solve_spin_pure(h1, eri, norb, nelec, strs[0], strs[1], nroots)
        hist.append((e + inputs['e_core'], len(strs[0]) * len(strs[1])))
        return e, numpy.abs(c).max(axis=1), numpy.abs(c).max(axis=0)

    def select(e, ct, eps_k, forced_singles):
        new = []
        for x, c in zip(strs, ct):
            cand = excitations(x[c >= a_cut], norb)
            cand = cand[~numpy.isin(cand, x)]
            add = cand[string_scores(x, c, cand, h1, eri, e, norb, a_cut) > eps_k]
            if forced_singles:
                top = x[numpy.argsort(c)[::-1][: max(math.ceil(0.01 * len(x)), 10)]]
                add = numpy.union1d(add, excitations(top, norb, singles_only=True))
            new.append(numpy.setdiff1d(add, x))
        return new

    e, *ct = diag()
    for eps_k in sorted((c for c in cuts if c > eps_en), reverse=True):
        for _ in range(cut_iterations):
            new = select(e, ct, eps_k, False)
            if sum(map(len, new)) == 0:
                break
            strs = [numpy.union1d(x, n) for x, n in zip(strs, new)]
            e, *ct = diag()
        if d_stop and hist[-1][1] >= d_stop:
            return dict(e_tot=hist[-1][0], D=hist[-1][1], history=hist, converged=False)
    for k, (x, c) in enumerate(zip(strs, ct)):
        src = x[c >= 0.01 * c.max()]
        strs[k] = numpy.union1d(x, excitations(src, norb, v_pair, eps))
    converged = False
    for _ in range(max_iterations):
        e, *ct = diag()
        new = select(e, ct, eps_en, True)
        if sum(map(len, new)) == 0:
            converged = True
            break
        if d_stop and hist[-1][1] >= d_stop:
            break
        strs = [numpy.union1d(x, n) for x, n in zip(strs, new)]
    else:
        diag()
    return dict(e_tot=hist[-1][0], D=hist[-1][1], history=hist, converged=converged)


def sci_scan(inputs, cuts, d_stop=None, nroots=4, warm=True):
    """Classical selected CI (pyscf) over decreasing cut-offs; the lowest root
    with S^2 < 0.5 is kept.  Returns a list of dict(cut, D, E)."""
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
            ci0 = selected_ci._as_SCIvector(
                numpy.asarray([numpy.asarray(c).reshape(len(c._strs[0]), len(c._strs[1])) for c in cs]),
                cs[0]._strs,
            )
        pure = [(float(e), c) for e, c in zip(es, cs) if selected_ci.spin_square(c, norb, nelec)[0] < 0.5]
        e, c = pure[0] if pure else (float(es[0]), cs[0])
        d = len(c._strs[0]) * len(c._strs[1])
        rows.append(dict(cut=float(cut), D=d, E=e))
        if d_stop is not None and d >= d_stop:
            break
    return rows


def compare_same_d(rows, d, e):
    """SCI energy at dimension *d* and SCI dimension at energy *e*
    (interpolated in ln D on the running minimum of the SCI curve)."""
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
