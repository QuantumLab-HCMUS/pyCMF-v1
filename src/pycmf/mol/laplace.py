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
Laplace-transformed, density-fitted opposite-spin MP2 energy and O2BMP2
correlation potential.  EXPERIMENTAL.

For a set of orbitals the opposite-spin second-order energy is

    E_os = sum_{ia (alpha), jb (beta)} (ia|jb)^2 / D_{iajb},
    D_{iajb} = e_i - e_a + e_j - e_b < 0,

which for a closed-shell reference is a single sum over spatial orbitals.
With 1/D = -int_0^inf exp(D t) dt and (ia|jb) = sum_Q B^Q_ia B^Q_jb,

    E_os = -sum_q w_q  sum_{QQ'} P^alpha_{QQ'}(t_q) P^beta_{QQ'}(t_q),
    P_{QQ'}(t) = sum_ia B^Q_ia B^Q'_ia exp((e_i - e_a) t).

The cost is O(n_q N_aux^2 o v) and the (ia|jb) tensor is never formed.

Relation to pyCMF methods: ``c_os * E_os`` is the SOS-MP2 energy.  The first
cycle of O2BMP2 from HF orbitals uses amplitudes scaled by c_os and gives
(2 c_os - c_os^2) E_os.

:func:`correlation_potential` is the same idea for the whole O2BMP2
correlation potential and is used by the self-consistent loop with
``laplace=True``: O(n_q^2 N_aux^2 o v) per cycle against O(N_aux o^2 v^2 +
o^2 v^3) with the amplitudes.  The prefactor n_q^2 N_aux^2 is large, so it
pays off only for large numbers of occupied orbitals.

References:
    J. Almlof, Chem. Phys. Lett. 181, 319 (1991)
    Y. Jung, R. C. Lochan, A. D. Dutoi and M. Head-Gordon,
    J. Chem. Phys. 121, 9793 (2004)
'''

import sys

import numpy
from pyscf import lib
from pyscf.ao2mo import _ao2mo
from pyscf.lib import logger
from scipy.optimize import least_squares
from scipy.special import exprel


def _quad_resid(t, w, x):
    return (numpy.exp(-numpy.outer(x, t)) @ w) * x - 1


def _quad_weights(t, x):
    a = numpy.exp(-numpy.outer(x, t)) * x[:, None]
    return numpy.linalg.lstsq(a, numpy.ones_like(x), rcond=None)[0]


def _quad_extrema(t, w, r, k, ngrid=4000):
    '''2k+1 alternating extrema of the error on [1, r] (end points included),
    refined by golden-section search in log x.'''
    lx = numpy.linspace(0, numpy.log(r), ngrid)
    e = _quad_resid(t, w, numpy.exp(lx))
    idx = [0] + list(numpy.nonzero((e[1:-1] - e[:-2]) * (e[2:] - e[1:-1]) <= 0)[0] + 1) \
        + [ngrid - 1]
    pts = []
    for i in idx:
        if pts and (e[i] > 0) == (e[pts[-1]] > 0):
            if abs(e[i]) > abs(e[pts[-1]]):
                pts[-1] = i
        else:
            pts.append(i)
    while len(pts) > 2 * k + 1:
        pts.pop(0 if abs(e[pts[0]]) < abs(e[pts[-1]]) else -1)
    g = (numpy.sqrt(5) - 1) / 2
    xs = []
    for i in pts:
        if i in (0, ngrid - 1):
            xs.append(lx[i])
            continue
        lo, hi, sgn = lx[i - 1], lx[i + 1], numpy.sign(e[i])
        for _ in range(30):
            c, d = hi - g * (hi - lo), lo + g * (hi - lo)
            fc, fd = _quad_resid(t, w, numpy.exp([c, d])) * sgn
            if fc > fd:
                hi = d
            else:
                lo = c
        xs.append(.5 * (lo + hi))
    return numpy.exp(xs), abs(e).max()


def _quad_remez(t, w, r, k, maxiter=20):
    '''Remez exchange: exponents and weights for which the relative error
    equioscillates at 2k+1 points (the minimax solution).  Returns the best
    (max error, t, w) seen, or None if no alternation set was found.'''
    sgn = (-1.) ** numpy.arange(2 * k + 1)
    xa, emax = _quad_extrema(t, w, r, k)
    best = None
    e = 0.
    for _ in range(maxiter):
        if len(xa) != 2 * k + 1:
            break

        def eqs(q):
            q = numpy.clip(q, -80., 80.)
            return _quad_resid(numpy.exp(q[:k]), numpy.exp(q[k:2 * k]), xa) - sgn * q[-1]

        q0 = numpy.concatenate([numpy.log(t), numpy.log(w), [e]])
        q = least_squares(eqs, q0, method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15,
                          max_nfev=200 * k).x
        t, w, e = numpy.exp(q[:k]), numpy.exp(q[k:2 * k]), q[-1]
        xa, emax = _quad_extrema(t, w, r, k)
        if best is None or emax < best[0]:
            best = (emax, t, w)
        if emax <= abs(e) * (1 + 1e-3):
            break
    return best


# number of least-squares starts tried before the exchange is given up
_QUAD_NSTART = 8


def _quad_equioscillates(t, w, r, k, rtol=1e-2):
    '''Whether the error has 2k+1 alternating extrema of equal size (the
    minimax solution has been reached).'''
    if not (w > 0).all():
        return False
    xa, emax = _quad_extrema(t, w, r, k)
    if len(xa) != 2 * k + 1:
        return False
    e = abs(_quad_resid(t, w, xa))
    return e.min() >= (1 - rtol) * emax


def laplace_quadrature(xmin, xmax, n):
    '''Exponents t and weights w with sum_k w_k exp(-x t_k) ~ 1/x on [xmin, xmax].

    The relative error x sum_k w_k exp(-x t_k) - 1 is made small in the max
    norm.  The fit is done on [1, R], R = xmax/xmin, and scaled.  First the
    exponents are fitted by least squares with the weights eliminated
    (variable projection, the weights being the linear least-squares
    solution for given exponents), starting from logarithmically spaced
    (trapezoid-rule) sets of exponents; then a Remez exchange moves the
    result to the minimax solution, in which the error equioscillates at
    2n+1 points.  The exchange converges only from a least-squares fit that
    already alternates often enough, which depends on R and on rounding, so
    up to ``_QUAD_NSTART`` starts (best first) are tried until the error
    equioscillates.  For R = 42 the max relative error with
    6, 8 and 10 points is 9e-5, 2e-6 and 5e-8 (the former plain least-squares
    fit: 2e-4, 3e-5 and 8e-6).  Without positive weights or when the
    exchange fails, the least-squares result is kept.

    Returns:
        t, w, max_rel_err
    '''
    if xmin <= 0:
        raise ValueError('The Laplace quadrature needs a positive gap.')
    r = max(xmax / xmin, 1. + 1e-8)

    def fit(rr):
        '''Least squares from the best few trapezoid starts, then Remez.'''
        xx = numpy.exp(numpy.linspace(0, numpy.log(rr), 60 * n + 100))

        def res(lt):
            tt = numpy.exp(numpy.clip(lt, -60., 60.))
            return _quad_resid(tt, _quad_weights(tt, xx), xx)

        starts = []
        for a in (.02, .05, .1, .2, .4):
            for b in (1., 2., 4., 8., 16.):
                lt = numpy.linspace(numpy.log(a / rr), numpy.log(b), n)
                starts.append((abs(res(lt)).max(), lt))
        starts.sort(key=lambda z: z[0])
        xf = numpy.exp(numpy.linspace(0, numpy.log(rr), 4000))
        out = None
        for _, lt0 in starts[:_QUAD_NSTART]:
            lt = least_squares(res, lt0, method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15,
                               max_nfev=300 * n).x
            tt = numpy.exp(numpy.clip(lt, -60., 60.))
            ww = _quad_weights(tt, xx)
            cand = (abs(_quad_resid(tt, ww, xf)).max(), tt, ww)
            if (ww > 0).all():
                rem = _quad_remez(tt, ww, rr, n)
                if rem is not None and rem[0] < cand[0]:
                    cand = rem
            if out is None or cand[0] < out[0]:
                out = cand
            if _quad_equioscillates(out[1], out[2], rr, n):
                break
        return out

    best = fit(r)
    err, t, w = best
    order = numpy.argsort(t)
    return t[order] / xmin, w[order] / xmin, err


def cached_quadrature(cache, xmin, xmax, n, log=None, margin=.15):
    ''':func:`laplace_quadrature` on [xmin, xmax], reused while the gaps stay
    inside the range of the last fit.

    A self-consistent loop changes the orbital energies, and with them the
    range of the gaps, at every cycle.  Refitting each time makes the energy
    a non-smooth function of the orbitals (the points move with the range),
    so the orbital gradient would no longer be that of the energy.  The fit
    is therefore made on a range widened by ``margin`` on each side (on a
    logarithmic scale) and kept as long as [xmin, xmax] lies inside it.

    Args:
        cache : dict kept by the caller between calls (None: always refit)
    '''
    if cache is not None:
        c = cache.get(n)
        if c is not None and c[0] <= xmin and xmax <= c[1]:
            return c[2:]
    lo, hi = xmin * (1 - margin), xmax * (1 + margin)
    t, w, err = laplace_quadrature(lo, hi, n)
    if log is not None:
        if err > 1e-4:
            log.warn('Laplace quadrature: max relative error %.1e on [%.3g, %.3g] with %d '
                     'points; increase laplace_nquad.', err, lo, hi, n)
        log.debug('Laplace quadrature: %d points fitted on [%.3g, %.3g], error %.1e',
                  n, lo, hi, err)
    if cache is not None:
        cache[n] = (lo, hi, t, w, err)
    return t, w, err


def natural_aux(b, thresh):
    '''Natural auxiliary functions: the eigenvectors U of W = sum_s B_s B_s^T
    with eigenvalue above ``thresh`` (absolute), and the factors U^T B_s.

    (ia|jb) ~ sum_Q (U^T B)_Q,ia (U^T B)_Q,jb drops the components of the
    auxiliary basis that the occupied-virtual products hardly use; the error
    of (ia|jb) is bounded by the discarded eigenvalues.  M. Kallay,
    J. Chem. Phys. 141, 244113 (2014).  For six waters/cc-pVDZ the
    thresholds 1e-6, 1e-5 and 1e-4 keep 84, 72 and 58% of the functions and
    change E_os by 7e-9, 2e-7 and 3e-6 Ha.

    Args:
        b : one array (naux, ...) per spin channel
    '''
    naux = b[0].shape[0]
    flat = [x.reshape(naux, -1) for x in b]
    w = sum(numpy.dot(x, x.T) for x in flat)
    ev, u = numpy.linalg.eigh(w)
    u = u[:, ev > thresh]
    return [lib.dot(u.T, x).reshape((-1,) + b[i].shape[1:]) for i, x in enumerate(flat)]


def _bov(with_df, c, nocc):
    '''B^Q_ia as a (naux, nocc*nvir) array.'''
    nmo = c.shape[1]
    nvir = nmo - nocc
    out = numpy.empty((with_df.get_naoaux(), nocc * nvir))
    if nocc == 0 or nvir == 0:
        return out
    p0 = 0
    for eri1 in with_df.loop():
        p1 = p0 + eri1.shape[0]
        out[p0:p1] = _ao2mo.nr_e2(eri1, numpy.asarray(c, order='F'),
                                  (0, nocc, nocc, nmo), aosym='s2').reshape(p1 - p0, -1)
        p0 = p1
    return out


def os_energy(with_df, mo_energy, mo_coeff, nocc, nquad=10, verbose=None):
    '''Opposite-spin second-order energy E_os (unscaled).

    Args:
        with_df : PySCF density-fitting object
        mo_energy, mo_coeff, nocc : one entry (closed shell) or two entries
            (alpha, beta) per argument
        nquad : number of quadrature points

    Returns:
        E_os (negative)
    '''
    if len(nocc) == 1:
        mo_energy, mo_coeff, nocc = [mo_energy[0]] * 2, [mo_coeff[0]] * 2, [nocc[0]] * 2
        closed = True
    else:
        closed = False
    eia = [e[:n, None] - e[None, n:] for e, n in zip(mo_energy, nocc)]
    if min(x.size for x in eia) == 0:
        return 0.
    log = logger.new_logger(with_df, verbose)
    emin = -(eia[0].max() + eia[1].max())
    emax = -(eia[0].min() + eia[1].min())
    t, w, err = laplace_quadrature(emin, emax, nquad)
    if err > 1e-4:
        log.warn('Laplace quadrature: max relative error %.1e on [%.3g, %.3g] with %d '
                 'points; increase nquad.', err, emin, emax, nquad)

    b = [_bov(with_df, mo_coeff[0], nocc[0])]
    b.append(b[0] if closed else _bov(with_df, mo_coeff[1], nocc[1]))
    e = 0.
    for tq, wq in zip(t, w):
        p = []
        for s in range(1 if closed else 2):
            bt = b[s] * numpy.exp(eia[s].ravel() * (.5 * tq))
            p.append(numpy.dot(bt, bt.T))
        if closed:
            p.append(p[0])
        e -= wq * numpy.dot(p[0].ravel(), p[1].ravel())
    log.debug('Laplace-DF E_os = %.15g (%d points, quadrature error %.1e)', e, nquad, err)
    return e


def special_pairs(mo_energy, nocc, ncore=None):
    """Occupied-virtual pairs that contain a "special" orbital, per channel.

    For a non-Aufbau determinant some e_i - e_a are positive.  Either the
    virtual orbitals below the highest correlated occupied orbital (e.g. a
    core hole) or the occupied orbitals above the lowest virtual orbital
    (e.g. a Rydberg particle) are made special, whichever choice touches
    fewer pairs.  Without them every e_i - e_a is negative, so the Laplace
    transform of the other denominators exists.  Frozen core orbitals are
    never special.

    Returns:
        one boolean (nocc, nvir) mask per channel
    """
    if ncore is None:
        ncore = [0] * len(nocc)
    out = []
    for e, o, nc in zip(mo_energy, nocc, ncore):
        eo, ev = e[nc:o], e[o:]
        mask = numpy.zeros((o, e.size - o), dtype=bool)
        if eo.size and ev.size and eo.max() > ev.min():
            sv = ev < eo.max()
            so = eo > ev.min()
            if sv.sum() * eo.size <= so.sum() * ev.size:
                mask[nc:, sv] = True
            else:
                mask[nc:][so] = True
        out.append(mask)
    return out


def _explicit_points(b, eia, special, ncore, c_os, shift, naux):
    '''The amplitudes t[ia,jb] = c_os (ia|jb)/(e_ia + e_jb - shift) that touch
    a special pair, as extra factor pairs t = sum_g F^0_g F^1_g^T (weight 1)
    padded to ``naux`` rows: group A, rows special in channel 0 (all columns);
    group B, columns special in channel 1 with rows not special in channel 0.

    Returns:
        [points of channel 0, points of channel 1], each a list of
        (naux, o*v) arrays
    '''
    ov = [m.size for m in special]
    bf = [x.reshape(x.shape[0], -1) for x in b]
    sp = [numpy.flatnonzero(m.ravel()) for m in special]
    act = []
    for s, m in enumerate(special):
        a = numpy.ones(m.shape, dtype=bool)
        a[:ncore[s]] = False
        act.append(a.ravel())
    e = [x.ravel() for x in eia]
    pts = [[], []]

    def add(rows0, rows1):
        # rows0, rows1: (r, ov0), (r, ov1) factor rows of one group
        for r0 in range(0, rows0.shape[0], naux):
            r1 = min(r0 + naux, rows0.shape[0])
            for s, rows in ((0, rows0), (1, rows1)):
                f = numpy.zeros((naux, ov[s]))
                f[:r1 - r0] = rows[r0:r1]
                pts[s].append(f)

    # group A: rows (ia) special in channel 0
    if sp[0].size:
        g = lib.dot(bf[0][:, sp[0]].T, bf[1])
        t = c_os * g / (e[0][sp[0], None] + e[1][None] - shift)
        t[:, ~act[1]] = 0.
        sel = numpy.zeros((sp[0].size, ov[0]))
        sel[numpy.arange(sp[0].size), sp[0]] = 1.
        add(sel, t)
    # group B: columns (jb) special in channel 1, rows normal in channel 0
    if sp[1].size:
        g = lib.dot(bf[1][:, sp[1]].T, bf[0])
        t = c_os * g / (e[1][sp[1], None] + e[0][None] - shift)
        t[:, ~act[0]] = 0.
        t[:, sp[0]] = 0.
        sel = numpy.zeros((sp[1].size, ov[1]))
        sel[numpy.arange(sp[1].size), sp[1]] = 1.
        add(t, sel)
    return pts


def correlation_potential(ints, mo_energy, nocc, fock, c_os, shift=0., bch_order=2,
                          weight=1., ncore=None, nquad=8, verbose=None, quad=None, naf=None,
                          split=None, split_gap=1e-2):
    '''O2BMP2 correlation potential (c_ss = 0) without the amplitudes.

    Same result as :func:`pycmf.mol.bch.correlation_potential` for the
    opposite-spin blocks of :func:`pycmf.core.amplitudes.make_blocks`, up to
    the quadrature error.  Each block (x, y) is kept in factorised form,

        t[ia,jb] = sum_q s_q sum_Q L^q_{Q,ia} R^q_{Q,jb},
        L^q = B^x exp(e^x_ia t_q),  R^q = B^y exp(e^y_jb t_q),
        s_q = -c_os w_q exp(-shift t_q),

    and every contraction of the potential (first order, the Fock-amplitude
    terms of second order and the density intermediates) is done through
    (N_aux, N_aux) matrices such as sum_jb R^q_{Q,jb} R^q'_{Q',jb}.  The cost
    is O(n_q^2 N_aux^2 o v) per cycle; no O(o^2 v^2) array is formed.

    Args:
        ints : :class:`pycmf.mol.integrals.DFInts` updated to the orbitals
        mo_energy, nocc, fock : per channel; ``fock`` is the HF Fock matrix
            in the MO basis
        weight : weight of the constants (2 for a restricted reference)
        ncore : frozen occupied orbitals per channel
        quad : dict that keeps the quadrature between calls
            (:func:`cached_quadrature`)
        naf : threshold of the natural auxiliary functions used in the
            factors (:func:`natural_aux`); None keeps the whole basis
        split : treat the pairs with special orbitals (:func:`special_pairs`)
            with explicit amplitudes; None (default): only when the smallest
            |D| is below ``split_gap`` (non-Aufbau states with a non-negative
            denominator, e.g. core holes).  Exact: the explicit amplitudes
            enter the same factorised contractions as extra points.

    Returns:
        v, c0, rdm  as :func:`pycmf.mol.bch.correlation_potential`
    '''
    if bch_order not in (1, 2):
        raise ValueError('bch_order must be 1 or 2')
    log = logger.new_logger(ints, verbose)
    cput0 = (logger.process_clock(), logger.perf_counter())
    nchan = len(fock)
    nmo = [f.shape[0] for f in fock]
    nvir = [n - o for n, o in zip(nmo, nocc)]
    if ncore is None:
        ncore = [0] * nchan
    c1 = [numpy.zeros((n, n)) for n in nmo]
    r_occ = [numpy.zeros((o, o)) for o in nocc]
    r_vir = [numpy.zeros((v, v)) for v in nvir]
    pairs = [(0, 0)] if nchan == 1 else [(0, 1), (1, 0)]
    if c_os == 0 or any(nocc[s] * nvir[s] == 0 for s in range(nchan)):
        rdm = (r_occ, r_vir) if bch_order == 2 else None
        return [numpy.zeros_like(f) for f in fock], 0., rdm

    eia = [e[:o, None] - e[None, o:] for e, o in zip(mo_energy, nocc)]
    emin = min(-(eia[x].max() + eia[y].max()) for x, y in pairs) + shift
    special = None
    if split or (split is None and emin < split_gap):
        special = special_pairs(mo_energy, nocc, ncore)
        if not any(m.any() for m in special):
            special = None
    if special is not None:
        if nchan == 1:
            raise NotImplementedError('Laplace with non-negative denominators needs an '
                                      'unrestricted reference.')
        # the quadrature only has to cover the pairs without special orbitals
        hi = [numpy.where(m, -numpy.inf, e).max() for e, m in zip(eia, special)]
        lo = [numpy.where(m, numpy.inf, e).min() for e, m in zip(eia, special)]
        emin = min(-(hi[x] + hi[y]) for x, y in pairs) + shift
        emax = max(-(lo[x] + lo[y]) for x, y in pairs) + shift
        log.debug('Laplace: %s special occupied-virtual pairs treated explicitly; '
                  'quadrature on [%.3g, %.3g]', [int(m.sum()) for m in special], emin, emax)
    else:
        emax = max(-(eia[x].min() + eia[y].min()) for x, y in pairs) + shift
    if emin <= 0:
        raise ValueError('The Laplace quadrature needs a positive gap '
                         '(min |D| = %.3g after the split).' % emin)
    tq, wq, err = cached_quadrature(quad, emin, emax, nquad, log)
    sq = -c_os * wq * numpy.exp(-shift * tq)
    naux = ints._bov(0).shape[0]
    b = [ints._bov(s).reshape(naux, nocc[s], nvir[s]) for s in range(nchan)]
    # the first-order term contracts with the full B; the factors may use
    # the natural auxiliary functions
    bfull, naux_full = b, naux
    if naf:
        b = natural_aux(b, naf)
        naux = b[0].shape[0]
        log.debug('Laplace: %d of %d natural auxiliary functions (threshold %g)',
                  naux, naux_full, naf)
    extra = None
    if special is not None:
        # exact integrals (full auxiliary basis), padded to the factor rank
        extra = _explicit_points(bfull, eia, special, ncore, c_os, shift, naux)
    ex = []
    for s in range(nchan):
        x = numpy.exp(eia[s][None] * tq[:, None, None])
        x[:, :ncore[s]] = 0.
        if special is not None:
            x[:, special[s]] = 0.
        # products of these factors would underflow to subnormal numbers,
        # which slow BLAS down by orders of magnitude
        x[x < 1e-50] = 0.
        ex.append(x)

    ovmax = max(o * v for o, v in zip(nocc, nvir))
    mem = max(ints.max_memory - lib.current_memory()[0], 1000) * 1e6 / 8
    # keep the factors of all points if they fit: they are used n_q + 2 times
    nstore = sum(nocc[s] * nvir[s] for s in range(nchan)) * nquad * naux
    stored = None
    if nstore < .4 * mem:
        stored = [(b[s][None] * ex[s][:, None]).reshape(nquad * naux, -1)
                  for s in range(nchan)]
        mem -= nstore
        # a batch then needs only the (naux, naux) products
        qblk = int(min(nquad, max(1, mem * .5 / (naux * 2 * naux))))
    else:
        qblk = int(min(nquad, max(1, mem * .5 / (naux * (4 * ovmax + 2 * naux)))))

    # explicit amplitudes (special pairs) enter as extra points of weight 1
    nextra = 0 if extra is None else len(extra[0])
    npt = nquad + nextra

    def facs(s, q0, q1):
        # factors of points q0..q1 stacked as ((q1 - q0) * naux, o*v);
        # an extra point is always alone in its batch
        if q0 >= nquad:
            return extra[s][q0 - nquad]
        if stored is not None:
            return stored[s][q0 * naux:q1 * naux]
        return (b[s][None] * ex[s][q0:q1, None]).reshape((q1 - q0) * naux, -1)

    def fac(s, q):
        return facs(s, q, q + 1)

    def weight_of(q):
        return sq[q] if q < nquad else 1.

    def batches():
        for q0 in range(0, nquad, qblk):
            q1 = min(q0 + qblk, nquad)
            yield q0, q1, numpy.repeat(sq[q0:q1], naux)
        for q in range(nquad, npt):
            yield q, q + 1, numpy.ones(naux)

    # first order: m^Q_kl = sum_ia B^Q_ia t[ia,kl] and f_ia t[ia,jb]
    m = [None] * nchan
    ft = [numpy.zeros(o * v) for o, v in zip(nocc, nvir)]
    for x, y in pairs:
        bx = bfull[x].reshape(naux_full, -1)
        fov = fock[x][:nocc[x], nocc[x]:].ravel()
        for q0, q1, sw in batches():
            lq, rq = facs(x, q0, q1), facs(y, q0, q1)
            pt = lib.dot(lq, bx.T) * sw[:, None]
            mq = lib.dot(pt.T, rq)
            m[y] = mq if m[y] is None else m[y] + mq
            ft[y] += (lq.dot(fov) * sw).dot(rq)
            pt = mq = lq = rq = None
    c0, c1_1 = ints.first_order_from_m(m, weight)
    m = None
    for s in range(nchan):
        c1[s] += c1_1[s]
        c1[s][:nocc[s], nocc[s]:] += 2 * ft[s].reshape(nocc[s], nvir[s])
    if bch_order == 1:
        v = [(c + c.T) * .25 for c in c1]
        log.timer('Laplace correlation potential', *cput0)
        return v, c0 * .5, None

    # second order, singles-like term: sum_jb t[ia,jb] (f t)_jb
    for x, y in pairs:
        o = nocc[x]
        for q0, q1, sw in batches():
            c1[x][:o, o:] += facs(x, q0, q1).T.dot(
                facs(y, q0, q1).dot(ft[y]) * sw).reshape(o, -1)

    # second order, Fock-amplitude products.  With fv = F_vv t and fo = F_oo t
    # acting on the left pair, d = fv - fo:
    #   c1_y[oo] += t.d (contracted over i,a,b),  c1_y[vv] -= t.d (over i,a,j)
    #   c1_x[oo] += t.fv (over a,j,b),            c1_x[vv] += t.fo (over i,j,b)
    #   r_occ_x, r_vir_x from t.t,                c0 -= weight <t, d>
    # For points p, q: sr = R^q R^p.T and sd = L^q d^p.T are (naux, naux)
    # blocks; yl^p = sum_q s_q sr.T L^q, yr^p = sum_q s_q sd.T R^q, and
    # c0 -= weight sum_p s_p <yr^p, R^p>.
    for x, y in pairs:
        ox, vx, oy, vy = nocc[x], nvir[x], nocc[y], nvir[y]
        foo = fock[x][:ox, :ox]
        fvv = fock[x][ox:, ox:]
        for p in range(npt):
            sp = weight_of(p)
            lp = fac(x, p).reshape(naux, ox, vx)
            rp = fac(y, p)
            lv = numpy.matmul(lp, fvv.T)
            lo = numpy.matmul(foo, lp)
            dp = (lv - lo).reshape(naux, -1)
            yr = numpy.zeros((naux, oy * vy))
            yl = numpy.zeros((naux, ox * vx))
            for q0, q1, sw in batches():
                lq, rq = facs(x, q0, q1), facs(y, q0, q1)
                sd = lib.dot(lq, dp.T)
                sd *= sw[:, None]
                lib.dot(sd.T, rq, 1., yr, 1.)
                sr = lib.dot(rq, rp.T)
                sr *= sw[:, None]
                lib.dot(sr.T, lq, 1., yl, 1.)
                sd = sr = lq = rq = None
            c0 -= weight * sp * numpy.dot(yr.ravel(), rp.ravel())
            yr = yr.reshape(naux, oy, vy)
            rp = rp.reshape(naux, oy, vy)
            c1[y][:oy, :oy] += sp * lib.einsum('Qjb,Qkb->jk', yr, rp)
            c1[y][oy:, oy:] -= sp * lib.einsum('Qjb,Qjd->bd', yr, rp)
            yl = yl.reshape(naux, ox, vx)
            c1[x][:ox, :ox] += sp * lib.einsum('Qia,Qka->ik', yl, lv)
            c1[x][ox:, ox:] += sp * lib.einsum('Qia,Qic->ac', yl, lo)
            r_occ[x] += sp * lib.einsum('Qia,Qka->ik', yl, lp)
            r_vir[x] += sp * lib.einsum('Qia,Qic->ac', yl, lp)

    for s in range(nchan):
        o = nocc[s]
        c1[s][:, :o] -= fock[s][:, :o].dot(r_occ[s].T)
        c1[s][:, o:] -= fock[s][:, o:].dot(r_vir[s])
    v = [(c + c.T) * .5 for c in c1]
    log.debug('Laplace: %d points on [%.3g, %.3g], quadrature error %.1e',
              nquad, emin, emax, err)
    log.timer('Laplace correlation potential', *cput0)
    return v, c0, (r_occ, r_vir)


def _divdiff_exp(x, t):
    '''Divided differences of exp(x t): [(exp(x_i t) - exp(x_k t)) / (x_i - x_k)]_ik,
    t exp(x_i t) on the diagonal, without cancellation or overflow for x <= 0.'''
    d = x[:, None] - x[None, :]
    return t * numpy.exp(numpy.maximum(x[:, None], x[None, :]) * t) * exprel(-abs(d) * t)


def os_lagrangian(b, mo_energy, nocc, c_os=1., nquad=10, verbose=None, quad=None,
                  ncore=None, extra=None):
    '''Opposite-spin MP2 energy, density correction and orbital-gradient
    intermediates of OO-DH (:func:`pycmf.mol.oodh.mp2_lagrangian` with
    c_ss = 0) from Laplace-transformed denominators.

    The orbitals are semicanonical (``mo_energy`` diagonalises the oo and vv
    blocks of the Fock matrix), so the energy

        E_os = -sum_q w_q sum_{ia,jb} (ia|jb)^2 exp(D_iajb t_q)

    depends on the Fock matrix only through exp(F_oo t) and exp(-F_vv t).
    gamma is its exact derivative with respect to F_oo and F_vv, which in the
    semicanonical basis replaces exp(e_i t) by the divided difference
    (exp(e_i t) - exp(e_k t)) / (e_i - e_k); this is -sum t t (oo) and
    +sum t t (vv) of the amplitude code when the quadrature is exact.  The
    gradient is therefore that of the Laplace energy itself, and every term
    is a single sum over the points: O(n_q N_aux^2 o v + n_q N_aux o v (o + v)).

    Args:
        b : per spin, a dict of density-fitted factors 'oo', 'ov' of shape
            (naux, p, q) and 'vv' or the function 'vv_dot' (y -> sum_Qa
            B^Q_ca y^Q_ka) (:class:`pycmf.mol.oodh._Blocks`)
        mo_energy : semicanonical orbital energies per spin
        nocc : occupied orbitals per spin
        verbose : a :class:`pyscf.lib.logger.Logger` or a verbosity level
        quad : dict that keeps the quadrature between calls
            (:func:`cached_quadrature`); the gradient is exact only while
            the quadrature is fixed
        ncore : frozen core orbitals per spin (no amplitude carries them)
        extra : dict; if given, w spans all occupied orbitals and
            extra['gcore'] receives the core-active gradient term, as in
            :func:`pycmf.mol.oodh.mp2_lagrangian`

    Returns:
        e_ss (0), e_os, gamma, w  as :func:`pycmf.mol.oodh.mp2_lagrangian`
    '''
    if ncore is None:
        ncore = [0, 0]
    b_all, nocc_all = b, list(nocc)
    if any(ncore):
        b = [dict(x, ov=x['ov'][:, c:], oo=x['oo'][:, c:, c:]) for x, c in zip(b, ncore)]
        mo_energy = [e[c:] for e, c in zip(mo_energy, ncore)]
        nocc = [n - c for n, c in zip(nocc, ncore)]
    if isinstance(verbose, logger.Logger):
        log = verbose
    else:
        log = logger.Logger(sys.stdout, logger.NOTE if verbose is None else verbose)
    eo = [e[:n] for e, n in zip(mo_energy, nocc)]
    ev = [e[n:] for e, n in zip(mo_energy, nocc)]
    gamma = [(numpy.zeros((o.size,) * 2), numpy.zeros((v.size,) * 2)) for o, v in zip(eo, ev)]
    w = [numpy.zeros((v.size, o.size)) for o, v in zip(eo, ev)]
    if c_os == 0 or any(o.size * v.size == 0 for o, v in zip(eo, ev)):
        if extra is not None:
            extra['gcore'] = [numpy.zeros((c, o.size)) for c, o in zip(ncore, eo)]
            w = [numpy.zeros((v.size, n)) for v, n in zip(ev, nocc_all)]
        return 0., 0., gamma, w
    # the shift mu cancels in every pair (i, a); with it all exponents are <= 0
    mu = [.5 * (o[-1] + v[0]) for o, v in zip(eo, ev)]
    xo = [o - m for o, m in zip(eo, mu)]
    xv = [v - m for v, m in zip(ev, mu)]
    eia = [o[:, None] - v[None, :] for o, v in zip(eo, ev)]
    emin = -(eia[0].max() + eia[1].max())
    emax = -(eia[0].min() + eia[1].min())
    tq, wq, err = cached_quadrature(quad, emin, emax, nquad, log)
    bov = [x['ov'] for x in b]
    naux = bov[0].shape[0]
    # B with the occupied index first, for the oo contractions
    bvo = [numpy.ascontiguousarray(x.transpose(1, 0, 2)).reshape(x.shape[1], -1) for x in bov]
    y = [numpy.zeros_like(x) for x in bov]
    e_os = 0.
    for t, wt in zip(tq, wq):
        p = []
        for s in range(2):
            bt = (bov[s] * numpy.exp(eia[s] * (.5 * t))).reshape(naux, -1)
            # numpy evaluates X X^T with syrk: half the work of a GEMM
            p.append(numpy.dot(bt, bt.T))
        e_os -= wt * numpy.dot(p[0].ravel(), p[1].ravel())
        for s in range(2):
            no, nv = eo[s].size, ev[s].size
            # W = P^other B^s; every term below is W times diagonal factors
            wm = lib.dot(p[1 - s], bov[s].reshape(naux, -1)).reshape(naux, no, nv)
            y[s] -= wt * wm * numpy.exp(eia[s] * t)
            z = wm * numpy.exp(-xv[s] * t)
            z = numpy.ascontiguousarray(z.transpose(1, 0, 2)).reshape(no, -1)
            gamma[s][0][:] -= c_os * wt * _divdiff_exp(xo[s], t) * lib.dot(bvo[s], z.T)
            z = (wm * numpy.exp(xo[s] * t)[:, None]).reshape(-1, nv)
            gamma[s][1][:] -= c_os * wt * _divdiff_exp(-xv[s], t) * -lib.dot(
                bov[s].reshape(-1, nv).T, z)
            wm = z = None
    for s in range(2):
        no, nv = eo[s].size, ev[s].size
        # w1[c,k] = 2 sum_Qa B_Q,ca Y_Q,ka ;  w2[c,k] = 2 sum_Qi B_Q,ik Y_Q,ic
        if 'vv' in b[s]:
            w1 = lib.dot(b[s]['vv'].transpose(1, 0, 2).reshape(nv, -1),
                         y[s].transpose(0, 2, 1).reshape(-1, no))
        else:
            # through the AO integrals, without the naux v^2 factors
            w1 = b[s]['vv_dot'](y[s])
        w2 = lib.dot(y[s].transpose(2, 0, 1).reshape(nv, -1), b[s]['oo'].reshape(-1, no))
        w[s][:] = 2 * c_os * (w1 - w2)
    if extra is not None:
        gcore = []
        for s in range(2):
            c, nv = ncore[s], ev[s].size
            wf = numpy.zeros((nv, nocc_all[s]))
            wf[:, c:] = w[s]
            if c:
                # core columns: only the second term (the core carries no amplitude)
                wf[:, :c] = -2 * c_os * lib.dot(y[s].transpose(2, 0, 1).reshape(nv, -1),
                                                b_all[s]['oo'][:, c:, :c].reshape(-1, c))
            w[s] = wf
            gcore.append(2 * c_os * lib.einsum('Qcb,Qjb->cj', b_all[s]['ov'][:, :c], y[s]))
        extra['gcore'] = gcore
    log.debug('Laplace OO-DH: %d points on [%.3g, %.3g], quadrature error %.1e',
              nquad, emin, emax, err)
    return 0., e_os, gamma, w


def sos_mp2_energy(mp, c_os=None, nquad=10):
    '''SOS-MP2 correlation energy c_os * E_os on the orbitals of ``mp``
    (converged orbitals if available, otherwise the starting orbitals).'''
    if mp.with_df is None:
        raise RuntimeError('Laplace-DF needs density fitting (mp.density_fit()).')
    if c_os is None:
        c_os = mp.c_os
    if mp.mo_energy is not None:
        mo_energy, mo_coeff, nocc = mp._channels()
    else:
        mo_energy, mo_coeff, nocc = mp._init_orbitals()
    return c_os * os_energy(mp.with_df, mo_energy, mo_coeff, nocc, nquad, mp.verbose)
