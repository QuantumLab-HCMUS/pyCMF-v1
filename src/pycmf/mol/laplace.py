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


def laplace_quadrature(xmin, xmax, n):
    '''Exponents t and weights w with sum_k w_k exp(-x t_k) ~ 1/x on [xmin, xmax].

    Least-squares fit of the relative error x sum_k w_k exp(-x t_k) - 1 on a
    logarithmic grid (from the optimize/memory-speed branch).  With 10 points
    the opposite-spin energy is within 2e-7 Ha of DF-MP2 for the test
    molecules; the fit depends slightly on the SciPy version.

    Returns:
        t, w, max_rel_err
    '''
    if xmin <= 0:
        raise ValueError('The Laplace quadrature needs a positive gap.')
    x = numpy.exp(numpy.linspace(numpy.log(xmin), numpy.log(xmax), 300))
    t0 = numpy.exp(numpy.linspace(numpy.log(.3 / xmax), numpy.log(6. / xmin), n))

    def resid(p):
        # bounded exponents keep the trial steps of the fit finite
        p = numpy.clip(p, -60., 60.)
        t, w = numpy.exp(p[:n]), numpy.exp(p[n:])
        return (numpy.exp(-numpy.outer(x, t)) @ w) * x - 1

    w0 = numpy.linalg.lstsq(numpy.exp(-numpy.outer(x, t0)) * x[:, None],
                            numpy.ones_like(x), rcond=None)[0]
    p0 = numpy.concatenate([numpy.log(t0), numpy.log(numpy.abs(w0) + 1e-8)])
    sol = least_squares(resid, p0, method='lm', max_nfev=4000)
    p = numpy.clip(sol.x, -60., 60.)
    return numpy.exp(p[:n]), numpy.exp(p[n:]), abs(resid(p)).max()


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
            p.append(lib.dot(bt, bt.T))
        if closed:
            p.append(p[0])
        e -= wq * numpy.dot(p[0].ravel(), p[1].ravel())
    log.debug('Laplace-DF E_os = %.15g (%d points, quadrature error %.1e)', e, nquad, err)
    return e


def correlation_potential(ints, mo_energy, nocc, fock, c_os, shift=0., bch_order=2,
                          weight=1., ncore=None, nquad=10, verbose=None, quad=None):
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
    emax = max(-(eia[x].min() + eia[y].min()) for x, y in pairs) + shift
    tq, wq, err = cached_quadrature(quad, emin, emax, nquad, log)
    sq = -c_os * wq * numpy.exp(-shift * tq)
    naux = ints._bov(0).shape[0]
    b = [ints._bov(s).reshape(naux, nocc[s], nvir[s]) for s in range(nchan)]
    ex = []
    for s in range(nchan):
        x = numpy.exp(eia[s][None] * tq[:, None, None])
        x[:, :ncore[s]] = 0.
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

    def facs(s, q0, q1):
        # factors of points q0..q1 stacked as ((q1 - q0) * naux, o*v)
        if stored is not None:
            return stored[s][q0 * naux:q1 * naux]
        return (b[s][None] * ex[s][q0:q1, None]).reshape((q1 - q0) * naux, -1)

    def fac(s, q):
        return facs(s, q, q + 1)

    def batches():
        for q0 in range(0, nquad, qblk):
            q1 = min(q0 + qblk, nquad)
            yield q0, q1, numpy.repeat(sq[q0:q1], naux)

    # first order: m^Q_kl = sum_ia B^Q_ia t[ia,kl] and f_ia t[ia,jb]
    m = [None] * nchan
    ft = [numpy.zeros(o * v) for o, v in zip(nocc, nvir)]
    for x, y in pairs:
        bx = b[x].reshape(naux, -1)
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
    # For a point p and a batch of points q, sr = R^q R^p.T and sd = L^q d^p.T
    # are (naux, naux) blocks; yr = sum_q s_q sd.T R^q, yl = sum_q s_q sr.T L^q.
    for x, y in pairs:
        ox, vx, oy, vy = nocc[x], nvir[x], nocc[y], nvir[y]
        foo = fock[x][:ox, :ox]
        fvv = fock[x][ox:, ox:]
        for p in range(nquad):
            lp = fac(x, p).reshape(naux, ox, vx)
            rp = fac(y, p)
            lv = numpy.matmul(lp, fvv.T)
            lo = numpy.matmul(foo, lp)
            dp = (lv - lo).reshape(naux, -1)
            yr = numpy.zeros((naux, oy * vy))
            yl = numpy.zeros((naux, ox * vx))
            for q0, q1, sw in batches():
                lq, rq = facs(x, q0, q1), facs(y, q0, q1)
                sr = lib.dot(rq, rp.T)
                sd = lib.dot(lq, dp.T)
                c0 -= weight * sq[p] * numpy.dot(sw, numpy.einsum('qP,qP->q', sd, sr))
                sd *= sw[:, None]
                sr *= sw[:, None]
                lib.dot(sd.T, rq, 1., yr, 1.)
                lib.dot(sr.T, lq, 1., yl, 1.)
                sd = sr = lq = rq = None
            yr = yr.reshape(naux, oy, vy)
            rp = rp.reshape(naux, oy, vy)
            c1[y][:oy, :oy] += sq[p] * lib.einsum('Qjb,Qkb->jk', yr, rp)
            c1[y][oy:, oy:] -= sq[p] * lib.einsum('Qjb,Qjd->bd', yr, rp)
            yl = yl.reshape(naux, ox, vx)
            c1[x][:ox, :ox] += sq[p] * lib.einsum('Qia,Qka->ik', yl, lv)
            c1[x][ox:, ox:] += sq[p] * lib.einsum('Qia,Qic->ac', yl, lo)
            r_occ[x] += sq[p] * lib.einsum('Qia,Qka->ik', yl, lp)
            r_vir[x] += sq[p] * lib.einsum('Qia,Qic->ac', yl, lp)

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


def os_lagrangian(b, mo_energy, nocc, c_os=1., nquad=10, verbose=None, quad=None):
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
        b : per spin, a dict of density-fitted factors 'oo', 'ov', 'vv' of
            shape (naux, p, q) (:class:`pycmf.mol.oodh._Blocks`)
        mo_energy : semicanonical orbital energies per spin
        nocc : occupied orbitals per spin
        verbose : a :class:`pyscf.lib.logger.Logger` or a verbosity level
        quad : dict that keeps the quadrature between calls
            (:func:`cached_quadrature`); the gradient is exact only while
            the quadrature is fixed

    Returns:
        e_ss (0), e_os, gamma, w  as :func:`pycmf.mol.oodh.mp2_lagrangian`
    '''
    if isinstance(verbose, logger.Logger):
        log = verbose
    else:
        log = logger.Logger(sys.stdout, logger.NOTE if verbose is None else verbose)
    eo = [e[:n] for e, n in zip(mo_energy, nocc)]
    ev = [e[n:] for e, n in zip(mo_energy, nocc)]
    gamma = [(numpy.zeros((o.size,) * 2), numpy.zeros((v.size,) * 2)) for o, v in zip(eo, ev)]
    w = [numpy.zeros((v.size, o.size)) for o, v in zip(eo, ev)]
    if c_os == 0 or any(o.size * v.size == 0 for o, v in zip(eo, ev)):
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
            p.append(lib.dot(bt, bt.T))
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
        w1 = lib.dot(b[s]['vv'].transpose(1, 0, 2).reshape(nv, -1),
                     y[s].transpose(0, 2, 1).reshape(-1, no))
        w2 = lib.dot(y[s].transpose(2, 0, 1).reshape(nv, -1), b[s]['oo'].reshape(-1, no))
        w[s][:] = 2 * c_os * (w1 - w2)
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
