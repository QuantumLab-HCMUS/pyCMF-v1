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
Square-gradient minimization (SGM) of the one-body correlated equations.
EXPERIMENTAL.

The solution of OBMP2, O2BMP2, OBDH, ... is the point where the correlated
Fock matrix is diagonal in the orbitals and its diagonal equals the orbital
energies used in the amplitudes,

    R(C, e) = { Fbar_pq (p < q),  Fbar_pp - e_p } = 0.

The DIIS loop reaches it by diagonalising Fbar and occupying the new orbitals
(Aufbau, MOM or IMOM).  For excited determinants this step can swap
occupied and virtual orbitals, oscillate or collapse to a lower state.  Here
instead the merit function

    Phi = 1/2 |R|^2

is driven to zero by an inexact Newton-Krylov method with a backtracking line
search on Phi.  This is the square-gradient idea of Hait and Head-Gordon
(converge to the stationary point closest to the start rather than descend in
energy) carried over to methods whose energy is not stationary in the
orbitals: R is not the gradient of an energy, so its Jacobian J is not
symmetric, and the Newton direction d = -J^{-1} R, which is always a descent
direction of Phi (grad Phi . d = -|R|^2), replaces the L-BFGS step on |grad E|^2.

Variables: per channel the orbitals are C exp(K) (K antisymmetric, all
pairs p < q) and the orbital energies e + de.  J v is a forward difference of
R (one ``mp.build`` per Krylov vector); GMRES is preconditioned with the
diagonal of J for a diagonal Fock matrix, dFbar_pq/dK_pq = e_p - e_q and
d(Fbar_pp - e_p)/de_p = -1.  After every accepted step the new orbitals
become the reference (K = 0).  The occupied space is the first ``nocc``
orbitals throughout; no occupation is reassigned.

References:
    D. Hait and M. Head-Gordon, J. Chem. Theory Comput. 16, 1699 (2020)
    D. A. Knoll and D. E. Keyes, J. Comput. Phys. 193, 357 (2004)
'''

import numpy
import scipy.linalg
from pyscf.lib import logger


def _channel_sizes(mo_coeff):
    return [(c.shape[1], c.shape[1] * (c.shape[1] - 1) // 2) for c in mo_coeff]


def _split(x, sizes):
    out, p0 = [], 0
    for n, npair in sizes:
        out.append((x[p0:p0 + npair], x[p0 + npair:p0 + npair + n]))
        p0 += npair + n
    return out


def _move(mo_energy, mo_coeff, x, sizes):
    '''Orbitals C exp(K) and energies e + de of the step x.'''
    e_new, c_new = [], []
    for (k, de), e, c, (n, _) in zip(_split(x, sizes), mo_energy, mo_coeff, sizes):
        kmat = numpy.zeros((n, n))
        kmat[numpy.triu_indices(n, 1)] = k
        kmat -= kmat.T
        c_new.append(c.dot(scipy.linalg.expm(kmat)))
        e_new.append(e + de)
    return e_new, c_new


def residual(im, mo_energy):
    '''R = (Fbar_pq for p < q, Fbar_pp - e_p) for every channel, stacked.'''
    out = []
    for f, e in zip(im.fock_mo, mo_energy):
        f = numpy.asarray(f).real
        out.append(f[numpy.triu_indices(f.shape[0], 1)])
        out.append(f.diagonal() - e)
    return numpy.hstack(out)


def gmres(matvec, b, precond, rtol, maxiter):
    '''Right-preconditioned GMRES from x = 0: minimise |b - A M y| over the
    Krylov space of A M, return x = M y.  At most ``maxiter`` products A v;
    stops when the true linear residual is below rtol |b|.

    Returns:
        x, relative residual, number of products
    '''
    bnorm = numpy.linalg.norm(b)
    if bnorm == 0:
        return numpy.zeros_like(b), 0., 0
    v = [b / bnorm]
    z = []
    hess = numpy.zeros((maxiter + 1, maxiter))
    y = numpy.zeros(0)
    rel = 1.
    k = 0
    for k in range(maxiter):
        z.append(precond(v[k]))
        w = matvec(z[k])
        for i in range(k + 1):          # modified Gram-Schmidt, twice
            hess[i, k] = numpy.dot(v[i], w)
            w -= hess[i, k] * v[i]
        for i in range(k + 1):
            c = numpy.dot(v[i], w)
            hess[i, k] += c
            w -= c * v[i]
        hess[k + 1, k] = numpy.linalg.norm(w)
        rhs = numpy.zeros(k + 2)
        rhs[0] = bnorm
        y = numpy.linalg.lstsq(hess[:k + 2, :k + 1], rhs, rcond=None)[0]
        rel = numpy.linalg.norm(hess[:k + 2, :k + 1].dot(y) - rhs) / bnorm
        if rel < rtol or hess[k + 1, k] < 1e-14 * bnorm:
            break
        v.append(w / hess[k + 1, k])
    x = sum(yi * zi for yi, zi in zip(y, z))
    return x, rel, k + 1


def _precond(mo_energy, sizes, floor):
    '''Inverse of the diagonal model of J.'''
    d = []
    for e, (n, _) in zip(mo_energy, sizes):
        iu = numpy.triu_indices(n, 1)
        g = e[iu[0]] - e[iu[1]]
        small = abs(g) < floor
        g[small] = numpy.where(g[small] < 0, -floor, floor)
        d.append(1. / g)
        d.append(-numpy.ones(n))
    d = numpy.hstack(d)
    return lambda v: d * v


def _norm_ov(im, nocc):
    return max(numpy.linalg.norm(f[:n, n:]) for f, n in zip(im.fock_mo, nocc))


def _sort_blocks(mo_energy, mo_coeff, nocc):
    '''Ascending energy inside the occupied and inside the virtual block.'''
    changed = False
    e_out, c_out = [], []
    for e, c, n in zip(mo_energy, mo_coeff, nocc):
        idx = numpy.hstack((numpy.argsort(e[:n], kind='stable'),
                            n + numpy.argsort(e[n:], kind='stable')))
        changed |= bool((idx != numpy.arange(e.size)).any())
        e_out.append(e[idx])
        c_out.append(c[:, idx])
    return changed, e_out, c_out


def kernel(mp, mo_energy, mo_coeff, nocc, verbose=None):
    '''Solve R(C, e) = 0 by Newton-Krylov on 1/2 |R|^2.

    Attributes of ``mp`` used: ``build``, ``conv_tol``, ``conv_tol_grad``,
    ``max_cycle`` (Newton steps) and the optional ``sgm_inner`` (Krylov
    vectors per step, default 30), ``sgm_trust`` (largest rotation per step,
    default 0.5), ``sgm_fd`` (finite-difference step, default 1e-5) and
    ``sgm_floor`` (smallest gap in the preconditioner, default 0.05 Eh).

    Returns:
        converged, e_tot, mo_energy, mo_coeff, last intermediates
        (the same as :func:`pycmf.core.scf_loop.kernel`)
    '''
    log = logger.new_logger(mp, verbose)
    cput0 = cput1 = (logger.process_clock(), logger.perf_counter())
    conv_tol = mp.conv_tol
    conv_tol_grad = mp.conv_tol_grad
    if conv_tol_grad is None:
        conv_tol_grad = numpy.sqrt(conv_tol)
    inner = int(getattr(mp, 'sgm_inner', None) or 30)
    trust = float(getattr(mp, 'sgm_trust', None) or .5)
    h_fd = float(getattr(mp, 'sgm_fd', None) or 1e-5)
    floor = float(getattr(mp, 'sgm_floor', None) or .05)

    mo_energy = [numpy.asarray(e, dtype=float).copy() for e in mo_energy]
    mo_coeff = [numpy.asarray(c).copy() for c in mo_coeff]
    if any(numpy.iscomplexobj(c) for c in mo_coeff):
        raise NotImplementedError("solver='sgm' needs real orbitals.")
    sizes = _channel_sizes(mo_coeff)

    im = mp.build(mo_energy, mo_coeff, nocc)
    r0 = residual(im, mo_energy)
    e_tot = im.e_tot
    de = numpy.inf
    converged = False
    nbuild = 1
    for cycle in range(mp.max_cycle):
        rnorm = numpy.linalg.norm(r0)
        norm_g = _norm_ov(im, nocc)
        log.info('SGM step= %d E= %.15g  delta_E= %4.3g  |f_ov|= %4.3g  |R|= %4.3g  '
                 'max|R|= %4.3g  builds= %d', cycle, e_tot, de, norm_g, rnorm,
                 abs(r0).max(), nbuild)
        if abs(de) < conv_tol and abs(r0).max() < conv_tol_grad and norm_g < conv_tol_grad:
            converged = True
            break

        def jvec(v, e0=mo_energy, c0=mo_coeff, r0=r0):
            nonlocal nbuild
            v = numpy.asarray(v).ravel()
            nv = numpy.linalg.norm(v)
            if nv == 0:
                return numpy.zeros_like(v)
            h = h_fd / nv
            e1, c1 = _move(e0, c0, h * v, sizes)
            nbuild += 1
            return (residual(mp.build(e1, c1, nocc), e1) - r0) / h

        # inexact Newton: the linear residual only has to fall below
        # eta |R| (bounded Eisenstat-Walker-type forcing term)
        eta = min(.5, max(1e-3, rnorm**.5))
        step, lin_res, nkry = gmres(jvec, -r0, _precond(mo_energy, sizes, floor), eta, inner)
        kappa = numpy.hstack([k for k, _ in _split(step, sizes)])
        knorm = numpy.linalg.norm(kappa)
        if knorm > trust:
            step *= trust / knorm
        log.debug('  Newton direction: |K| = %.3g (trust %.3g), %d Krylov vectors, '
                  'linear residual %.2e (target %.2e)', knorm, trust, nkry, lin_res, eta)

        # backtracking (Armijo) on |R|
        alpha = 1.
        accepted = None
        for _ in range(8):
            e1, c1 = _move(mo_energy, mo_coeff, alpha * step, sizes)
            im1 = mp.build(e1, c1, nocc)
            nbuild += 1
            r1 = residual(im1, e1)
            if numpy.linalg.norm(r1) <= (1. - 1e-4 * alpha) * rnorm:
                accepted = (e1, c1, im1, r1)
                break
            alpha *= .5
        if accepted is None:
            log.warn('SGM: no decrease of |R| along the Newton direction (step %d); '
                     'keeping the last orbitals.', cycle)
            break
        mo_energy, mo_coeff, im, r0 = accepted
        de = im.e_tot - e_tot
        e_tot = im.e_tot
        cput1 = log.timer_debug1('SGM step %d' % (cycle + 1), *cput1)

    changed, mo_energy, mo_coeff = _sort_blocks(mo_energy, mo_coeff, nocc)
    if changed:
        im = mp.build(mo_energy, mo_coeff, nocc)
        e_tot = im.e_tot
        nbuild += 1
    log.info('SGM: %d builds of the correlated Fock matrix', nbuild)
    log.timer('SGM ' + mp.__class__.__name__, *cput0)
    return converged, e_tot, mo_energy, mo_coeff, im
