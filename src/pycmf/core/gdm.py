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
Geometric direct minimization (GDM) of an orbital-variational energy.

T. Van Voorhis and M. Head-Gordon, Mol. Phys. 100, 1713 (2002).

The orbitals of every channel are rotated as C -> C exp(K), with K
antisymmetric and only its virtual-occupied block x (K_ai = x_ai,
K_ia = -x_ai) free: the energy is invariant to occupied-occupied and
virtual-virtual rotations.  Each step is taken along the geodesic
exp(K); the orbitals of the new point become the new reference, and the
quasi-Newton (L-BFGS) history is carried over by expressing the stored
vectors in the new orbital basis (parallel transport along the geodesic:
the step K itself is unchanged, a gradient G becomes exp(-K) G exp(K)).
The initial inverse Hessian is diagonal, 1 / (2 (e_a - e_i)), with the
eigenvalues of the occupied and virtual blocks of the Fock matrix.  A step
that raises the energy is shortened (backtracking with a quadratic model),
and the step length is bounded by a trust radius.

Only for methods whose energy is stationary in the orbitals (HF, KS, OO-DH,
OO-MP2).  The one-body methods (OBMP2, OBDH) are not: their energy is not
stationary at the solution of their equations.

The method object must provide ``build(mo_energy, mo_coeff, nocc)``
returning intermediates with ``e_tot`` and ``fock_mo`` (MO basis of
``mo_coeff``), where 2 fock_mo[a, i] is dE/dx_ai.
'''

import numpy
import scipy.linalg
from pyscf.lib import logger


def _vo(m, n):
    return m[n:, :n]


def _antisym(x, n, nmo):
    k = numpy.zeros((nmo, nmo))
    k[n:, :n] = x
    k[:n, n:] = -x.T
    return k


def _semicanonical(fock_mo, n):
    eo, uo = scipy.linalg.eigh(fock_mo[:n, :n])
    ev, uv = scipy.linalg.eigh(fock_mo[n:, n:])
    return numpy.hstack((eo, ev)), scipy.linalg.block_diag(uo, uv)


class _Point:
    '''Orbitals, energy and gradient at one point, in the frame of those
    orbitals (semicanonical: the oo and vv Fock blocks are diagonal).'''

    def __init__(self, mp, mo_coeff, nocc):
        im = mp.build(None, mo_coeff, nocc)
        self.im = im
        self.e = im.e_tot
        self.c, self.eps, self.g, self.u = [], [], [], []
        for c, f, n in zip(mo_coeff, im.fock_mo, nocc):
            eps, u = _semicanonical(f, n)
            f = u.T.dot(f).dot(u)
            self.c.append(c.dot(u))
            self.eps.append(eps)
            self.g.append(2 * _vo(f, n))
            self.u.append(u)

    def rotate_intermediates(self, nocc):
        '''Express the MO-basis intermediates in the semicanonical orbitals
        ``self.c`` (the orbitals that are returned).'''
        im = self.im
        im.fock_mo = [u.T.dot(f).dot(u) for u, f in zip(self.u, im.fock_mo)]
        if getattr(im, 'v', None) is not None:
            im.v = [u.T.dot(v).dot(u) for u, v in zip(self.u, im.v)]
        rdm = getattr(im, 'rdm', None)
        if rdm is not None and rdm[0] is not None:
            ro, rv = rdm
            im.rdm = ([u[:n, :n].T.dot(x).dot(u[:n, :n]) for u, x, n in zip(self.u, ro, nocc)],
                      [u[n:, n:].T.dot(x).dot(u[n:, n:]) for u, x, n in zip(self.u, rv, nocc)])
        return im

    def gnorm(self):
        return numpy.sqrt(sum((g**2).sum() for g in self.g))

    def gmax(self):
        return max(abs(g).max() if g.size else 0. for g in self.g)


def _dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def kernel(mp, mo_coeff, nocc, verbose=None):
    '''Minimize the energy of ``mp`` from the orbitals ``mo_coeff`` (list
    over channels, occupied first).

    Attributes of ``mp`` used: conv_tol, conv_tol_grad, max_cycle and the
    optional gdm_trust (maximum step, default 0.5), gdm_history (L-BFGS
    memory, default 20).

    Returns:
        converged, e_tot, mo_energy, mo_coeff, last intermediates
    '''
    log = logger.new_logger(mp, verbose)
    cput0 = (logger.process_clock(), logger.perf_counter())
    conv_tol = mp.conv_tol
    conv_tol_grad = mp.conv_tol_grad
    if conv_tol_grad is None:
        conv_tol_grad = numpy.sqrt(conv_tol)
    trust = getattr(mp, 'gdm_trust', 0.5) or 0.5
    max_trust = trust
    nhist = getattr(mp, 'gdm_history', 20) or 20
    nmo = [c.shape[1] for c in mo_coeff]
    s1e = mp._scf.get_ovlp()

    p = _Point(mp, mo_coeff, nocc)
    nbuild = 1
    hist = []          # (s, y, 1/(y.s)) in the frame of the current point
    converged = False
    log.info('GDM cycle= 0 E= %.15g  |g|= %4.3g', p.e, p.gnorm())
    for cycle in range(mp.max_cycle):
        # preconditioner: diagonal Hessian 2 (e_a - e_i), bounded below
        h0 = [2 * numpy.maximum(eps[n:, None] - eps[None, :n], .05)
              for eps, n in zip(p.eps, nocc)]
        # L-BFGS two-loop recursion
        q = [g.copy() for g in p.g]
        alphas = []
        for s, y, rho in reversed(hist):
            a = rho * _dot(s, q)
            alphas.append(a)
            q = [qq - a * yy for qq, yy in zip(q, y)]
        r = [qq / hh for qq, hh in zip(q, h0)]
        for (s, y, rho), a in zip(hist, reversed(alphas)):
            b = rho * _dot(y, r)
            r = [rr + (a - b) * ss for rr, ss in zip(r, s)]
        step = [-rr for rr in r]
        slope = _dot(step, p.g)
        if slope >= 0:
            # not a descent direction: restart from the preconditioned gradient
            hist = []
            step = [-g / hh for g, hh in zip(p.g, h0)]
            slope = _dot(step, p.g)
        norm = numpy.sqrt(_dot(step, step))
        if norm > trust:
            step = [x * (trust / norm) for x in step]
            slope *= trust / norm
            norm = trust

        # backtracking line search on the geodesic
        lam = 1.
        for _ in range(8):
            ks = [_antisym(lam * x, n, m) for x, n, m in zip(step, nocc, nmo)]
            us = [scipy.linalg.expm(k) for k in ks]
            q_new = _Point(mp, [c.dot(u) for c, u in zip(p.c, us)], nocc)
            nbuild += 1
            de = q_new.e - p.e
            if de <= 1e-4 * lam * slope or de < 1e-12:
                break
            # minimum of the quadratic through E(0), E'(0) and E(lam)
            lam_new = -slope * lam**2 / (2 * (de - slope * lam))
            lam = min(max(lam_new, .1 * lam), .5 * lam)
        else:
            log.warn('GDM: no energy decrease along the search direction; '
                     'restarting from the gradient.')
            hist = []
            trust = max(trust * .25, 1e-3)
            continue

        # trust radius: shrink after a cut step, grow after full steps
        if lam < 1:
            trust = max(lam * norm, 1e-3)
        elif norm >= .9 * trust:
            trust = min(2 * trust, max_trust)

        # transport the history and the old gradient to the new frame:
        # A -> W^T A W with W = exp(K) u_sc (u_sc: semicanonical rotation)
        w = [c_old.T.dot(s1e).dot(c_new)
             for c_old, c_new in zip(p.c, q_new.c)]

        def transport(vec):
            out = []
            for x, n, m, ww in zip(vec, nocc, nmo, w):
                out.append(_vo(ww.T.dot(_antisym(x, n, m)).dot(ww), n))
            return out
        s_new = transport([lam * x for x in step])
        y_new = [gn - go for gn, go in zip(q_new.g, transport(p.g))]
        hist = [(transport(s), transport(y), rho) for s, y, rho in hist]
        ys = _dot(y_new, s_new)
        if ys > 1e-10:
            hist.append((s_new, y_new, 1. / ys))
            hist = hist[-nhist:]

        e_last, p = p.e, q_new
        log.info('GDM cycle= %d E= %.15g  delta_E= %4.3g  |g|= %4.3g  max|g|= %4.3g  '
                 'step= %.3g', cycle + 1, p.e, p.e - e_last, p.gnorm(), p.gmax(), lam * norm)
        if abs(p.e - e_last) < conv_tol and p.gnorm() < conv_tol_grad:
            converged = True
            break
    log.info('GDM: %d energy and gradient evaluations', nbuild)
    log.timer('GDM', *cput0)
    mp._gdm_nbuild = nbuild
    return converged, p.e, p.eps, p.c, p.rotate_intermediates(nocc)
