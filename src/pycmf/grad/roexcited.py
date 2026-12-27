#!/usr/bin/env python
# Copyright 2026 Lan Nguyen Tran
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

'''Analytic nuclear gradients of the restricted open-shell models (experimental).

:class:`ROGradients`
    high-spin RO-OBMP2 / RO-O2BMP2 (:class:`pycmf.mol.roobmp2.ROOBMP2`) and the
    state-specific ES-RO variants (:class:`pycmf.mol.roexcited.ESROOBMP2`, ``ESROOBDH``).
:class:`ROSSGradients`
    open-shell singlet ROSS-OBMP2 / ROSS-O2BMP2 / ROSS-OBDH
    (:class:`pycmf.mol.roexcited.ROSSOBMP2`, ``ROSSOBDH``).

Both reuse the Lagrangian of :class:`pycmf.grad.obmp2.Gradients` (density fitting, all
electrons correlated); only the orbital conditions differ.

RO conditions (Roothaan effective Fock, PySCF convention), common orbitals
C = [closed | open | virtual], UOBMP2 amplitudes with nocc = (nc + no, nc)::

    closed-open  : fbar_b,pq = 0
    open-virtual : fbar_a,pq = 0
    other pairs  : (fbar_a + fbar_b)_pq / 2 = 0
    eps_s,p = fbar_s,pp

Unknowns: kappa_pq (common to both spins), eps_a, eps_b.  A common change C -> C(1 + M)
gives dL/dM = Y_a + Y_b.

ROSS: E_S = 2 E_M - E_T, UOBMP2 energies of the mixed (M, internal amplitude
(p_a -> q_a, q_b -> p_b) held at zero) and triplet (T) determinants on the common orbitals,
each with its own denominators; L = sum_d w_d L_d, w = (2, -1).  Conditions
G_xy = 2 sum_d w_d sum_s (n^s_dx - n^s_dy) F^s_d,xy = 0 for the non-redundant pairs and
Fbar_xy = sum_d w_d (F^a_d + F^b_d)_xy / 2 = 0 for the redundant ones.  The p-q rotation:

* ``pq_condition='frozen'`` (default of ROSSOBMP2): held fixed.  Exact only where symmetry
  forbids p-q mixing; elsewhere the solver's p-q mixing depends on the start orbitals and
  E_S(R) is not a smooth function of the geometry.
* ``pq_condition='fbar'``: Fbar_pq = 0, a smooth condition (no variational collapse; equal to
  'frozen' where symmetry forbids the mixing).  Use it for geometry optimization.

Not supported: frozen core, freeze_pairs / freeze_virt, Laplace, a density-fitted mean
field, and the response of the DFT grid (ROSSOBDH, ESROOBDH: the grid is held fixed).
'''

import numpy
import scipy.sparse.linalg as sla
from pyscf.lib import logger

from pycmf.grad.obmp2 import Gradients


def _gmres(op, rhs, prec, tol, it):
    kw = dict(M=prec, atol=0., restart=100, maxiter=20, callback_type='pr_norm',
              callback=lambda r: it.__setitem__(0, it[0] + 1))
    try:
        lam, info = sla.gmres(op, -rhs, rtol=tol, **kw)
    except TypeError:                     # SciPy < 1.12
        lam, info = sla.gmres(op, -rhs, tol=tol, **kw)
    if info != 0:
        raise RuntimeError('Z-vector equations did not converge (GMRES info %d); near-degenerate '
                           'orbitals (e.g. a pi pair at a nearly linear geometry) make them '
                           'ill-conditioned' % info)
    return lam


def _clip(d, small=1e-3):
    d = d.copy()
    m = numpy.abs(d) < small
    d[m] = numpy.where(d[m] >= 0, small, -small)
    return d


class ROGradients(Gradients):
    '''Analytic gradient of a converged ROOBMP2 / ESROOBMP2 / ESROOBDH (density fitting).

    Example:
        >>> mp = ROOBMP2(scf.ROHF(mol).run()).density_fit().run()
        >>> de = ROGradients(mp).kernel()
    '''

    def __init__(self, mp):
        from pycmf.mol.roobmp2 import ROOBMP2
        if not isinstance(mp, ROOBMP2):
            raise NotImplementedError('ROGradients for %s' % type(mp).__name__)
        if getattr(mp, 'freeze_pairs', None):
            raise NotImplementedError('freeze_pairs')
        Gradients.__init__(self, mp)

    def _init(self):
        Gradients._init(self)
        if any(self.ncore):
            raise NotImplementedError('frozen core with the RO gradient')
        if not numpy.allclose(self.c[0], self.c[1]):
            raise RuntimeError('the two spin channels do not share orbitals')
        na, nb = self.nocc
        n = self.c[0].shape[1]
        self.block = numpy.zeros(n, dtype=int)
        self.block[nb:na] = 1
        self.block[na:] = 2

    def _weights(self, p, q):
        '''(w_a, w_b) of the condition of pairs p > q'''
        bp, bq = self.block[p], self.block[q]
        wa = numpy.full(len(p), .5)
        wb = numpy.full(len(p), .5)
        co = (bp == 1) & (bq == 0)
        ov = (bp == 2) & (bq == 1)
        wa[co], wb[co] = 0., 1.
        wa[ov], wb[ov] = 1., 0.
        return wa, wb

    def kernel(self):
        cput0 = (logger.process_clock(), logger.perf_counter())
        log = logger.new_logger(self)
        self._init()
        self._setup()
        n = len(self.eps[0])
        ea, eb = self.eps
        il = numpy.tril_indices(n, -1)
        wa, wb = self._weights(*il)
        dpair = wa * (ea[il[0]] - ea[il[1]]) + wb * (eb[il[0]] - eb[il[1]])
        same = self.block[il[0]] == self.block[il[1]]
        keep = ~same | (numpy.abs(dpair) >= self.degen_tol)
        p, q = il[0][keep], il[1][keep]
        wa, wb, dpair = wa[keep], wb[keep], dpair[keep]
        self.info['n_redundant'] = int((~keep).sum())
        k = len(p)
        fa, fb = self.fbar
        cond = wa * fa[p, q] + wb * fb[p, q]
        self.info['max_F'] = float(max(numpy.abs(cond).max(initial=0),
                                       numpy.abs(numpy.diag(fa) - ea).max(),
                                       numpy.abs(numpy.diag(fb) - eb).max()))
        if self.info['max_F'] > 1e-6:
            log.warn('the RO equations are not converged (max |F| = %.1e)', self.info['max_F'])

        def to_mats(vec):
            la, lb = numpy.zeros((n, n)), numpy.zeros((n, n))
            la[p, q] = wa * vec[:k]
            lb[p, q] = wb * vec[:k]
            la[numpy.diag_indices(n)] = vec[k:k + n]
            lb[numpy.diag_indices(n)] = vec[k + n:]
            return [la, lb]

        def to_vec(ys, des):
            y = ys[0] + ys[1]
            return numpy.concatenate([(y - y.T)[p, q], des[0], des[1]])

        zero = [numpy.zeros((n, n)), numpy.zeros((n, n))]
        dEdy = to_vec(*self._derivs(1., zero)[:2])

        def matvec(v):
            return to_vec(*self._derivs(0., to_mats(v))[:2])

        d = numpy.concatenate([_clip(dpair), -numpy.ones(2 * n)])
        N = len(dEdy)
        it = [0]
        lam = _gmres(sla.LinearOperator((N, N), matvec=matvec, dtype=float), dEdy,
                     sla.LinearOperator((N, N), matvec=lambda v: v / d, dtype=float),
                     self.zvec_tol, it)
        self.info['zvec_iter'] = it[0]
        ys, des, parts = self._derivs(1., to_mats(lam))
        self.de = self._contract(ys, parts)
        log.timer('RO gradient', *cput0)
        return self.de

    grad = kernel

    def as_scanner(self):
        raise NotImplementedError('as_scanner for the RO gradient (see '
                                  'examples/experimental/excited_geomopt.py)')


class _Det(Gradients):
    '''Lagrangian pieces of one determinant (M or T) of a ROSS solution, channel order.'''

    def __init__(self, r, d):
        mp = r.mp
        self.mp, self.mol = mp, r.mol
        self.verbose, self.stdout = r.verbose, r.stdout
        self.zvec_tol, self.degen_tol, self.de, self.info = 1e-10, 1e-8, None, {}
        self.restricted, self.occ = False, 1.
        pa, pb = r.perm[d]
        self.perm = (pa, pb)
        C = numpy.asarray(r.C)
        self.c = [C[:, pa], C[:, pb]]
        self.eps = [numpy.asarray(r.eps[d][0])[pa], numpy.asarray(r.eps[d][1])[pb]]
        self.nocc = list(r.nocc[d])
        self.ncore = [0, 0]
        self.hf = mp.get_hf()
        if getattr(self.hf, 'with_df', None) is not None:
            raise NotImplementedError('mean field with density fitting')
        self.is_dh = hasattr(mp, 'get_ks') and hasattr(mp, '_functional')
        if self.is_dh:
            self.ks = mp.get_ks()
            self.xc, self.ac = mp._functional()
            omega, alpha, hyb = self.ks._numint.rsh_and_hybrid_coeff(self.xc, spin=self.mol.spin)
            if omega != 0 or self.ks.do_nlc():
                raise NotImplementedError('range-separated or NLC functionals')
            self.kref = hyb
        else:
            self.ac, self.kref = 1., 1.
        c = r.ncore
        internal = (c, 0, c, 0) if (d == 'M' and r.exclude_internal) else None
        self.opts = dict(c_os=float(mp.c_os), c_ss=float(mp.c_ss), bch_order=int(mp.bch_order),
                         shift=float(mp.level_shift), restricted=False, ncore=self.ncore,
                         internal=internal)


class ROSSGradients(Gradients):
    '''Analytic gradient of a converged ROSSOBMP2 / ROSSOBDH (density fitting).

    Example:
        >>> r = ROSSOBMP2(mf, hole, particle, pq_condition='fbar')
        >>> r.mp.density_fit(); r.kernel()
        >>> de = ROSSGradients(r).kernel()
    '''

    def __init__(self, r):
        if r.mp.with_df is None:
            raise NotImplementedError('the analytic gradient needs density fitting: '
                                      'r.mp.density_fit()')
        if r.freeze_virt:
            raise NotImplementedError('freeze_virt')
        if getattr(r.mp, 'laplace', False):
            raise NotImplementedError('analytic gradient with laplace=True')
        self.r = r
        self.mp, self.mol = r.mp, r.mol
        self.verbose, self.stdout = r.verbose, r.stdout
        self.zvec_tol, self.degen_tol, self.de, self.info = 1e-10, 1e-8, None, {}
        self.dets = list(r.dets)
        self.w = {d: r.W[d] for d in self.dets}

    def _to_chan(self, d, lam_c):
        return [lam_c[s][numpy.ix_(pm, pm)] for s, pm in enumerate(self.pieces[d].perm)]

    def kernel(self):
        cput0 = (logger.process_clock(), logger.perf_counter())
        log = logger.new_logger(self)
        r = self.r
        pqc = getattr(r, 'pq_condition', 'frozen' if r.freeze_pq else 'free')
        if pqc not in ('frozen', 'fbar'):
            raise NotImplementedError('pq_condition %r' % pqc)
        self.pieces = {d: _Det(r, d) for d in self.dets}
        for pc in self.pieces.values():
            pc._setup()
        n = r.nmo
        occ = {d: [numpy.asarray(o) for o in r.occ[d]] for d in self.dets}
        x, y = numpy.tril_indices(n, -1)
        wpair, nonred = {}, numpy.zeros(len(x), dtype=bool)
        for d in self.dets:
            for s in range(2):
                dn = occ[d][s][x] - occ[d][s][y]
                wpair[d, s] = 2 * self.w[d] * dn
                nonred |= dn != 0
        pqpair = (x == r.q) & (y == r.p)
        for d in self.dets:
            for s in range(2):
                red = ~nonred | (pqpair if pqc == 'fbar' else False)
                wpair[d, s] = numpy.where(red, .5 * self.w[d], wpair[d, s])
        fdiag = {(d, s): numpy.asarray(r.eps[d][s]) for d in self.dets for s in range(2)}
        dpair = sum(wpair[d, s] * (fdiag[d, s][x] - fdiag[d, s][y])
                    for d in self.dets for s in range(2))
        keep = numpy.ones(len(x), dtype=bool) if pqc == 'fbar' else ~pqpair
        keep &= nonred | pqpair | (numpy.abs(dpair) >= self.degen_tol)
        self.info['n_redundant'] = int((~(keep | pqpair)).sum())
        x, y, dpair = x[keep], y[keep], dpair[keep]
        wpair = {kk: v[keep] for kk, v in wpair.items()}
        k = len(x)
        ne = 2 * len(self.dets) * n

        def to_mats(vec):
            out, j = {}, k
            for d in self.dets:
                lam_c = []
                for s in range(2):
                    m = numpy.zeros((n, n))
                    m[x, y] = wpair[d, s] * vec[:k] / self.w[d]
                    m[numpy.diag_indices(n)] = vec[j:j + n] / self.w[d]
                    j += n
                    lam_c.append(m)
                out[d] = self._to_chan(d, lam_c)
            return out

        def derivs(wE, mats):
            ytot, des, parts = numpy.zeros((n, n)), [], {}
            for d in self.dets:
                pc = self.pieces[d]
                ys, de, prt = pc._derivs(wE, mats[d])
                parts[d] = (ys, prt)
                for s, pm in enumerate(pc.perm):
                    ytot[numpy.ix_(pm, pm)] += self.w[d] * ys[s]
                    dc = numpy.empty(n)
                    dc[pm] = self.w[d] * de[s]
                    des.append(dc)
            return numpy.concatenate([(ytot - ytot.T)[x, y]] + des), parts

        zero = {d: [numpy.zeros((n, n)), numpy.zeros((n, n))] for d in self.dets}
        dEdy = derivs(1., zero)[0]
        cond = numpy.zeros(k)
        for d in self.dets:
            pc = self.pieces[d]
            for s, pm in enumerate(pc.perm):
                fc = numpy.empty((n, n))
                fc[numpy.ix_(pm, pm)] = pc.fbar[s]
                cond += wpair[d, s] * fc[x, y]
        self.info['max_cond'] = float(numpy.abs(cond).max(initial=0))
        if self.info['max_cond'] > 1e-6:
            log.warn('the ROSS equations are not converged (max condition %.1e)',
                     self.info['max_cond'])

        def matvec(v):
            return derivs(0., to_mats(v))[0]

        d = numpy.concatenate([_clip(dpair), -numpy.ones(ne)])
        N = k + ne
        it = [0]
        lam = _gmres(sla.LinearOperator((N, N), matvec=matvec, dtype=float), dEdy,
                     sla.LinearOperator((N, N), matvec=lambda v: v / d, dtype=float),
                     self.zvec_tol, it)
        self.info['zvec_iter'] = it[0]
        mats = to_mats(lam)
        de = 0.
        for dd in self.dets:
            pc = self.pieces[dd]
            ys, _, prt = pc._derivs(1., mats[dd])
            de = de + self.w[dd] * pc._contract(ys, prt)
        self.de = de
        log.timer('ROSS gradient', *cput0)
        return de

    grad = kernel
