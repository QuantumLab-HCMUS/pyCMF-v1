'''Laplace-transformed correlation potential of k-point O2BMP2 (closed shell, c_ss = 0).

Same output as :func:`pycmf.pbc.kbch.correlation_potential` with c_ss = 0, up to the
quadrature error, without the four-index amplitudes.  The double excitations are
grouped by the momentum transfer Q: the left pairs (ki, ka = ki - Q) and the right
pairs (kj, kb = kj + Q) span the spaces I = (ki, i, a) and J = (kj, j, b), and

    conj(t[I,J]) = g[I,J] / (e_I + e_J - shift),   g = A^T B / Nk  (A = L(ki,ka), B = L(kj,kb))
                 = sum_q s_q (conj(A) exp(t_q e_I))^T (conj(B) exp(t_q e_J)),

with s_q = -w_q exp(-shift t_q) / Nk and e_I = e_i - e_a.  The quadrature is the
minimax one of :mod:`pycmf.mol.laplace` for 1/x on [x_min, x_max] or, for the
kappa-regularized denominators (1 - exp(-kappa x))/x = int_0^kappa exp(-t x) dt,
Gauss-Legendre on [0, kappa], with as many points as the requested accuracy needs.

Every term of the potential is a product of matrices with N_aux or n_q N_aux rows;
the quadratic terms run over the quadrature points, so that a group keeps two arrays
of n_q N_aux x Nk o v (L and R) and two of (n_q N_aux)^2;
per group Q the cost is O(n_q^2 N_aux^2 Nk o v), O(n_q^2 N_aux^2 N_Q Nk o v) per
cycle with N_Q groups, against O(N_aux N_ibz Nk^2 o^2 v^2) with the amplitudes.
With k-point symmetry only the irreducible momentum transfers are computed (weight:
their star) and the group average of :meth:`KSymmetry.symmetrize` completes the
partial sums, as for the reduced loops of kbch.

The accumulators and the assembly are those of :mod:`pycmf.pbc.kbch`; the
momentum-diagonal singles term is taken from kbch (it costs O(Nk^2) blocks).
'''

import numpy
from pyscf import lib
from pyscf.lib import logger

from pycmf.pbc import kbch
from pycmf.mol import laplace as mol_laplace


def _target(x, kappa):
    if kappa:
        return -numpy.expm1(-kappa * x) / x
    return 1. / x


def quadrature(xmin, xmax, kappa=0., nquad=None, tol=1e-9, cache=None, log=None):
    '''Points t and weights w with sum_q w_q exp(-t_q x) ~ 1/x (kappa = 0) or
    (1 - exp(-kappa x))/x on [xmin, xmax].

    nquad None: the smallest number of points with a maximum relative error below
    ``tol`` on the range (Gauss-Legendre for kappa, up to 64 points; minimax for
    kappa = 0, up to 24 points).'''
    x = numpy.geomspace(xmin, xmax, 400)
    if kappa:
        ns = [nquad] if nquad else range(2, 65)
        for n in ns:
            u, w = numpy.polynomial.legendre.leggauss(n)
            t, w = .5 * kappa * (u + 1), .5 * kappa * w
            err = abs(numpy.exp(-numpy.outer(x, t)).dot(w) / _target(x, kappa) - 1).max()
            if err < tol:
                break
    else:
        ns = [nquad] if nquad else range(4, 25)
        for n in ns:
            t, w, err = mol_laplace.cached_quadrature(cache, xmin, xmax, n, log)
            t, w = numpy.asarray(t), numpy.asarray(w)
            err = abs(numpy.exp(-numpy.outer(x, t)).dot(w) / _target(x, 0.) - 1).max()
            if err < tol:
                break
    if log is not None:
        log.debug1('  Laplace quadrature: %d points on [%.3g, %.3g], kappa %g, max rel. error %.1e',
                   len(t), xmin, xmax, kappa, err)
    return t, w, err


def frequency_quadrature(xmin, xmax, nquad=None, tol=1e-9):
    '''Points w_n > 0 and weights for  1/(x + y) = (1/2 pi) int dw 1/((-x + i w)(-y - i w))  (x, y > 0),
    evaluated at +-w_n: Gauss-Legendre in u on (0, 1), w = w0 u / (1 - u), w0 = sqrt(xmin xmax) / 2.
    Returns (w, weights, max relative error on [xmin/2, xmax/2]^2); the integral of f is
    sum_n weights_n [f(w_n) + f(-w_n)] / (2 pi).'''
    w0 = .5 * numpy.sqrt(xmin * xmax)
    x = numpy.geomspace(.5 * xmin, .5 * xmax, 40)
    xx, yy = numpy.meshgrid(x, x)
    ns = [nquad] if nquad else range(4, 129, 2)
    for n in ns:
        u, wu = numpy.polynomial.legendre.leggauss(n)
        u, wu = .5 * (u + 1), .5 * wu
        om = w0 * u / (1 - u)
        wt = wu * w0 / (1 - u)**2
        f = 0.
        for o, c in zip(om, wt):
            f = f + c * (1. / ((-xx + 1j * o) * (-yy - 1j * o)) + 1. / ((-xx - 1j * o) * (-yy + 1j * o)))
        approx = f.real / (2 * numpy.pi)
        err = abs(approx * (xx + yy) - 1).max()
        if err < tol:
            break
    return om, wt, err


def _ring_factors(A, B, eI, eJ, nk, om, wt, ring):
    '''Stacked factors of the linearized direct-ring (RPA-screened) amplitudes of one momentum-transfer group,
    t = sum_n s_n Lf_n^T Rf_n (same form as the Laplace factors), from the Sylvester equation of kdrccd.py
    with the quadratic term dropped:  X t + t Y = conj(g),
    X = diag(eI) - 2 r conj(A_S),  Y = diag(eJ) - 2 r A_S',
    A_S = A^T conj(A) / Nk,  A_S' = B^T conj(B) / Nk,  g = A^T B / Nk  (eI, eJ < 0; r = ring).
    t = -(1/2 pi) int dw (X + i w)^-1 conj(g) (Y - i w)^-1, and by Woodbury
    Lf(w) = [(1 - 2 r P(w))^-1]^T conj(A) G(w),  P(w) = A G(w) A^H / Nk,  G(w) = (eI + i w)^-1,
    Rf(w) = (1 - 2 r P'(w))^-1 conj(B) G'(w),    P'(w) = conj(B) G'(w) B^T / Nk,  G'(w) = (eJ - i w)^-1,
    s = -weight / (2 pi Nk).  ring = 0 gives the first-order amplitudes conj(g)/(eI + eJ).'''
    naux = A.shape[0]
    Ac, Bc = A.conj(), B.conj()
    eye = numpy.eye(naux)
    Ls, Rs, ss = [], [], []
    for o, c in zip(om, wt):
        for w in (o, -o):
            g_l = 1. / (eI + 1j * w)
            g_r = 1. / (eJ - 1j * w)
            lf = Ac * g_l[None, :]
            rf = Bc * g_r[None, :]
            if ring:
                p_l = lib.dot(A * g_l[None, :], A.conj().T) / nk
                p_r = lib.dot(rf, B.T) / nk
                lf = numpy.linalg.solve((eye - 2 * ring * p_l).T, lf)
                rf = numpy.linalg.solve(eye - 2 * ring * p_r, rf)
            Ls.append(lf)
            Rs.append(rf)
            ss.append(-c / (2 * numpy.pi * nk))
    return numpy.vstack(Ls), numpy.vstack(Rs), numpy.repeat(numpy.asarray(ss), naux)


class _Acc:
    '''Partial sums on all k-points of the full zone.'''

    def __init__(self, nk, nmo, no, nv):
        def z(*shape):
            return numpy.zeros(shape, dtype=numpy.complex128)
        self.cb = [z(nmo[k], no[k]) for k in range(nk)]
        self.coo = [z(no[k], no[k]) for k in range(nk)]
        self.y1 = [z(nv[k], no[k]) for k in range(nk)]
        self.y4 = [z(no[k], no[k]) for k in range(nk)]
        self.pa = [z(nv[k], nmo[k]) for k in range(nk)]
        self.pvv = [z(nv[k], nv[k]) for k in range(nk)]
        self.y5 = [z(nv[k], nv[k]) for k in range(nk)]
        self.c0 = numpy.zeros(2)

    _lists = ('cb', 'coo', 'y1', 'y4', 'pa', 'pvv', 'y5')

    def add(self, other):
        self.c0 += other.c0
        for name in self._lists:
            for acc, x in zip(getattr(self, name), getattr(other, name)):
                acc += x


def _groups(kconserv, nk):
    '''{Q: (left pairs [(ki, ka)], right pairs [(kj, kb)])}, Q = index of ki - ka.'''
    out = {}
    for ki in range(nk):
        for ka in range(nk):
            out.setdefault(int(kconserv[ki, ka, 0]), ([], []))[0].append((ki, ka))
    for q, (left, right) in out.items():
        ki, ka = left[0]
        for kj in range(nk):
            right.append((kj, int(kconserv[ki, ka, kj])))
    return out


def _ee(x, y):
    '''sum_{Q,b} x[Q,l,b] y[Q,j,b] -> [l,j]; x, y: (n, o, v)'''
    n, o1, v = x.shape
    o2 = y.shape[1]
    xs = numpy.ascontiguousarray(x.transpose(1, 0, 2)).reshape(o1, n * v)
    ys = numpy.ascontiguousarray(y.transpose(1, 0, 2)).reshape(o2, n * v)
    return lib.dot(xs, ys.T)


def _ff(x, y):
    '''sum_{Q,j} x[Q,j,b] y[Q,j,d] -> [b,d]'''
    n, o, v1 = x.shape
    return lib.dot(x.reshape(n * o, v1).T, y.reshape(n * o, y.shape[2]))


def correlation_potential(ints, sym, kconserv, mo_energy, mo_coeff, s1e, fock, occ, vir,
                          c_os=1., c_ss=0., shift=0., bch_order=2, log=None, little_group=True,
                          kappa=0., threads=1, nquad=None, tol=1e-9, cache=None, ring=None):
    '''Arguments and results as :func:`pycmf.pbc.kbch.correlation_potential` (c_ss = 0 only).

    Args:
        nquad : number of quadrature points (None: chosen for ``tol``)
        tol : maximum relative error of the quadrature of the denominators
        cache : dict kept between calls for the minimax fit (kappa = 0)
        ring : None (Laplace factors of the first-order amplitudes), or the strength r of the linearized
            direct-ring (RPA) screening of the amplitudes, frequency quadrature (r = 0: first-order amplitudes
            by the frequency route, a check; r = 1: screened KO2BMP2, formulation B of the design note)
        little_group : with symmetry, compute only the irreducible momentum
            transfers (requires active spaces closed under the symmetry)
    '''
    if c_ss != 0:
        raise ValueError('the Laplace correlation potential needs c_ss = 0')
    if bch_order not in (1, 2):
        raise ValueError('bch_order must be 1 or 2')
    nk = sym.nkpts
    second = bch_order == 2
    nmo = [f.shape[0] for f in fock]
    no = [len(o) for o in occ]
    nv = [len(v) for v in vir]
    if c_os == 0:
        return [numpy.zeros((nmo[k], nmo[k]), dtype=complex) for k in sym.ibz2bz], 0., None
    coef = ((.5 * c_os, 0.), (.5 * c_os**2, 0.))
    a1, a2 = coef[0][0], coef[1][0]
    e_o = [numpy.asarray(mo_energy[k])[occ[k]] for k in range(nk)]
    e_v = [numpy.asarray(mo_energy[k])[vir[k]] for k in range(nk)]
    f_oo = [fock[k][numpy.ix_(occ[k], occ[k])] for k in range(nk)]
    f_vv = [fock[k][numpy.ix_(vir[k], vir[k])] for k in range(nk)]
    f_ov = [fock[k][numpy.ix_(occ[k], vir[k])] for k in range(nk)]

    gaps = [e_v[k][None, :] - e_o[k][:, None] for k in range(nk) if no[k] and nv[k]]
    # sum_q w_q exp(-t_q x) exp(-shift t_q) = 1/(x + shift) (as the amplitude code)
    xmin = 2 * min(g.min() for g in gaps) + shift
    xmax = 2 * max(g.max() for g in gaps) + shift
    if not xmin > 0:
        raise ValueError('Laplace correlation potential: denominators without a gap (%.3g)' % xmin)
    if ring is None:
        tq, wq, qerr = quadrature(xmin, xmax, kappa, nquad, tol, cache, log)
        sq = -wq * numpy.exp(-shift * tq) / nk
        nq = len(tq)
    else:
        if kappa:
            raise NotImplementedError('ring screening with kappa regularization')
        om, wom, qerr = frequency_quadrature(xmin, xmax, nquad, tol)
        nq = 2 * len(om)

    groups = _groups(kconserv, nk)
    if little_group and not sym.trivial:
        reps = [(int(q), float(sym.star[sym.bz2ibz[q]])) for q in sym.ibz2bz]
    else:
        reps = [(q, 1.) for q in sorted(groups)]

    nthreads = max(1, min(int(threads or 1), len(reps)))
    ints.build_rows()
    t0 = logger.perf_counter()

    def space(pairs):
        blocks, e, sl = [], [], []
        p = 0
        for k1, k2 in pairs:
            x = ints.ov(k1, k2)
            blocks.append(x.reshape(x.shape[0], -1))
            e.append((e_o[k1][:, None] - e_v[k2][None, :]).ravel())
            sl.append((k1, k2, p, p + no[k1] * nv[k2]))
            p += no[k1] * nv[k2]
        return numpy.hstack(blocks), numpy.concatenate(e), sl

    def one_group(q, weight, acc):
        left, right = groups[q]
        A, eI, sl = space(left)
        B, eJ, sr = space(right)
        naux = A.shape[0]
        if A.shape[1] == 0 or B.shape[1] == 0:
            return
        if ring is None:
            exI = numpy.exp(numpy.outer(tq, eI))      # (nq, nI)
            exJ = numpy.exp(numpy.outer(tq, eJ))
            Ac, Bc = A.conj(), B.conj()
            # stacked over the points: rows (q, Q)
            L = (Ac[None] * exI[:, None]).reshape(nq * naux, -1)      # conj(A) e_q
            R = (Bc[None] * exJ[:, None]).reshape(nq * naux, -1)
            sw = numpy.repeat(sq, naux)                                 # weight of every row
        else:
            L, R, sw = _ring_factors(A, B, eI - .5 * shift, eJ - .5 * shift, nk, om, wom, ring)

        # ---- terms linear in the amplitudes
        la = lib.dot(L, A.T)          # (nq naux, naux)
        rb = lib.dot(R, B.T)
        acc.c0[0] -= weight * 4 * a1 * numpy.sum(sw[:, None] * la * rb).real / nk
        # N = a1 sum_q s_q A L_q^T R_q   (naux, nJ)
        m = lib.dot(A, L.T) * sw[None, :]
        n_all = a1 * lib.dot(m, R)
        if all(ki == ka for ki, ka in left):
            fvec = numpy.concatenate([f_ov[ki].ravel() for ki, ka in left])
            y = a1 * lib.dot(lib.dot(fvec[None], L.T) * sw[None, :], R)[0]
            for kj, kb, p0, p1 in sr:
                acc.y1[kj] += weight * 2 * y[p0:p1].reshape(no[kj], nv[kb]).T
        for kj, kb, p0, p1 in sr:
            if p1 == p0:
                continue
            n = n_all[:, p0:p1].reshape(naux, no[kj], nv[kb])
            l_og, l_gv = ints.right(kj, kb)
            x = lib.dot(n.reshape(naux * no[kj], nv[kb]).T, l_og.reshape(naux * no[kj], l_og.shape[2]))
            acc.pa[kb] -= (weight * 2. / nk) * x
            nmo_j = l_gv.shape[1]
            x = lib.dot(l_gv.transpose(1, 0, 2).reshape(nmo_j, naux * nv[kb]),
                        n.transpose(1, 0, 2).reshape(no[kj], naux * nv[kb]).T)
            acc.cb[kj] += (weight * 2. / nk) * x
        n_all = m = None
        if not second:
            return

        # ---- terms quadratic in the amplitudes, one quadrature point (naux rows) at a
        # time: only L, R and the (nq naux)^2 overlaps S1 = cL L^T, S2 = D L^T are whole
        # (D = f_oo cL - cL f_vv; cX = conj(X); products with cR as conj(conj(S) R))
        nr = nq * naux
        rows = [slice(iq * naux, (iq + 1) * naux) for iq in range(nq)]
        Lt, Rt = L.T, R.T
        S1 = numpy.empty((nr, nr), dtype=numpy.complex128)
        S2 = numpy.empty((nr, nr), dtype=numpy.complex128)
        e2 = 0.
        for r in rows:
            cl = L[r].conj()
            S1[r] = lib.dot(cl, Lt)
            for ki, ka, p0, p1 in sl:
                blk = cl[:, p0:p1].reshape(naux, no[ki], nv[ka])
                cl[:, p0:p1] = (numpy.matmul(f_oo[ki], blk) - numpy.matmul(blk, f_vv[ka])).reshape(naux, -1)
            S2[r] = lib.dot(cl, Lt)
            w_r = lib.dot(R[r].conj(), Rt)
            e2 += numpy.sum(sw[r, None] * sw[None, :] * S2[r] * w_r).real
        cl = w_r = None
        acc.c0[1] += weight * 4 * a2 * e2
        for r in rows:
            swr = sw[r, None]
            x1 = lib.dot(S1[r] * sw[None, :], R)          # sum_sg s_sg S1 R_sg
            x2 = lib.dot(S2[r] * sw[None, :], R)
            # rows sg: sum_ta s_ta S1^T cR_ta and sum_ta s_ta S2^T cR_ta
            y = lib.dot((S1[:, r].T * sw[None, :]).conj(), R).conj()
            u = lib.dot((S2[:, r].T * sw[None, :]).conj(), R).conj()
            rq = R[r] * swr
            crq = rq.conj()
            for kj, kb, p0, p1 in sr:
                if p1 == p0:
                    continue
                sh = (naux, no[kj], nv[kb])
                x1b = x1[:, p0:p1].reshape(sh)
                cr = crq[:, p0:p1].reshape(sh)
                acc.coo[kj] += (weight * a2) * (_ee(numpy.matmul(cr, f_vv[kb]), x1b)
                                                 - _ee(cr, x2[:, p0:p1].reshape(sh)))
                acc.y4[kj] += (weight * a2) * _ee(cr, x1b)
                yb = y[:, p0:p1].reshape(sh)
                ub = u[:, p0:p1].reshape(sh) + numpy.matmul(f_oo[kj], yb)
                rs = rq[:, p0:p1].reshape(sh)
                acc.pvv[kb] += (weight * a2) * _ff(rs, ub)
                acc.y5[kb] += (weight * a2) * _ff(rs, yb)

    acc = _Acc(nk, nmo, no, nv)
    if nthreads == 1:
        for q, w in reps:
            one_group(q, w, acc)
    else:
        from concurrent.futures import ThreadPoolExecutor
        local = [_Acc(nk, nmo, no, nv) for _ in range(nthreads)]

        def task(t):
            for q, w in reps[t::nthreads]:
                one_group(q, w, local[t])
        with ThreadPoolExecutor(nthreads) as pool:
            list(pool.map(task, range(nthreads)))
        for loc in local:
            acc.add(loc)
    if log is not None:
        log.debug1('  Laplace sums %.2f s: %d points (max rel. error %.1e), %d of %d momentum transfers',
                   logger.perf_counter() - t0, nq, qerr, len(reps), len(groups))

    # ---- assembly: all partial sums at their own k-point, completed by the group average
    c0 = acc.c0 / nk     # as kbch: the terms carry their own 1/Nk
    full, y5full, y4full, y1full = [], [], [], []
    for k in range(nk):
        o, v = occ[k], vir[k]
        p = numpy.zeros((nmo[k], nmo[k]), dtype=numpy.complex128)
        p[v] += acc.pa[k]
        p[numpy.ix_(v, v)] += acc.pvv[k]
        p[:, o] += acc.cb[k]
        p[numpy.ix_(v, o)] += acc.y1[k]
        if second:
            p[numpy.ix_(o, o)] += acc.coo[k]
        full.append(p)
        y = numpy.zeros_like(p)
        y[numpy.ix_(v, v)] = acc.y5[k]
        y5full.append(y)
        y = numpy.zeros_like(p)
        y[numpy.ix_(o, o)] = acc.y4[k]
        y4full.append(y)
        y = numpy.zeros_like(p)
        y[numpy.ix_(v, o)] = acc.y1[k]
        y1full.append(y)
    if second:
        c1, y5, y4, y1 = sym.symmetrize([full, y5full, y4full, y1full], mo_coeff, s1e)
        y4 = [y[numpy.ix_(occ[k], occ[k])] for y, k in zip(y4, sym.ibz2bz)]
        y1 = [y[numpy.ix_(vir[k], occ[k])] for y, k in zip(y1, sym.ibz2bz)]
    else:
        c1, = sym.symmetrize([full], mo_coeff, s1e)
    for i_ibz, k in enumerate(sym.ibz2bz):
        o, v = occ[k], vir[k]
        c = c1[i_ibz]
        if second:
            c[o, :] -= y4[i_ibz].dot(fock[k][o, :])
            c[:, v] -= fock[k][:, v].dot(y5[i_ibz][numpy.ix_(v, v)])
    if second:
        kbch._singles_term(c1, ints, sym, y1, e_o, e_v, occ, vir, coef[0], shift, False, kappa)
        rdm = (y4, [y5[i][numpy.ix_(vir[k], vir[k])] for i, k in enumerate(sym.ibz2bz)])
        c0 = c0[0] + c0[1]
    else:
        c1 = [c * .5 for c in c1]
        c0 = c0[0] * .5
        rdm = None
    v = [c + c.conj().T for c in c1]
    return v, float(c0), rdm
