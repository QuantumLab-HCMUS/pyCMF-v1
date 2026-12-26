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
O2BMP2 correlation potential (c_ss = 0) with Laplace-transformed
denominators and tensor-hypercontracted integrals.  EXPERIMENTAL.

With the factors of :class:`pycmf.mol.thc.THC`, B^Q_pq ~ sum_P X_pP X_qP d_PQ
(X = C^T x, the orbitals at the interpolation points) and Z = d d^T, the
opposite-spin amplitudes of :func:`pycmf.mol.laplace.correlation_potential`
become

    t[ia,jb] = sum_q s_q sum_PP' Xo^q_iP Xv^q_aP Z_PP' Xo^q_jP' Xv^q_bP',
    Xo^q = X_occ exp(e_occ t_q),  Xv^q = X_vir exp(-e_vir t_q).

Every contraction over a pair index ia then reduces to N_P x N_P matrices,

    sum_ia Xo^p_iP Xv^p_aP Xo^q_iP' Xv^q_aP' = (Xo^pT Xo^q)_PP' (Xv^pT Xv^q)_PP',

and every output block (oo, vv, and the general-index columns of the first
order term) to products like Xo^p [A o (Xv^pT Xv^q)] Xo^qT.  The cost per
pair of quadrature points is O(N_P^3 + N_P^2 (o + v)) and no array of size
o*v times a rank is formed, so the memory is O(n_q N_P (o + v) + N_P^2).
The result is the same as that of the DF-Laplace code run with the
three-index tensor that the factors represent (tests), i.e. the THC error is
that of the integrals.

The general-index tensor of the first-order term also uses the factors.

References:
    E. G. Hohenstein, R. M. Parrish and T. J. Martinez, J. Chem. Phys. 137,
    044103 (2012)  [THC-MP2]
    C. Song and T. J. Martinez, J. Chem. Phys. 144, 174111 (2016)  [THC-SOS-MP2]
'''

import numpy
from pyscf import lib
from pyscf.lib import logger

from pycmf.mol import laplace


def _sandwich(a, m, b):
    '''a [m] b^T for a (n1, P), m (P, P), b (n2, P).'''
    return lib.dot(lib.dot(a, m), b.T)


def _zsandwich(thc):
    '''A -> Z A Z, through d (d^T A d) d^T when that is cheaper
    (2 N_P^2 N_aux + 2 N_P N_aux^2 < 2 N_P^3, i.e. N_aux < 0.618 N_P).'''
    d = thc.d
    npt, naux = d.shape
    if naux * (naux + npt) < npt * npt:
        return lambda a: lib.dot(lib.dot(d, lib.dot(lib.dot(d.T, a), d)), d.T)
    z = thc.z
    return lambda a: lib.dot(z, lib.dot(a, z))


def correlation_potential(thc, mo_coeff, mo_energy, nocc, fock, c_os, shift=0., bch_order=2,
                          weight=1., ncore=None, nquad=8, verbose=None, quad=None,
                          split=None, split_gap=1e-2):
    '''THC-Laplace O2BMP2 correlation potential.

    Arguments as :func:`pycmf.mol.laplace.correlation_potential`, with
    ``thc`` (:class:`pycmf.mol.thc.THC`) and the orbitals instead of the
    integral object.

    Returns:
        v, c0, rdm
    '''
    if bch_order not in (1, 2):
        raise ValueError('bch_order must be 1 or 2')
    log = logger.new_logger(thc.mol, verbose)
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
    if split or (split is None and emin < split_gap):
        special = laplace.special_pairs(mo_energy, nocc, ncore)
        if any(m.any() for m in special):
            raise NotImplementedError(
                'THC-Laplace for determinants with non-negative denominators (special '
                'orbitals) is not implemented; use laplace=True.')
    if emin <= 0:
        raise ValueError('The Laplace quadrature needs a positive gap.')
    emax = max(-(eia[x].min() + eia[y].min()) for x, y in pairs) + shift
    tq, wq, err = laplace.cached_quadrature(quad, emin, emax, nquad, log)
    sq = -c_os * wq * numpy.exp(-shift * tq)
    z = thc.z

    # orbitals at the points and their Laplace-weighted copies
    xmo = [lib.dot(c.T, thc.x) for c in mo_coeff]                    # (nmo, P)
    xo0 = [x[:o] for x, o in zip(xmo, nocc)]
    xv0 = [x[o:] for x, o in zip(xmo, nocc)]
    xo, xv = [], []
    for s in range(nchan):
        eo, ev = mo_energy[s][:nocc[s]], mo_energy[s][nocc[s]:]
        wo = numpy.exp(numpy.outer(tq, eo))
        wo[:, :ncore[s]] = 0.
        wv = numpy.exp(-numpy.outer(tq, ev))
        xo.append([xo0[s] * wo[q][:, None] for q in range(nquad)])
        xv.append([xv0[s] * wv[q][:, None] for q in range(nquad)])
    fov = [f[:o, o:] for f, o in zip(fock, nocc)]

    # first order: c1[:, occ] += 2 X [(Z A) o (Xv0^T Xv^q)] Xo^qT,
    #              c1[:, vir] -= 2 X [(Z A) o (Xo0^T Xo^q)] Xv^qT,
    # A^q = s_q G^{x,q} Z, G^{s,q} = (Xo0^T Xo^q) o (Xv0^T Xv^q);
    # c0 -= weight sum_q <G^{y,q}, Z A^q>;  ft^y = sum_q Xo^q diag(h^q) Xv^qT,
    # h^q = s_q Z g^{x,q}, g^{x,q}_P = sum_ia f_ia Xo^q_iP Xv^q_aP
    c0 = 0.
    ft = [numpy.zeros((o, v)) for o, v in zip(nocc, nvir)]
    gram = [[(lib.dot(xo0[s].T, xo[s][q]), lib.dot(xv0[s].T, xv[s][q]))
             for q in range(nquad)] for s in range(nchan)]
    for x, y in pairs:
        for q in range(nquad):
            ox, vx = gram[x][q]
            oy, vy = gram[y][q]
            a = sq[q] * lib.dot(ox * vx, z)
            za = lib.dot(z, a)
            c0 -= weight * numpy.dot((oy * vy).ravel(), za.ravel())
            oy_ = nocc[y]
            c1[y][:, :oy_] += 2 * _sandwich(xmo[y], za * vy, xo[y][q])
            c1[y][:, oy_:] -= 2 * _sandwich(xmo[y], za * oy, xv[y][q])
            g = numpy.einsum('iP,iP->P', xo[x][q], lib.dot(fov[x], xv[x][q]))
            h = sq[q] * z.dot(g)
            ft[y] += lib.dot(xo[y][q] * h, xv[y][q].T)
    gram = None
    for s in range(nchan):
        c1[s][:nocc[s], nocc[s]:] += 2 * ft[s]
    if bch_order == 1:
        v = [(c + c.T) * .25 for c in c1]
        log.timer('THC-Laplace correlation potential', *cput0)
        return v, c0 * .5, None

    # second order, singles-like term: c1_x[ov] += sum_q Xo^q diag(s_q Z u^q) Xv^qT,
    # u^{y,q}_P = sum_jb Xo^q_jP Xv^q_bP ft^y_jb
    for x, y in pairs:
        for q in range(nquad):
            u = numpy.einsum('jP,jP->P', xo[y][q], lib.dot(ft[y], xv[y][q]))
            hu = sq[q] * z.dot(u)
            c1[x][:nocc[x], nocc[x]:] += lib.dot(xo[x][q] * hu, xv[x][q].T)

    # second order, Fock-amplitude products, for every pair of points (p, q):
    #   O_s = Xo^qT Xo^p, V_s = Xv^qT Xv^p, Of = Xo^qT F_oo Xo^p, Vf = Xv^qT F_vv Xv^p
    #   H = O_x o Vf_x - Of_x o V_x,  M = O_y o V_y,  ZHZ, ZMZ;  w = s_p s_q
    #   c0      -= weight w <H, ZMZ>
    #   c1_y oo += w Xo_y^q [ZHZ o V_y] Xo_y^pT,   c1_y vv -= w Xv_y^q [ZHZ o O_y] Xv_y^pT
    #   c1_x oo += w Xo_x^q [ZMZ o Vf_x] Xo_x^pT,  c1_x vv += w Xv_x^q [ZMZ o Of_x] Xv_x^pT
    #   r_occ_x += w Xo_x^q [ZMZ o V_x] Xo_x^pT,   r_vir_x += w Xv_x^q [ZMZ o O_x] Xv_x^pT
    # the pair (q, p) gives the transposes of (p, q) (F symmetric), so only
    # p <= q is computed and X + X^T added for p < q
    fxo = [[lib.dot(fock[s][:nocc[s], :nocc[s]], xo[s][q]) for q in range(nquad)]
           for s in range(nchan)]
    fxv = [[lib.dot(fock[s][nocc[s]:, nocc[s]:], xv[s][q]) for q in range(nquad)]
           for s in range(nchan)]
    zz = _zsandwich(thc)
    for x, y in pairs:
        ox_, oy_ = nocc[x], nocc[y]
        acc = {k: numpy.zeros_like(a) for k, a in
               (('yoo', c1[y][:oy_, :oy_]), ('yvv', c1[y][oy_:, oy_:]),
                ('xoo', c1[x][:ox_, :ox_]), ('xvv', c1[x][ox_:, ox_:]),
                ('ro', r_occ[x]), ('rv', r_vir[x]))}
        for p in range(nquad):
            for q in range(p, nquad):
                w = sq[p] * sq[q] * (1. if p == q else 2.)
                o_x = lib.dot(xo[x][q].T, xo[x][p])
                v_x = lib.dot(xv[x][q].T, xv[x][p])
                of_x = lib.dot(xo[x][q].T, fxo[x][p])
                vf_x = lib.dot(xv[x][q].T, fxv[x][p])
                if y == x:
                    o_y, v_y = o_x, v_x
                else:
                    o_y = lib.dot(xo[y][q].T, xo[y][p])
                    v_y = lib.dot(xv[y][q].T, xv[y][p])
                h = o_x * vf_x
                h -= of_x * v_x
                zmz = zz(o_y * v_y)
                c0 -= weight * w * numpy.dot(h.ravel(), zmz.ravel())
                zhz = zz(h)
                h = None
                # w/2 (X + X^T) for p < q is added by the final transpose
                acc['yoo'] += w * _sandwich(xo[y][q], zhz * v_y, xo[y][p])
                acc['yvv'] -= w * _sandwich(xv[y][q], zhz * o_y, xv[y][p])
                zhz = None
                acc['xoo'] += w * _sandwich(xo[x][q], zmz * vf_x, xo[x][p])
                acc['xvv'] += w * _sandwich(xv[x][q], zmz * of_x, xv[x][p])
                acc['ro'] += w * _sandwich(xo[x][q], zmz * v_x, xo[x][p])
                acc['rv'] += w * _sandwich(xv[x][q], zmz * o_x, xv[x][p])
                o_x = v_x = of_x = vf_x = o_y = v_y = zmz = None
        sym = {k: (a + a.T) * .5 for k, a in acc.items()}
        c1[y][:oy_, :oy_] += sym['yoo']
        c1[y][oy_:, oy_:] += sym['yvv']
        c1[x][:ox_, :ox_] += sym['xoo']
        c1[x][ox_:, ox_:] += sym['xvv']
        r_occ[x] += sym['ro']
        r_vir[x] += sym['rv']
        log.timer_debug1('THC-Laplace second order, pair %s' % ((x, y),), *cput0)

    for s in range(nchan):
        o = nocc[s]
        c1[s][:, :o] -= fock[s][:, :o].dot(r_occ[s].T)
        c1[s][:, o:] -= fock[s][:, o:].dot(r_vir[s])
    v = [(c + c.T) * .5 for c in c1]
    log.debug('THC-Laplace: %d points on [%.3g, %.3g], quadrature error %.1e, N_P = %d',
              nquad, emin, emax, err, thc.npt)
    log.timer('THC-Laplace correlation potential', *cput0)
    return v, c0, (r_occ, r_vir)
