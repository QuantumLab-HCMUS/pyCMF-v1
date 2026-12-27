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
Correlation potential of unrestricted OBMP2 with k-point sampling.
EXPERIMENTAL.

Unrestricted version of :mod:`pycmf.pbc.kbch`, BCH orders 1 and 2.

Spin blocks.  An unrestricted reference has the four amplitude blocks
(x, y) = aa, bb, ab, ba of :mod:`pycmf.core.amplitudes`: the pair (i,a) has
spin x, the pair (j,b) spin y, and

    t_xy[i,a,j,b]    = c conj(g_xy[i,a,j,b]) / (e_i - e_a + e_j - e_b - shift)
    tbar_xy          = t_xy - t_xy(exchange)       (x = y, c = c_ss)
    tbar_xy          = t_xy                        (x != y, c = c_os)

with g = (ia|jb)/Nk.  The terms linear in the amplitudes contain tbar_xy, the
quadratic ones t_xy tbar_xy, so that the linear terms carry c and the
quadratic ones c^2, as in the molecular code (:mod:`pycmf.mol.bch`).

Reduction to the restricted kernel.  As in :mod:`pycmf.pbc.kbch`, every term
is written with its free indices on the pair (j,b) ("j terms" on kj, "b terms"
on kb): the terms of a block (x,y) that the molecular formulation attaches to
(i,a) are the (j,b) terms of the partner block (y,x) (pair symmetry
t_xy[i,a,j,b] = t_yx[j,b,i,a]), and all four blocks are summed.  The
potential of spin channel y is then accumulated from the blocks (y,y) and
(x,y), x != y, with the kernel of the restricted code
(:func:`pycmf.pbc.kbch._triple`) applied to half of the block amplitudes:

    same spin      alpha = beta = c_ss/2       (linear terms)
                   alpha = beta = c_ss^2/2     (quadratic terms)
    opposite spin  alpha = c_os/2, beta = 0    (linear terms)
                   alpha = c_os^2/2, beta = 0  (quadratic terms)

For a closed-shell reference the sum over x of these coefficients is that of
the spin-summed restricted amplitude, alpha = (c_ss + c_os)/2, beta = c_ss/2
(and the squares), so that the potential of either channel equals the
restricted one term by term.  The constant of :func:`kbch._triple` counts
both spins of the restricted case; summed over the two channels here it is
halved.

The singles-like term  y1_y[b,j] = sum_{x,ia} f_x[i,a] tbar_xy[i,a,j,b]
(momentum-diagonal quadruples ki = ka) enters linearly, and at second order
once more through

    c_y[j,b] += sum_x sum_{ia} y1_x[a,i] conj(tbar_xy[i,a,j,b]) / 2,

which couples the two channels (:func:`_singles_term`).

k-point symmetry and the little group of kj are used exactly as in
:mod:`pycmf.pbc.kbch`, per spin channel; both channels must have the
symmetry of the crystal.
'''

import numpy
from pyscf.lib import logger

from pycmf.core import mpi
from pycmf.pbc.kbch import _Sums, _denominator, _ovov, _triple, kb_orbits


def _coefficients(c_os, c_ss):
    '''(linear, quadratic) coefficients (alpha, beta) of the same-spin and
    of the opposite-spin blocks for :func:`pycmf.pbc.kbch._triple`.'''
    same = ((.5 * c_ss, .5 * c_ss), (.5 * c_ss**2, .5 * c_ss**2))
    opposite = ((.5 * c_os, 0.), (.5 * c_os**2, 0.))
    return same, opposite


def _channel(y, ints, sym, kconserv, e_o, e_v, f_oo, f_vv, f_ov, nmo, occ, vir,
             c_os, c_ss, shift, second, little_group, timing):
    '''Partial sums of spin channel y (blocks (y, y) and (1-y, y)).'''
    nk = sym.nkpts
    coef_ss, coef_os = _coefficients(c_os, c_ss)
    sources = []
    if c_ss != 0:
        sources.append((y, coef_ss, True))
    if c_os != 0:
        sources.append((1 - y, coef_os, False))
    sums = _Sums(sym, nmo[y], occ[y], vir[y])
    my_ki = mpi.split(range(nk))
    nreduced = 0
    for i_ibz, kj in enumerate(sym.ibz2bz):
        star = float(sym.star[i_ibz])
        row_j = ints[y].row(kj)
        nq = {}
        t0 = logger.perf_counter()
        orbits = kb_orbits(sym, kj)
        # the criterion of kbch (cost of the same-spin block)
        reduced = little_group and 3 * len(orbits) < 2 * nk
        kb_weight = dict(orbits) if reduced else None
        nreduced += reduced
        for ki in my_ki:
            for x, coef, same in sources:
                row_i = ints[x].row(ki)

                def triple(ka, kb, la, g, gx, weight, jweight):
                    blocks = ((f_oo[x][ki], f_oo[y][kj], f_vv[x][ka], f_vv[y][kb])
                              if second else None)
                    e = _denominator(e_o[x][ki][:, None] - e_v[x][ka],
                                     e_o[y][kj][:, None] - e_v[y][kb], shift)
                    _triple(sums, i_ibz, weight, kb, la, g, gx, e, blocks, coef, nq, second,
                            f_ov[x][ki] if ki == ka else None, jweight=jweight)

                if reduced:
                    for kb, w in orbits:
                        ka = kconserv[ki, kb, kj]
                        la, lb = row_i[ka], row_j[kb]
                        if la.shape[1] == 0 or lb.shape[1] == 0:
                            continue
                        g = _ovov(la, lb, 1. / nk)
                        if not same:
                            gx = None
                        elif ka == kb:
                            gx = g
                        else:
                            gx = _ovov(row_i[kb], row_j[ka], 1. / nk)
                        triple(ka, kb, la, g, gx, star * w, w)
                elif not same:
                    for ka in range(nk):
                        kb = kconserv[ki, ka, kj]
                        la, lb = row_i[ka], row_j[kb]
                        if la.shape[1] == 0 or lb.shape[1] == 0:
                            continue
                        triple(ka, kb, la, _ovov(la, lb, 1. / nk), None, star, 1.)
                else:
                    done = numpy.zeros(nk, dtype=bool)
                    for ka in range(nk):
                        if done[ka]:
                            continue
                        kb = kconserv[ki, ka, kj]
                        la, lb = row_i[ka], row_j[kb]
                        pair = kb != ka
                        done[ka] = done[kb] = True
                        if la.shape[1] == 0 or lb.shape[1] == 0:
                            continue
                        g = _ovov(la, lb, 1. / nk)
                        if pair:
                            lxa = row_i[kb]
                            gx = _ovov(lxa, row_j[ka], 1. / nk)
                        else:
                            gx = g
                        triple(ka, kb, la, g, gx, star, 1.)
                        if pair:
                            # the exchange partner (ki, kb, kj, ka) shares the integrals
                            triple(kb, ka, lxa, gx, g, star, 1.)
        timing[0] += logger.perf_counter() - t0

        # contraction with the integrals that carry a general orbital index
        t0 = logger.perf_counter()
        for kb, n in nq.items():
            w = 1. if kb_weight is None else kb_weight[kb]
            l_og, l_gv = ints[y].right(kj, kb)
            naux, no_j, nv_b = n.shape
            x = numpy.dot(n.reshape(naux * no_j, nv_b).T, l_og.reshape(naux * no_j, l_og.shape[2]))
            sums.pa[kb] -= (2. * star * w / nk) * x
            nmo_j = l_gv.shape[1]
            x = numpy.dot(l_gv.transpose(1, 0, 2).reshape(nmo_j, naux * nv_b),
                          n.transpose(1, 0, 2).reshape(no_j, naux * nv_b).T)
            sums.cb[i_ibz] += (2. * w / nk) * x
        nq = None
        timing[1] += logger.perf_counter() - t0
    timing[2] += nreduced
    return sums.reduce()


def _assemble(sums, sym, mo_coeff, s1e, fock, occ, vir, nmo, second):
    '''Complete one-body matrices of one channel on the irreducible k-points
    (as in :func:`pycmf.pbc.kbch.correlation_potential`).

    Returns:
        c1 : list over the irreducible k-points (before the singles term and
            the Hermitian part)
        y1 : complete y1 [b,j] on the irreducible k-points (None for BCH 1)
        rdm : (y4, y5) blocks on the irreducible k-points (None for BCH 1)
    '''
    nk = sym.nkpts
    full, y5full, y4full, y1full = [], [], [], []
    for k in range(nk):
        p = numpy.zeros((nmo[k], nmo[k]), dtype=numpy.complex128)
        p[vir[k]] += sums.pa[k]
        p[numpy.ix_(vir[k], vir[k])] += sums.pvv[k]
        full.append(p)
        y = numpy.zeros_like(p)
        y[numpy.ix_(vir[k], vir[k])] = sums.y5[k]
        y5full.append(y)
        y4full.append(numpy.zeros_like(p))
        y1full.append(numpy.zeros_like(p))
    for i_ibz, k in enumerate(sym.ibz2bz):
        star = float(sym.star[i_ibz])
        o, v = occ[k], vir[k]
        p = full[k]
        p[:, o] += star * sums.cb[i_ibz]
        p[numpy.ix_(v, o)] += star * sums.y1[i_ibz]
        if second:
            p[numpy.ix_(o, o)] += star * sums.coo[i_ibz]
        y4full[k][numpy.ix_(o, o)] = star * sums.y4[i_ibz]
        y1full[k][numpy.ix_(v, o)] = star * sums.y1[i_ibz]
    if not second:
        c1, = sym.symmetrize([full], mo_coeff, s1e)
        return c1, None, None
    c1, y5, y4, y1 = sym.symmetrize([full, y5full, y4full, y1full], mo_coeff, s1e)
    y4 = [y[numpy.ix_(occ[k], occ[k])] for y, k in zip(y4, sym.ibz2bz)]
    y1 = [y[numpy.ix_(vir[k], occ[k])] for y, k in zip(y1, sym.ibz2bz)]
    y5 = [y[numpy.ix_(vir[k], vir[k])] for y, k in zip(y5, sym.ibz2bz)]
    for i_ibz, k in enumerate(sym.ibz2bz):
        o, v = occ[k], vir[k]
        c = c1[i_ibz]
        c[o, :] -= y4[i_ibz].dot(fock[k][o, :])
        c[:, v] -= fock[k][:, v].dot(y5[i_ibz])
    return c1, y1, (y4, y5)


def _singles_term(c1, ints, sym, y1_ibz, e_o, e_v, occ, vir, c_os, c_ss, shift):
    '''c_y[j,b](kj) += sum_x sum_{ki} sum_{ia} y1_x[a,i](ki) conj(tb_xy[i,a,j,b])
    over the momentum-diagonal quadruples (ki, ki, kj, kj), with tb the half
    block amplitudes of :func:`_coefficients`.'''
    nk = sym.nkpts
    if max((abs(y).max() if y.size else 0.) for ys in y1_ibz for y in ys) < 1e-14:
        return
    y1 = [sym.expand_matrix(ys) for ys in y1_ibz]
    same, opposite = _coefficients(c_os, c_ss)
    a_ss, b_ss = same[0]
    a_os = opposite[0][0]
    my_ki = mpi.split(range(nk))
    for y in (0, 1):
        out = []
        for i_ibz, kj in enumerate(sym.ibz2bz):
            row_j = ints[y].row(kj)
            acc = numpy.zeros((len(occ[y][kj]), len(vir[y][kj])), dtype=numpy.complex128)
            for ki in my_ki:
                for x in (0, 1):
                    is_same = x == y
                    if (is_same and c_ss == 0) or (not is_same and c_os == 0):
                        continue
                    row_i = ints[x].row(ki)
                    g = _ovov(row_i[ki], row_j[kj], 1. / nk)
                    if g.size == 0:
                        continue
                    e = _denominator(e_o[x][ki][:, None] - e_v[x][ki],
                                     e_o[y][kj][:, None] - e_v[y][kj], shift)
                    # conj(tbar) of the half block amplitudes
                    if is_same:
                        gx = _ovov(row_i[kj], row_j[ki], 1. / nk)
                        tb = (a_ss * g - b_ss * gx.transpose(0, 3, 2, 1)) / e
                    else:
                        tb = a_os * (g / e)
                    no_i, nv_a, no_j, nv_b = tb.shape
                    acc += y1[x][ki].T.ravel().dot(
                        tb.reshape(no_i * nv_a, no_j * nv_b)).reshape(no_j, nv_b)
            out.append(acc)
        out = mpi.allreduce(out)
        for i_ibz, k in enumerate(sym.ibz2bz):
            c1[y][i_ibz][numpy.ix_(occ[y][k], vir[y][k])] += out[i_ibz]


def correlation_potential(ints, sym, kconserv, mo_energy, mo_coeff, s1e, fock, occ, vir,
                          c_os=1., c_ss=1., shift=0., bch_order=2, log=None, little_group=True):
    '''One-body correlation potential and constant of unrestricted k-point OBMP2.

    Args:
        ints : pair (alpha, beta) of :class:`pycmf.pbc.kintegrals.KDFInts`,
            each updated for the orbitals of its channel
        sym : :class:`pycmf.pbc.ksymm.KSymmetry`
        kconserv : momentum conservation table of PySCF
        mo_energy, mo_coeff, fock : pairs (alpha, beta) of lists over all
            k-points of the full zone (gauge of ``sym.expand``): orbital
            energies, orbitals and HF Fock matrices in the MO basis
        s1e : overlap matrices (full zone)
        occ, vir : pairs (alpha, beta) of lists of index arrays of the
            correlated occupied / virtual orbitals
        c_os, c_ss : scaling of opposite-spin and same-spin amplitudes
        shift : level shift of the denominators
        bch_order : 2 (default) or 1, as for molecules
        little_group : allow the reduction of the sum over kb by the little
            group of kj (see :mod:`pycmf.pbc.kbch`)

    Returns:
        v : pair (alpha, beta) of lists over the irreducible k-points of
            Hermitian MO matrices
        c0 : constant (per unit cell)
        rdm : pair (alpha, beta) of (r_occ, r_vir), lists over the irreducible
            k-points (the convention of :mod:`pycmf.pbc.kbch`; None for
            bch_order = 1)
    '''
    if bch_order not in (1, 2):
        raise ValueError('bch_order must be 1 or 2')
    nk = sym.nkpts
    second = bch_order == 2
    nmo = [[f.shape[0] for f in fock[s]] for s in (0, 1)]
    if c_ss == 0 and c_os == 0:
        v = tuple([numpy.zeros((n, n), dtype=complex) for n in (nmo[s][k] for k in sym.ibz2bz)]
                  for s in (0, 1))
        return v, 0., None
    e_o = [[numpy.asarray(mo_energy[s][k])[occ[s][k]] for k in range(nk)] for s in (0, 1)]
    e_v = [[numpy.asarray(mo_energy[s][k])[vir[s][k]] for k in range(nk)] for s in (0, 1)]
    f_oo = [[fock[s][k][numpy.ix_(occ[s][k], occ[s][k])] for k in range(nk)] for s in (0, 1)]
    f_vv = [[fock[s][k][numpy.ix_(vir[s][k], vir[s][k])] for k in range(nk)] for s in (0, 1)]
    f_ov = [[fock[s][k][numpy.ix_(occ[s][k], vir[s][k])] for k in range(nk)] for s in (0, 1)]

    timing = [0., 0., 0]
    c0 = numpy.zeros(2)
    c1, y1, rdm = [], [], []
    for y in (0, 1):
        sums = _channel(y, ints, sym, kconserv, e_o, e_v, f_oo, f_vv, f_ov, nmo, occ, vir,
                        c_os, c_ss, shift, second, little_group, timing)
        # kbch._triple counts the constant of both spins of a restricted
        # reference: half of it per channel
        c0 += .5 * sums.c0 / nk
        c, y1_y, rdm_y = _assemble(sums, sym, mo_coeff[y], s1e, fock[y], occ[y], vir[y],
                                   nmo[y], second)
        c1.append(c)
        y1.append(y1_y)
        rdm.append(rdm_y)
        sums = None
    if log is not None:
        log.debug1('  amplitudes and sums %.2f s, general-index contraction %.2f s (rank %d); '
                   'little-group reduction for %d of %d (k-point, spin) pairs',
                   timing[0], timing[1], mpi.rank, timing[2], 2 * sym.nibz)

    if second:
        _singles_term(c1, ints, sym, y1, e_o, e_v, occ, vir, c_os, c_ss, shift)
        c0 = c0[0] + c0[1]
        rdm = tuple(rdm)
    else:
        c1 = [[c * .5 for c in cs] for cs in c1]
        c0 = c0[0] * .5
        rdm = None
    v = tuple([c + c.conj().T for c in cs] for cs in c1)
    return v, float(c0), rdm
