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

Unrestricted version of :mod:`pycmf.pbc.kbch`.  Four spin blocks are
processed explicitly:

  aa (alpha-alpha), bb (beta-beta), ab (alpha-beta), ba (beta-alpha)

Same-spin blocks use antisymmetrised amplitudes, tbar = t - t_exchange (the
exchange amplitude has the same energy denominator as the direct one);
cross-spin blocks have no exchange.  Summed over the blocks that end on one
spin channel this is twice the spin-free tbar of :mod:`pycmf.pbc.kbch`.

The N^Q intermediates from aa and ba are combined into one alpha-channel
accumulator; similarly bb and ab combine into a beta-channel accumulator.
Each channel's accumulated N^Q is then contracted with that channel's
general-index integrals (:meth:`KDFInts.right`) to give the correlation
potential for that spin.
'''

import numpy
from pyscf.lib import logger


def _denominator(e_ia, e_jb, shift):
    return e_ia[:, :, None, None] + e_jb[None, None, :, :] - shift


def _ovov(l_ia, l_jb, scale):
    '''scale * sum_Q L[Q,i,a] L[Q,j,b]'''
    naux = l_ia.shape[0]
    shape = l_ia.shape[1:] + l_jb.shape[1:]
    if 0 in shape:
        return numpy.zeros(shape, dtype=numpy.complex128)
    g = numpy.dot(l_ia.reshape(naux, shape[0] * shape[1]).T,
                  l_jb.reshape(naux, shape[2] * shape[3]))
    g *= scale
    return g.reshape(shape)


def _add_nq(nq, kb, m):
    if kb in nq:
        nq[kb] += m
    else:
        nq[kb] = m.copy()


def correlation_potential(ints_a, ints_b, sym, kconserv,
                          mo_energy_a, mo_energy_b,
                          mo_coeff_a, mo_coeff_b,
                          s1e, fock_a, fock_b,
                          occ_a, vir_a, occ_b, vir_b,
                          c_os=1., c_ss=1., shift=0., bch_order=1, log=None):
    '''One-body correlation potential and constant for unrestricted k-point OBMP2.

    Only bch_order = 1 is implemented (the half-weighted first commutator).

    Args:
        ints_a, ints_b : :class:`KDFInts` for alpha and beta channels
        sym : :class:`KSymmetry`
        kconserv : momentum conservation array
        mo_energy_a/b : orbital energies per k (full zone)
        mo_coeff_a/b : orbital coefficients per k (full zone)
        s1e : overlap matrices per k (full zone)
        fock_a/b : HF Fock matrices in MO basis per k (full zone)
        occ_a/b, vir_a/b : index arrays of occupied/virtual per k
        c_os, c_ss : opposite-spin and same-spin scaling
        shift : level shift
        bch_order : must be 1

    Returns:
        v_a, v_b : lists over IBZ of Hermitian correlation-potential matrices
        c0 : scalar constant per unit cell
        rdm : None
    '''
    if bch_order != 1:
        raise NotImplementedError('kubch only supports bch_order=1')
    if log is None:
        log = logger.Logger(verbose=0)

    nk = sym.nkpts
    ibz = sym.ibz2bz
    nibz = len(ibz)
    exchange = c_ss != 0

    e_o_a = [numpy.asarray(mo_energy_a[k])[occ_a[k]] for k in range(nk)]
    e_v_a = [numpy.asarray(mo_energy_a[k])[vir_a[k]] for k in range(nk)]
    e_o_b = [numpy.asarray(mo_energy_b[k])[occ_b[k]] for k in range(nk)]
    e_v_b = [numpy.asarray(mo_energy_b[k])[vir_b[k]] for k in range(nk)]

    nmo_a = [len(occ_a[k]) + len(vir_a[k]) for k in range(nk)]
    nmo_b = [len(occ_b[k]) + len(vir_b[k]) for k in range(nk)]

    z = lambda *s: numpy.zeros(s, dtype=numpy.complex128)
    cb_a = [z(nmo_a[ibz[i]], len(occ_a[ibz[i]])) for i in range(nibz)]
    cb_b = [z(nmo_b[ibz[i]], len(occ_b[ibz[i]])) for i in range(nibz)]
    pa_a = [z(len(vir_a[k]), nmo_a[k]) for k in range(nk)]
    pa_b = [z(len(vir_b[k]), nmo_b[k]) for k in range(nk)]
    c0 = 0.
    f_ov_a = [numpy.asarray(fock_a[k])[numpy.ix_(occ_a[k], vir_a[k])] for k in range(nk)]
    f_ov_b = [numpy.asarray(fock_b[k])[numpy.ix_(occ_b[k], vir_b[k])] for k in range(nk)]
    y1_a = [z(len(vir_a[k]), len(occ_a[k])) for k in ibz]
    y1_b = [z(len(vir_b[k]), len(occ_b[k])) for k in ibz]

    for i_ibz, kj in enumerate(ibz):
        wt = float(sym.star[i_ibz])
        row_j_a = ints_a.row(kj)
        row_j_b = ints_b.row(kj)
        nq_a = {}
        nq_b = {}

        for ki in range(nk):
            row_i_a = ints_a.row(ki)
            row_i_b = ints_b.row(ki)

            for ka in range(nk):
                kb = kconserv[ki, ka, kj]

                # ============================================================
                # Same-spin AA: alpha i,a at (ki,ka); alpha j,b at (kj,kb)
                # Exchange amplitude: same denominator as the direct one
                # ============================================================
                if c_ss != 0:
                    la = row_i_a[ka]
                    lb = row_j_a[kb]
                    no_i, nv_a_i = la.shape[1], la.shape[2]
                    no_j, nv_b_j = lb.shape[1], lb.shape[2]
                    if no_i > 0 and nv_a_i > 0 and no_j > 0 and nv_b_j > 0:
                        g = _ovov(la, lb, 1. / nk)
                        D = _denominator(e_o_a[ki][:, None] - e_v_a[ka],
                                         e_o_a[kj][:, None] - e_v_a[kb], shift)
                        t = c_ss * numpy.conj(g) / D

                        if exchange:
                            # Exchange integral and denominator
                            lxa = row_i_a[kb]
                            gx_raw = _ovov(lxa, row_j_a[ka], 1. / nk)
                            gx_tr = gx_raw.transpose(0, 3, 2, 1)
                            tx = c_ss * numpy.conj(gx_tr) / D
                            tbar = t - tx
                        else:
                            tbar = t

                        c0 -= wt * numpy.dot(tbar.ravel(), g.ravel()).real
                        naux = la.shape[0]
                        m = numpy.dot(la.reshape(naux, no_i * nv_a_i),
                                      tbar.reshape(no_i * nv_a_i, no_j * nv_b_j))
                        _add_nq(nq_a, kb, m.reshape(naux, no_j, nv_b_j))
                        if ki == ka:
                            # singles-like term f_ia tbar
                            y = numpy.dot(f_ov_a[ki].ravel(), tbar.reshape(no_i * nv_a_i, no_j * nv_b_j))
                            y1_a[i_ibz] += y.reshape(no_j, nv_b_j).T

                # ============================================================
                # Same-spin BB: beta i,a at (ki,ka); beta j,b at (kj,kb)
                # ============================================================
                if c_ss != 0:
                    la = row_i_b[ka]
                    lb = row_j_b[kb]
                    no_i, nv_a_i = la.shape[1], la.shape[2]
                    no_j, nv_b_j = lb.shape[1], lb.shape[2]
                    if no_i > 0 and nv_a_i > 0 and no_j > 0 and nv_b_j > 0:
                        g = _ovov(la, lb, 1. / nk)
                        D = _denominator(e_o_b[ki][:, None] - e_v_b[ka],
                                         e_o_b[kj][:, None] - e_v_b[kb], shift)
                        t = c_ss * numpy.conj(g) / D

                        if exchange:
                            lxa = row_i_b[kb]
                            gx_raw = _ovov(lxa, row_j_b[ka], 1. / nk)
                            gx_tr = gx_raw.transpose(0, 3, 2, 1)
                            tx = c_ss * numpy.conj(gx_tr) / D
                            tbar = t - tx
                        else:
                            tbar = t

                        c0 -= wt * numpy.dot(tbar.ravel(), g.ravel()).real
                        naux = la.shape[0]
                        m = numpy.dot(la.reshape(naux, no_i * nv_a_i),
                                      tbar.reshape(no_i * nv_a_i, no_j * nv_b_j))
                        _add_nq(nq_b, kb, m.reshape(naux, no_j, nv_b_j))
                        if ki == ka:
                            # singles-like term f_ia tbar
                            y = numpy.dot(f_ov_b[ki].ravel(), tbar.reshape(no_i * nv_a_i, no_j * nv_b_j))
                            y1_b[i_ibz] += y.reshape(no_j, nv_b_j).T

                # ============================================================
                # Cross-spin AB: alpha i,a at (ki,ka); beta j,b at (kj,kb)
                # → contributes to c1_beta
                # ============================================================
                if c_os != 0:
                    la = row_i_a[ka]
                    lb = row_j_b[kb]
                    no_i, nv_a_i = la.shape[1], la.shape[2]
                    no_j, nv_b_j = lb.shape[1], lb.shape[2]
                    if no_i > 0 and nv_a_i > 0 and no_j > 0 and nv_b_j > 0:
                        g = _ovov(la, lb, 1. / nk)
                        D = _denominator(e_o_a[ki][:, None] - e_v_a[ka],
                                         e_o_b[kj][:, None] - e_v_b[kb], shift)
                        t = c_os * numpy.conj(g) / D
                        c0 -= wt * numpy.dot(t.ravel(), g.ravel()).real
                        naux = la.shape[0]
                        m = numpy.dot(la.reshape(naux, no_i * nv_a_i),
                                      t.reshape(no_i * nv_a_i, no_j * nv_b_j))
                        _add_nq(nq_b, kb, m.reshape(naux, no_j, nv_b_j))
                        if ki == ka:
                            # singles-like term f_ia tbar
                            y = numpy.dot(f_ov_a[ki].ravel(), t.reshape(no_i * nv_a_i, no_j * nv_b_j))
                            y1_b[i_ibz] += y.reshape(no_j, nv_b_j).T

                # ============================================================
                # Cross-spin BA: beta i,a at (ki,ka); alpha j,b at (kj,kb)
                # → contributes to c1_alpha
                # ============================================================
                if c_os != 0:
                    la = row_i_b[ka]
                    lb = row_j_a[kb]
                    no_i, nv_a_i = la.shape[1], la.shape[2]
                    no_j, nv_b_j = lb.shape[1], lb.shape[2]
                    if no_i > 0 and nv_a_i > 0 and no_j > 0 and nv_b_j > 0:
                        g = _ovov(la, lb, 1. / nk)
                        D = _denominator(e_o_b[ki][:, None] - e_v_b[ka],
                                         e_o_a[kj][:, None] - e_v_a[kb], shift)
                        t = c_os * numpy.conj(g) / D
                        c0 -= wt * numpy.dot(t.ravel(), g.ravel()).real
                        naux = la.shape[0]
                        m = numpy.dot(la.reshape(naux, no_i * nv_a_i),
                                      t.reshape(no_i * nv_a_i, no_j * nv_b_j))
                        _add_nq(nq_a, kb, m.reshape(naux, no_j, nv_b_j))
                        if ki == ka:
                            # singles-like term f_ia tbar
                            y = numpy.dot(f_ov_b[ki].ravel(), t.reshape(no_i * nv_a_i, no_j * nv_b_j))
                            y1_a[i_ibz] += y.reshape(no_j, nv_b_j).T

        # ---- Right contractions ----
        # The factor 2 from [H,A]_1 is implicit in having all 4 spin blocks
        # contribute to the N^Q intermediates; the partner block of each spin
        # pair provides the second contraction.
        for kb, n in nq_a.items():
            l_og, l_gv = ints_a.right(kj, kb)
            naux, no_j_a, nv_b_a = n.shape
            nmo_j = l_gv.shape[1]
            x = numpy.dot(l_gv.transpose(1, 0, 2).reshape(nmo_j, naux * nv_b_a),
                          n.transpose(1, 0, 2).reshape(no_j_a, naux * nv_b_a).T)
            cb_a[i_ibz] += (1. / nk) * x
            x = numpy.dot(n.reshape(naux * no_j_a, nv_b_a).T,
                          l_og.reshape(naux * no_j_a, l_og.shape[2]))
            pa_a[kb] -= (wt / nk) * x

        for kb, n in nq_b.items():
            l_og, l_gv = ints_b.right(kj, kb)
            naux, no_j_b, nv_b_b = n.shape
            nmo_j = l_gv.shape[1]
            x = numpy.dot(l_gv.transpose(1, 0, 2).reshape(nmo_j, naux * nv_b_b),
                          n.transpose(1, 0, 2).reshape(no_j_b, naux * nv_b_b).T)
            cb_b[i_ibz] += (1. / nk) * x
            x = numpy.dot(n.reshape(naux * no_j_b, nv_b_b).T,
                          l_og.reshape(naux * no_j_b, l_og.shape[2]))
            pa_b[kb] -= (wt / nk) * x

    # ---- Assembly ----
    c0 /= nk

    full_a, full_b = [], []
    for k in range(nk):
        p = numpy.zeros((nmo_a[k], nmo_a[k]), dtype=numpy.complex128)
        if pa_a[k].size:
            p[vir_a[k]] += pa_a[k]
        full_a.append(p)
        p = numpy.zeros((nmo_b[k], nmo_b[k]), dtype=numpy.complex128)
        if pa_b[k].size:
            p[vir_b[k]] += pa_b[k]
        full_b.append(p)

    c1_a_sym = sym.symmetrize([full_a], mo_coeff_a, s1e)[0]
    c1_b_sym = sym.symmetrize([full_b], mo_coeff_b, s1e)[0]

    for i_ibz, k in enumerate(ibz):
        c1_a_sym[i_ibz][:, :len(occ_a[k])] += cb_a[i_ibz]
        c1_b_sym[i_ibz][:, :len(occ_b[k])] += cb_b[i_ibz]
        c1_a_sym[i_ibz][numpy.ix_(vir_a[k], occ_a[k])] += y1_a[i_ibz]
        c1_b_sym[i_ibz][numpy.ix_(vir_b[k], occ_b[k])] += y1_b[i_ibz]

    # BCH order 1
    c0 *= 0.5
    c1_a_sym = [c * 0.5 for c in c1_a_sym]
    c1_b_sym = [c * 0.5 for c in c1_b_sym]

    v_a = [c + c.conj().T for c in c1_a_sym]
    v_b = [c + c.conj().T for c in c1_b_sym]

    return v_a, v_b, float(c0), None
