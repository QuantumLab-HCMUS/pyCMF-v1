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
Correlation potential of OBMP2 with amplitudes restricted to an active space:
frozen core and frozen natural orbitals (FNO) of the virtual space.

The amplitudes carry only active indices: occupied orbitals above the frozen
core and the first ``nva`` virtual orbitals of a rotated virtual basis.  They
are stored with the active dimensions, so memory is O(o_act^2 v_act^2)
instead of O(o^2 v^2).  The one-body potential still has rows for every
orbital: the result equals the masked full-space evaluation (amplitudes
outside the active space set to zero) to rounding error.

Frozen natural orbitals.  The virtual natural orbitals of the unrelaxed
second-order density

    D_ac = sum_ijb t[i,a,j,b] tbar[i,c,j,b]   (+ the second-pair part of the
                                                opposite-spin block)

are computed one occupied orbital at a time (O(o v^2) memory).  The ``nva``
virtual orbitals of largest occupation are kept and made semicanonical with
respect to the orbital energies used in the denominators; the others are
frozen.  The second-order energy lost by the truncation,

    dE2 = E2(all virtuals) - E2(active virtuals),
    E2  = (occ / 2) sum_blocks sum (2 (ia|jb) - d_ijab t[ia,jb]) tbar[ia,jb],

(d_ijab = e_i + e_j - e_a - e_b, the unshifted denominator) is evaluated in the same pass and can be
added to the energy (as in FNO coupled-cluster methods); it does not change
the orbitals.  E2 is the energy of the OBMP2 functional through the
second-order BCH term: for amplitudes scaled by c (O2BMP2) it is
c (2 - c) E2(MP2), not c E2(MP2).

References:
    A. G. Taube and R. J. Bartlett, Collect. Czech. Chem. Commun. 70, 837 (2005)
    A. Landau et al., J. Chem. Phys. 132, 014109 (2010)
'''

import numpy
from pyscf import lib

from pycmf.core import amplitudes
from pycmf.mol import bch


def _bov3(ints, s):
    '''B^Q_ia of channel s as an (naux, o, v) array.'''
    b = ints._bov(s)
    o = ints.nocc[s]
    return b.reshape(b.shape[0], o, -1)


def _ovov_slice(ints, x, y, ox, vx, oy, vy):
    '''(ia|jb) with i in ox, a in vx, j in oy, b in vy (slices of the occupied
    and virtual ranges).'''
    if hasattr(ints, '_bov'):
        bx = _bov3(ints, x)[:, ox, vx]
        by = _bov3(ints, y)[:, oy, vy]
        nq = bx.shape[0]
        out = lib.dot(bx.reshape(nq, -1).T, by.reshape(nq, -1))
        return out.reshape(bx.shape[1], bx.shape[2], by.shape[1], by.shape[2])
    return numpy.ascontiguousarray(ints.ovov(x, y)[ox, vx, oy, vy])


class ActiveInts:
    '''``ovov`` restricted to the active space, for
    :func:`pycmf.core.amplitudes.make_blocks`.'''

    def __init__(self, ints, ncore, nocc, nva):
        self.ints = ints
        self.ncore = ncore
        self.nocc = nocc
        self.nva = nva

    def ovov(self, x, y):
        c, n = self.ncore, self.nva
        return _ovov_slice(self.ints, x, y, slice(c[x], self.nocc[x]), slice(0, n[x]),
                           slice(c[y], self.nocc[y]), slice(0, n[y]))


def _pair_energy(g, t, same_spin):
    if same_spin:
        return numpy.dot(g.ravel(), (t - t.transpose(0, 3, 2, 1)).ravel())
    return numpy.dot(g.ravel(), t.ravel())


def virtual_density(ints, mo_energy, nocc, ncore, c_os, c_ss, shift, occ, holes=(),
                    bch_order=2, density=True):
    '''Virtual block of the unrelaxed second-order density per channel and
    the second-order energy E2 in the full virtual space, built one occupied
    orbital at a time (O(o v^2) memory).

    Args:
        holes : amplitudes ((x, y), (i, a, j, b)) kept at zero (channel
            numbering, full indices; only (x, y) = (0, 1) is supported)
        bch_order : 2 (default): E2 is the energy of the scaled amplitudes
            through the second-order BCH term, (2 (ia|jb) - d_ijab t_ijab)
            tbar[ia,jb] (= c (2 - c) E2(MP2) for scaling c and no level
            shift); 1: the first-order energy (ia|jb) tbar[ia,jb]
        density : False skips the density (E2 only, O(o^2 v^2) work)

    Returns:
        dvir : list of (v, v) arrays
        e2 : E2 = (occ / 2) sum_blocks sum (ia|jb) tbar[ia,jb]
    '''
    nchan = len(nocc)
    nvir = [len(e) - n for e, n in zip(mo_energy, nocc)]
    dvir = [numpy.zeros((v, v)) for v in nvir]
    e2 = 0.
    zero = {}
    for (x, y), (i, a, j, b) in holes:
        if (x, y) != (0, 1):
            raise NotImplementedError('holes in the (%d, %d) block' % (x, y))
        if i >= ncore[0] and j >= ncore[1]:
            zero.setdefault(i, []).append((a, j - ncore[1], b))

    def pass_block(x, y, c, same_spin, second_pair):
        nonlocal e2
        ex = mo_energy[x][:nocc[x]]
        ey = mo_energy[y][:nocc[y]]
        vx = mo_energy[x][nocc[x]:]
        # denominator e_i - e_a + e_j - e_b - shift, as in amplitudes.make_blocks
        vy = mo_energy[y][nocc[y]:] + shift
        e_jb = ey[ncore[y]:, None] - vy[None]
        for i in range(ncore[x], nocc[x]):
            g = _ovov_slice(ints, x, y, slice(i, i + 1), slice(None),
                            slice(ncore[y], nocc[y]), slice(None))[0]
            den = ex[i] - vx[:, None, None] + e_jb[None]
            t = g / den
            if c != 1:
                t *= c
            if (x, y) == (0, 1) and i in zero:
                for idx in zero[i]:
                    t[idx] = 0.
            if same_spin:
                tb = t - t.transpose(2, 1, 0)
            else:
                tb = t
            if bch_order == 2:
                # (2 (ia|jb) - d_ijab t_ijab) tbar, d = e_i + e_j - e_a - e_b
                # (unshifted; t = c (ia|jb) / (d - shift))
                e2 += numpy.dot((2 * g - (den + shift) * t).ravel(), tb.ravel())
            else:
                e2 += numpy.dot(g.ravel(), tb.ravel())
            if not density:
                continue
            v1 = t.shape[0]
            lib.dot(t.reshape(v1, -1), tb.reshape(v1, -1).T, 1, dvir[x], 1)
            if second_pair:
                v2 = t.shape[2]
                lib.dot(t.reshape(-1, v2).T, t.reshape(-1, v2), 1, dvir[y], 1)

    if nchan == 1:
        if c_ss != 0:
            pass_block(0, 0, c_ss, True, False)
        if c_os != 0:
            pass_block(0, 0, c_os, False, False)
        e2 *= occ * .5
    else:
        e_ss = 0.
        if c_ss != 0:
            for x in range(nchan):
                pass_block(x, x, c_ss, True, False)
            e_ss, e2 = e2, 0.
        if c_os != 0:
            pass_block(0, 1, c_os, False, True)
        # same-spin blocks enter E2 with 1/2, the opposite-spin block
        # (counted once here) with 1
        e2 = e_ss * .5 + e2
    return [(d + d.T) * .5 for d in dvir], e2


def natural_orbitals(d):
    '''Eigenvalues (descending) and eigenvectors of a density block.'''
    w, u = numpy.linalg.eigh(d)
    idx = numpy.argsort(-w, kind='stable')
    return w[idx], u[:, idx]


def active_e2(blocks, ints_act, occ, nchan, mo_energy=None):
    '''E2 of active-space amplitude blocks (same convention as
    :func:`virtual_density`).  With ``mo_energy`` (the orbital energies of
    the amplitude denominators, channels of ``ints_act``) E2 is the
    second-order BCH energy (``bch_order=2`` of :func:`virtual_density`),
    otherwise the first-order energy.'''
    e2 = 0.
    for x, y, t, same_spin in blocks:
        g = ints_act.ovov(x, y)
        if mo_energy is not None:
            c, n = ints_act.ncore, ints_act.nocc
            nv = ints_act.nva
            ex, ey = mo_energy[x], mo_energy[y]
            d = (ex[c[x]:n[x], None, None, None] - ex[n[x]:n[x] + nv[x], None, None]
                 + ey[c[y]:n[y], None] - ey[n[y]:n[y] + nv[y]])
            g = 2 * g - d * t
        e2 += _pair_energy(g, t, same_spin)
    if nchan == 1:
        return e2 * occ * .5
    return e2 * .5


def active_e2_amp(blocks, mo_energy, nocc, ncore, nva, c_os, c_ss, shift, occ,
                  bch_order=2):
    ''':func:`active_e2` from the amplitudes alone: t = c (ia|jb) / (d - shift)
    gives (ia|jb) back, so no integral is formed (O(o^2 v^2) work).
    ``mo_energy`` are the orbital energies of the denominators.'''
    nchan = len(nocc)
    e2 = 0.
    for x, y, t, same_spin in blocks:
        c = c_ss if same_spin else c_os
        ex, ey = mo_energy[x], mo_energy[y]
        d = (ex[ncore[x]:nocc[x], None, None, None] - ex[nocc[x]:nocc[x] + nva[x], None, None]
             + ey[ncore[y]:nocc[y], None] - ey[nocc[y]:nocc[y] + nva[y]])
        if bch_order == 2:
            g = (2. / c * (d - shift) - d) * t
        else:
            g = (d - shift) / c * t
        e2 += _pair_energy(g, t, same_spin)
    if nchan == 1:
        return e2 * occ * .5
    return e2 * .5


def no_rotation(e_vir, protect, nos, nkeep):
    '''Rotation of one channel's virtual space to
    [protected | kept NOs | frozen NOs].

    Args:
        e_vir : orbital energies of the virtuals (the denominators)
        protect : indices of virtuals that stay unrotated and active
        nos : NO vectors (descending occupation) in the basis of the other
            virtuals (in increasing index order)
        nkeep : number of NOs kept

    The protected orbitals are unchanged; the kept and the frozen NOs are
    each made diagonal in the orbital energies.  Returns (R, e) with R (v, v)
    and the energies of the rotated virtuals.
    '''
    v = len(e_vir)
    protect = numpy.asarray(protect, dtype=int)
    rest = numpy.setdiff1d(numpy.arange(v), protect)
    r = numpy.zeros((v, v))
    e = numpy.empty(v)
    npr = len(protect)
    r[protect, numpy.arange(npr)] = 1.
    e[:npr] = e_vir[protect]
    col = npr
    for part in (nos[:, :nkeep], nos[:, nkeep:]):
        n = part.shape[1]
        if n == 0:
            continue
        f = (part.T * e_vir[rest]).dot(part)
        ee, w = numpy.linalg.eigh((f + f.T) * .5)
        r[rest, col:col + n] = part.dot(w)
        e[col:col + n] = ee
        col += n
    return r, e


def correlation_potential(ints, blocks, fock, nocc, ncore, nva, bch_order=2, weight=1.):
    '''One-body correlation potential from active-space amplitude blocks.

    Args:
        ints : integral backend updated with the (rotated) orbitals; the
            active virtuals are the first ``nva[s]`` virtual orbitals
        blocks : amplitude blocks of :func:`pycmf.core.amplitudes.make_blocks`
            built on :class:`ActiveInts`
        fock : HF Fock matrices in the (rotated) MO basis
        nocc, ncore, nva : per channel

    Returns:
        v, c0, rdm as :func:`pycmf.mol.bch.correlation_potential`, with v and
        rdm in the full orbital space.
    '''
    nchan = len(fock)
    nmo = [f.shape[0] for f in fock]
    if not blocks:
        return [numpy.zeros_like(f) for f in fock], 0., None
    oact = [slice(c, n) for c, n in zip(ncore, nocc)]
    vact = [slice(n, n + a) for n, a in zip(nocc, nva)]
    act = [numpy.r_[c:n, n:n + a] for c, n, a in zip(ncore, nocc, nva)]
    nocc_a = [n - c for c, n in zip(ncore, nocc)]
    fock_a = [f[a][:, a] for f, a in zip(fock, act)]

    plan = bch._plan(blocks)
    tsum = plan[1]
    if hasattr(ints, 'first_order_from_m'):
        # m^Q_kl over the active occupied and virtual orbitals only
        ms = [None] * nchan
        for (x, y), tb in tsum.items():
            bx = _bov3(ints, x)[:, oact[x], :nva[x]]
            nq = bx.shape[0]
            mx = lib.dot(bx.reshape(nq, -1), tb)
            if ms[y] is None:
                ms[y] = mx
            else:
                ms[y] += mx
        c0, c1 = ints.first_order_from_m(ms, weight, ncore, nva)
    else:
        full = {}
        for (x, y), tb in tsum.items():
            t = numpy.zeros((nocc[x], nmo[x] - nocc[x], nocc[y], nmo[y] - nocc[y]))
            t[ncore[x]:, :nva[x], ncore[y]:, :nva[y]] = tb.reshape(
                nocc_a[x], nva[x], nocc_a[y], nva[y])
            full[x, y] = t
        c0, c1 = ints.first_order(full, weight)
        full = None
    for (x, y), tb in tsum.items():
        fov = numpy.ascontiguousarray(fock[x][oact[x], vact[x]]).reshape(1, -1)
        c1[y][oact[y], vact[y]] += 2 * lib.dot(fov, tb).reshape(nocc_a[y], -1)

    rdm = None
    if bch_order == 2:
        c0_2, c1_2, (r_occ, r_vir) = bch.second_order(blocks, fock_a, nocc_a, weight, plan)
        c0 += c0_2
        r_occ_f, r_vir_f = [], []
        for s in range(nchan):
            a = act[s]
            c1[s][numpy.ix_(a, a)] += c1_2[s]
            if not isinstance(r_occ[s], numpy.ndarray):
                r_occ_f.append(None)
                r_vir_f.append(None)
                continue
            # rows outside the active space: bch.second_order applied
            # -F[p, k] r_occ[k', k] and -F[p, e] r_vir[e, c] to the active
            # rows only
            inact = numpy.setdiff1d(numpy.arange(nmo[s]), a)
            if inact.size:
                c1[s][numpy.ix_(inact, numpy.arange(ncore[s], nocc[s]))] -= \
                    fock[s][numpy.ix_(inact, numpy.arange(ncore[s], nocc[s]))].dot(r_occ[s].T)
                c1[s][numpy.ix_(inact, numpy.arange(nocc[s], nocc[s] + nva[s]))] -= \
                    fock[s][numpy.ix_(inact, numpy.arange(nocc[s], nocc[s] + nva[s]))].dot(
                        r_vir[s])
            # frozen virtual columns of the active virtual rows: the Fock
            # matrix couples active and frozen virtuals in F b
            vfro = slice(nocc[s] + nva[s], nmo[s])
            if nmo[s] > nocc[s] + nva[s]:
                c1[s][vact[s], vfro] -= r_vir[s].dot(fock[s][vact[s], vfro])
            ro = numpy.zeros((nocc[s], nocc[s]))
            ro[oact[s], oact[s]] = r_occ[s]
            rv = numpy.zeros((nmo[s] - nocc[s],) * 2)
            rv[:nva[s], :nva[s]] = r_vir[s]
            r_occ_f.append(ro)
            r_vir_f.append(rv)
        rdm = (r_occ_f, r_vir_f)
    elif bch_order == 1:
        c0 *= .5
        c1 = [a * .5 for a in c1]
    else:
        raise ValueError('bch_order must be 1 or 2')
    v = [(c1[s] + c1[s].T) * .5 for s in range(nchan)]
    return v, c0, rdm


def make_blocks(ints, mo_energy, nocc, ncore, nva, c_os, c_ss, shift):
    '''Active-space amplitude blocks and the active integral view.'''
    ints_a = ActiveInts(ints, ncore, nocc, nva)
    e_a = [numpy.concatenate((e[c:n], e[n:n + a]))
           for e, c, n, a in zip(mo_energy, ncore, nocc, nva)]
    nocc_a = [n - c for c, n in zip(ncore, nocc)]
    return amplitudes.make_blocks(ints_a, e_a, nocc_a, c_os, c_ss, shift), ints_a
