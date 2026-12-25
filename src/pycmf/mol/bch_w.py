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
Double commutator of the fluctuation potential, 1/2 [[W, A], A]_1.  EXPERIMENTAL.

OBMP2 keeps only the Fock operator in the second commutator of the BCH
expansion.  With H = F + W (both normal ordered with respect to the current
determinant) the complete second-order transformation also contains

    1/2 [[W, A], A]_1 = v^W + const,

whose expectation value for canonical HF orbitals and first-order amplitudes
is the third-order energy, E(MP3) - E(MP2).

With antisymmetrised amplitudes t and integrals <pq||rs> over spin orbitals,
and the densities of T^dagger T

    D_ij = -1/2 t_ikab t_jkab           D_ab = 1/2 t_ijac t_ijbc
    G_ijkl = 1/2 t_ijab t_klab          G_abcd = 1/2 t_ijab t_ijcd
    G_jb,ka = t_jlbc t_klac

the result is (R_ijab: terms of the linear CCD residual that contain W)

    R_ijab = 1/2 <ab||cd> t_ijcd + 1/2 <kl||ij> t_klab + P(ij)P(ab) <kb||cj> t_ikac
    E^W    = 1/4 t_ijab R_ijab
    C_pj   = 1/2 <pk||lm> G_jklm - <pa||kb> G_jb,ka
    C_pa   = -1/2 <pb||cd> G_abcd + <pk||aj> G_jb,ka     (column b)
    v^W_pq = <pr||qs> D_rs + ...
        ij : + 1/2 (C_ij + C_ji) + 1/4 (t_ikab R_jkab + i<->j)
        ab : + 1/2 (C_ab + C_ba) - 1/4 (t_ijac R_ijbc + a<->b)
        ia : + C_ia + C_ai + t_ijab S_jb
    S_ia   = 1/2 <ak||cd> t_ikcd - 1/2 <kl||ic> t_klac

It was checked against the explicit operators in Fock space
(tests/test_obmp2w.py); :mod:`pycmf.mol.bch_wthc` has the same term in O(N^5).
Below, every spin-orbital sum is written for the spin
blocks of :mod:`pycmf.core.amplitudes` in chemists' order.

The cost is O(N^6) (v^4 o^2 for the particle ladder) and the full (pq|rs)
tensor is held in memory, O(N^4): this is a method for small systems.
'''

import numpy
from pyscf import lib

from pycmf.core.amplitudes import get_tbar

einsum = lib.einsum


def spin_tensors(blocks, nchan):
    '''Accessor tb(x, y) = tbar[i_x,a_x,j_y,b_y] (None: no such block) for
    x, y = 0, 1; a restricted reference has only one set.'''
    amps = {}
    for b in blocks:
        key = (b[0], b[1]) if nchan == 2 else (0, 0 if b[3] else 1)
        t = get_tbar(b)
        amps[key] = amps[key] + t if key in amps else t

    def tb(x, y):
        if nchan == 1:
            return amps.get((0, int(x != y)))
        return amps.get((x, y))
    return tb


def full_integrals(ints, nchan):
    '''Accessor g(x, y) = (pq|rs).'''
    eri = {}

    def g(x, y):
        if nchan == 1:
            x = y = 0
        if (x, y) not in eri:
            if (y, x) in eri:
                return eri[y, x].transpose(2, 3, 0, 1)
            eri[x, y] = ints.full(x, y)
        return eri[x, y]
    return g


def residual_function(tb, g, o, u):
    '''Function (x, y) -> R[i,a,j,b] of the spins x and y.'''
    spins = (0, 1)

    def ring(x, y):
        '''sum_k,c of <kb||cj> t_ikac for the spins (i_x a_x, j_y b_y)'''
        out = 0.
        for z in spins:
            if tb(x, z) is not None:
                out = out + einsum('iakc,kcjb->iajb', tb(x, z), g(z, y)[o[z], u[z], o[y], u[y]])
        if tb(x, y) is not None:
            out = out - einsum('iakc,kjbc->iajb', tb(x, y), g(y, y)[o[y], o[y], u[y], u[y]])
        return out

    def residual(x, y):
        t, gxy = tb(x, y), g(x, y)
        r = einsum('acbd,icjd->iajb', gxy[u[x], u[x], u[y], u[y]], t)
        r += einsum('kilj,kalb->iajb', gxy[o[x], o[x], o[y], o[y]], t)
        if x == y:
            m = ring(x, x)
            m = m + m.transpose(2, 3, 0, 1)
            r += m - m.transpose(2, 1, 0, 3)
        else:
            r += ring(x, y) + ring(y, x).transpose(2, 3, 0, 1)
            r -= einsum('kibc,kajc->iajb', gxy[o[x], o[x], u[y], u[y]], t)
            r -= einsum('kjac,ickb->iajb', g(y, x)[o[y], o[y], u[x], u[x]], t)
        return r
    return residual


def second_order_w(ints, blocks, nocc, weight=1.):
    '''One-body potential and constant of 1/2 [[W, A], A]_1.

    Args:
        ints : integral backend providing ``full(x, y)``
        blocks : amplitude blocks (see :mod:`pycmf.core.amplitudes`)
        nocc : list of occupation numbers per channel
        weight : 2 for a restricted reference (one channel), else 1

    Returns:
        v : list of symmetric matrices, one per spin channel
        c0 : constant, E^W - weight * sum_x sum_i v_ii
        e_w : expectation value E^W of the term for the current determinant
    '''
    nchan = len(nocc)
    if not blocks:
        return [numpy.zeros((n, n)) for n in ints.nmo], 0., 0.
    return potential(spin_tensors(blocks, nchan), full_integrals(ints, nchan), ints.nmo, nocc,
                     weight)


def potential(tb, g, nmo, nocc, weight=1.):
    '''As :func:`second_order_w`, from the accessors tb and g.'''
    nchan = len(nocc)
    spins = (0, 1)
    o = [slice(0, nocc[x % nchan]) for x in spins]
    u = [slice(nocc[x % nchan], None) for x in spins]
    half = lambda x, y: .5 if x == y else 1.

    def tt(x, y):   # sum_z tbar[x,z] tbar[z,y] over the pair (l_z, c_z)
        out = None
        for z in spins:
            if tb(x, z) is not None and tb(z, y) is not None:
                d = einsum('jblc,lcka->jbka', tb(x, z), tb(z, y))
                out = d if out is None else out + d
        return out

    # intermediates needed for both spins, although a restricted reference
    # returns only the first channel
    dens = []
    for x in spins:
        d = numpy.zeros((nmo[x % nchan],) * 2)
        for y in spins:
            t = tb(x, y)
            if t is not None:
                d[o[x], o[x]] -= half(x, y) * einsum('iakb,jakb->ij', t, t)
                d[u[x], u[x]] += half(x, y) * einsum('iajc,ibjc->ab', t, t)
        dens.append(d)
    s1 = []
    for x in spins:
        s = numpy.zeros((nocc[x % nchan], nmo[x % nchan] - nocc[x % nchan]))
        for y in spins:
            t = tb(x, y)
            if t is None:
                continue
            gxy = g(x, y)
            s = s + einsum('ackd,ickd->ia', gxy[u[x], u[x], o[y], u[y]], t)
            s = s - einsum('kilc,kalc->ia', gxy[o[x], o[x], o[y], u[y]], t)
        s1.append(s)

    residual = residual_function(tb, g, o, u)

    v = []
    e_w = 0.
    for x in range(nchan):
        ox, ux = o[x], u[x]
        n, no = nmo[x], nocc[x]
        oo = numpy.zeros((no, no))
        vv = numpy.zeros((n - no, n - no))
        ov = numpy.zeros((no, n - no))
        c = numpy.zeros((n, n))
        vx = -einsum('psrq,rs->pq', g(x, x), dens[x])
        for y in spins:
            vx += einsum('pqrs,rs->pq', g(x, y), dens[y])
            t = tb(x, y)
            gxy = g(x, y)
            oy, uy = o[y], u[y]
            if t is not None:
                w = half(x, y)
                # ladder densities
                d2 = w * einsum('jakb,lamb->jlkm', t, t)
                c[:, ox] += einsum('plkm,jlkm->pj', gxy[:, ox, oy, oy], d2)
                d2 = w * einsum('iajb,icjd->acbd', t, t)
                c[:, ux] -= einsum('pcbd,acbd->pa', gxy[:, ux, uy, uy], d2)
                # <t, R>
                r = residual(x, y)
                oo += w * einsum('iakb,jakb->ij', t, r)
                vv -= w * einsum('iajc,ibjc->ab', t, r)
                e_w += weight * .5 * w * numpy.dot(t.ravel(), r.ravel())
                ov += einsum('iajb,jb->ia', t, s1[y])
            # ring densities G_jb,ka, with (j,b) and (k,a) of spins x and y ...
            d2 = tt(x, y)
            if d2 is not None:
                c[:, ox] += einsum('pbka,jbka->pj', gxy[:, ux, oy, uy], d2)
                c[:, ux] -= einsum('pjka,jbka->pb', gxy[:, ox, oy, uy], d2)
            # ... and with (j,k) and (a,b) of equal spins
            if x == y:
                d2o = d2v = d2
            elif t is not None:
                d2o = einsum('jclb,kcla->jbka', t, t)
                d2v = einsum('lbjc,lakc->jbka', t, t)
            else:
                d2o = d2v = None
            if d2o is not None:
                c[:, ox] -= einsum('pkab,jbka->pj', gxy[:, ox, uy, uy], d2o)
                c[:, ux] += einsum('pakj,jbka->pb', gxy[:, ux, oy, oy], d2v)

        vx[ox, ox] += .5 * (c[ox, ox] + c[ox, ox].T) + .5 * (oo + oo.T)
        vx[ux, ux] += .5 * (c[ux, ux] + c[ux, ux].T) + .5 * (vv + vv.T)
        ov = ov + c[ox, ux] + c[ux, ox].T
        vx[ox, ux] += ov
        vx[ux, ox] += ov.T
        v.append(vx)
    c0 = e_w - weight * sum(numpy.trace(vx[:n, :n]) for vx, n in zip(v, nocc))
    return v, c0, e_w
