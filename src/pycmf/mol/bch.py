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
Correlation potential of OBMP2.

The OBMP2 Hamiltonian is the cumulant-reduced, second-order canonical
transformation of the electronic Hamiltonian,

    H_OBMP2 = H_HF + [H, A]_1 + 1/2 [[F, A], A]_1 = F + v + const,

where A is the anti-Hermitian doubles operator built from the first-order
amplitudes and [...]_1 denotes the reduction to one-body operators and
constants.  This module evaluates the one-body potential ``v`` and the
constant for an arbitrary list of amplitude spin blocks, so that restricted
and unrestricted references share the same code.

References:
    T. N. Lan and T. Yanai, J. Chem. Phys. 138, 224108 (2013)
    L. N. Tran, J. Phys. Chem. A 125, 9242 (2021)
'''

import numpy
from pyscf import lib
from scipy.linalg import blas

from pycmf.core.amplitudes import get_tbar


# ---------------------------------------------------------------------------
# Contractions of two amplitude-shaped arrays a[i,a,j,b] and b[.,.,.,.],
# written as GEMMs.  "left" keeps one index of the first pair (i,a) and sums
# over the rest; "right" keeps one index of the second pair (j,b).

def _left_oo(a, b):
    '''sum_{ajb} a[i,a,j,b] b[k,a,j,b]'''
    o = a.shape[0]
    return lib.dot(a.reshape(o, -1), b.reshape(o, -1).T)


def _left_vv(a, b):
    '''sum_{ijb} a[i,a,j,b] b[i,c,j,b]'''
    o, v = a.shape[:2]
    out = numpy.zeros((v, v))
    for i in range(o):
        lib.dot(a[i].reshape(v, -1), b[i].reshape(v, -1).T, 1, out, 1)
    return out


def _right_vv(a, b):
    '''sum_{iaj} a[i,a,j,b] b[i,a,j,d]'''
    v = a.shape[3]
    return lib.dot(a.reshape(-1, v).T, b.reshape(-1, v))


def _sym(c):
    '''Full symmetric matrix from the upper triangle written by dsyrk.'''
    return numpy.triu(c) + numpy.triu(c, 1).T


def _left_oo_sym(a):
    '''_left_oo(a, a) = A A^T with A = a as an (o, v o v) matrix, by dsyrk.'''
    x = a.reshape(a.shape[0], -1)            # C (o, k) is F (k, o)
    return _sym(blas.dsyrk(1., x.T, trans=1))


def _left_vv_sym(a):
    '''_left_vv(a, a) = sum_i a[i] a[i]^T, by dsyrk.'''
    o, v = a.shape[:2]
    c = numpy.zeros((v, v), order='F')
    for i in range(o):
        x = a[i].reshape(v, -1)
        c = blas.dsyrk(1., x.T, beta=1., c=c, trans=1, overwrite_c=1)
    return _sym(c)


def _right_vv_sym(a):
    '''_right_vv(a, a) = A^T A with A = a as an (o v o, v) matrix, by dsyrk.'''
    x = a.reshape(-1, a.shape[3])            # C (n, v) is F (v, n)
    return _sym(blas.dsyrk(1., x.T, trans=0))


def _is_symmetric(f):
    return numpy.allclose(f, f.T, rtol=0, atol=1e-12 * (abs(f).max() + 1e-300))


def _right_oo(a, b, max_memory=None):
    '''sum_{iab} a[i,a,j,b] b[i,a,k,b], in chunks of the pair (i,a) so that
    the transposed copies stay small.'''
    if max_memory is None:
        max_memory = _CHUNK_MB
    o1, v1, o, v = a.shape
    nov = o1 * v1
    a2 = a.reshape(nov, o, v)
    b2 = b.reshape(nov, o, v)
    blk = max(1, min(nov, int(max_memory * 1e6 / 16 / (o * v))))
    if a is b:
        # symmetric: one transposed copy per chunk and dsyrk
        c = numpy.zeros((o, o), order='F')
        for p0 in range(0, nov, blk):
            p1 = min(nov, p0 + blk)
            x = numpy.ascontiguousarray(a2[p0:p1].transpose(1, 0, 2)).reshape(o, -1)
            c = blas.dsyrk(1., x.T, beta=1., c=c, trans=1, overwrite_c=1)
        return _sym(c)
    out = numpy.zeros((o, o))
    for p0 in range(0, nov, blk):
        p1 = min(nov, p0 + blk)
        x = numpy.ascontiguousarray(a2[p0:p1].transpose(1, 0, 2)).reshape(o, -1)
        y = numpy.ascontiguousarray(b2[p0:p1].transpose(1, 0, 2)).reshape(o, -1)
        lib.dot(x, y.T, 1, out, 1)
    return out


def _mat(t):
    '''Amplitude block as an (o_x v_x, o_y v_y) matrix (a view if possible).'''
    o1, v1, o2, v2 = t.shape
    return t.reshape(o1 * v1, o2 * v2)


def _is_transpose_of(t, t0):
    '''Whether t is the view t0.transpose(2, 3, 0, 1) of a C-contiguous t0.'''
    if t0 is None or not t0.flags.c_contiguous:
        return False
    tt = t0.transpose(2, 3, 0, 1)
    return (t.shape == tt.shape and t.strides == tt.strides and
            t.__array_interface__['data'][0] == t0.__array_interface__['data'][0])


def _is_multiple(t, t0, r):
    '''Whether t == r * t0 (checked on a strided sample).'''
    if t0 is None or t.shape != t0.shape:
        return False
    a = t.reshape(-1)[::97]
    b = t0.reshape(-1)[::97] * r
    return numpy.allclose(a, b, rtol=1e-10, atol=1e-14 * (abs(b).max() + 1e-300))


def _plan(blocks):
    '''Translate the amplitude blocks into contractions of stored arrays.

    Returns:
        items : list of (x, y, a, b, side).  The block of channels (x, y)
            contributes the terms <a, F b> of the second-order potential.
            side 'L': a and b are stored as [i_x, a_x, j_y, b_y].
            side 'R': the block is the (beta, alpha) partner of a stored
            opposite-spin block; a and b are stored as [j_y, b_y, i_x, a_x].
        tsum : dict (x, y) -> sum of tbar over the blocks of (x, y), as an
            (o_x v_x, o_y v_y) matrix (a transposed view for a partner block)

    A restricted same-spin block t_ss = r t_os is merged with the
    opposite-spin block: all terms are bilinear, so

        <t_ss, F tbar_ss> + <t_os, F t_os> = <t_os, F tbar_eff>,
        tbar_eff = (1 + r^2) t_os - r^2 t_os.transpose(0, 3, 2, 1).
    '''
    blocks = [b for b in blocks if b[2].size > 0]
    skip = set()
    scale = {}
    for k, b in enumerate(blocks):
        so = getattr(b, 'scale_of', None)
        if so is None or not b[3]:
            continue
        for m, c in enumerate(blocks):
            if (m != k and not c[3] and c[2] is so[0] and tuple(c[:2]) == tuple(b[:2])
                    and _is_multiple(b[2], so[0], so[1])):
                scale[m] = so[1]
                skip.add(k)
                break

    items = []
    tsum = {}
    for k, b in enumerate(blocks):
        if k in skip:
            continue
        x, y, t, same_spin = b[0], b[1], b[2], b[3]
        t0 = getattr(b, 'transpose_of', None)
        if not same_spin and _is_transpose_of(t, t0):
            items.append((x, y, t0, t0, 'R'))
            tb = _mat(t0).T
        elif k in scale:
            r = scale[k]
            tt = t.transpose(0, 3, 2, 1)
            tbar_eff = (1 + r * r) * t - (r * r) * tt
            items.append((x, y, t, tbar_eff, 'L'))
            # (1 + r) t - r tt equals tbar_eff for r = 1 (c_ss = c_os)
            tb = _mat(tbar_eff if r == 1 else (1 + r) * t - r * tt)
        else:
            t = numpy.ascontiguousarray(t)
            tbar = numpy.ascontiguousarray(get_tbar(b))
            items.append((x, y, t, tbar, 'L'))
            tb = _mat(tbar)
        if (x, y) in tsum:
            acc = tsum[x, y]
            if not acc.flags.owndata:
                acc = acc.copy()
            acc += tb
            tsum[x, y] = acc
        else:
            tsum[x, y] = tb
    return items, tsum


def first_order(ints, blocks, fock, nocc, weight=1., plan=None):
    '''[H, A]_1: terms linear in the amplitudes.

    Returns:
        c0 : constant
        c1 : list of (unsymmetrised) one-body matrices, one per spin channel
    '''
    if plan is None:
        plan = _plan(blocks)
    tsum = plan[1]
    if hasattr(ints, 'first_order_from_m'):
        # density fitting: m^Q_kl = sum_{x,ia} B^Q_ia tbar[ia,kl]
        ms = [None] * len(fock)
        for (x, y), tb in tsum.items():
            mx = lib.dot(ints._bov(x), tb)
            ms[y] = mx if ms[y] is None else ms[y] + mx
        c0, c1 = ints.first_order_from_m(ms, weight)
    else:
        shapes = {(b[0], b[1]): b[2].shape for b in blocks}
        c0, c1 = ints.first_order({k: m.reshape(shapes[k]) for k, m in tsum.items()},
                                  weight)
    for (x, y), tb in tsum.items():
        nx, ny = nocc[x], nocc[y]
        fov = numpy.ascontiguousarray(fock[x][:nx, nx:]).reshape(1, -1)
        c1[y][:ny, ny:] += 2 * lib.dot(fov, tb).reshape(ny, -1)
    return c0, c1


# size in MB of each Fock-transformed temporary in second_order
_CHUNK_MB = 200


def second_order(blocks, fock, nocc, weight=1., plan=None):
    '''1/2 [[F, A], A]_1: terms quadratic in the amplitudes.

    Every term is a contraction of the amplitudes with the Fock matrix, so no
    two-electron integral is needed.  The cost is O(o^2 v^3) per block.  All
    contractions are GEMMs on the stored arrays; the (beta, alpha) partner of
    an opposite-spin block is never transposed in memory, and the two blocks
    of a restricted reference are contracted in one pass (see :func:`_plan`).
    '''
    if plan is None:
        plan = _plan(blocks)
    items, tsum = plan
    nchan = len(fock)
    nmo = [f.shape[0] for f in fock]
    c0 = 0.
    c1 = [numpy.zeros((n, n)) for n in nmo]
    r_occ = [0] * nchan
    r_vir = [0] * nchan

    # singles-like term f_ia tbar tbar
    y1 = [0] * nchan
    for (x, y), tb in tsum.items():
        nx = nocc[x]
        fov = numpy.ascontiguousarray(fock[x][:nx, nx:]).reshape(1, -1)
        y1[y] = y1[y] + lib.dot(fov, tb)[0]
    for (x, y), tb in tsum.items():
        nx = nocc[x]
        c1[x][:nx, nx:] += lib.dot(tb, y1[y].reshape(-1, 1)).reshape(nx, -1)

    for x, y, a, b, side in items:
        f, ox, oy = fock[x], nocc[x], nocc[y]
        f_oo, f_vv = f[:ox, :ox], f[ox:, ox:]
        # chunks of the first index of the stored arrays, so that the
        # Fock-transformed temporaries stay small (_CHUNK_MB each)
        n0 = a.shape[0]
        blk = max(1, min(n0, int(_CHUNK_MB * 1e6 / 8 / max(1, a[0].size))))
        # a is b for opposite-spin blocks (tbar = t: O2BMP2, O2BDH); with a
        # symmetric Fock matrix F^T a = F b and the r products are symmetric
        same = a is b and _is_symmetric(f_vv)
        if side == 'L':
            # the Fock matrix of channel x acts on the first pair:
            # fv[i,a,j,d] = F[a,c] b[i,c,j,d], fo[i,a,j,d] = F[i,k] b[k,a,j,d]
            o1, v1 = a.shape[:2]
            bm = b.reshape(o1, -1)
            for i0 in range(0, n0, blk):
                i1 = min(n0, i0 + blk)
                ac, bc = a[i0:i1], b[i0:i1]
                # sum_{ajb} a[i,a,j,b] fv[k,a,j,b] = sum (F^T a)[i,c,j,b] b[k,c,j,b]
                fa = numpy.matmul(f_vv.T, ac.reshape(i1 - i0, v1, -1))
                c1[x][i0:i1, :ox] += lib.dot(fa.reshape(i1 - i0, -1), bm.T)
                if same:
                    fv = fa.reshape(ac.shape)
                else:
                    fv = numpy.matmul(f_vv, bc.reshape(i1 - i0, v1, -1)).reshape(ac.shape)
                fa = None
                g = lib.dot(f_oo[i0:i1], bm).reshape(ac.shape)
                c1[x][ox:, ox:] += _left_vv(ac, g)
                g -= fv                                # fo - fv
                fv = None
                c1[y][:oy, :oy] -= _right_oo(ac, g)
                c1[y][oy:, oy:] += _right_vv(ac, g)
                c0 += weight * numpy.dot(ac.ravel(), g.ravel())
                g = None
            if same:
                r_occ[x] = r_occ[x] + _left_oo_sym(a)
                r_vir[x] = r_vir[x] + _left_vv_sym(a)
            else:
                r_occ[x] = r_occ[x] + _left_oo(a, b)
                r_vir[x] = r_vir[x] + _left_vv(a, b)
        else:
            # stored as [j_y,b_y,i_x,a_x]: the Fock matrix of channel x acts
            # on the second pair of the stored arrays
            v1 = a.shape[1]
            o2, v2 = a.shape[2:]
            bm = b.reshape(n0, -1)
            for j0 in range(0, n0, blk):
                j1 = min(n0, j0 + blk)
                ac, bc = a[j0:j1], b[j0:j1]
                n1 = (j1 - j0) * v1
                fv = lib.dot(bc.reshape(-1, v2), f_vv.T).reshape(ac.shape)
                g = numpy.matmul(f_oo, bc.reshape(n1, o2, v2)).reshape(ac.shape)
                c1[x][:ox, :ox] += _right_oo(ac, fv)
                c1[x][ox:, ox:] += _right_vv(ac, g)
                g -= fv
                c1[y][oy:, oy:] += _left_vv(ac, g)
                c0 += weight * numpy.dot(ac.ravel(), g.ravel())
                g = None
                # sum_{bia} a[j,b,i,a] (fo - fv)[l,b,i,a]
                #   = sum ((F_oo^T a) - a F_vv)[j,b,k,d] b[l,b,k,d]
                fa = numpy.matmul(f_oo.T, ac.reshape(n1, o2, v2))
                if same:
                    fa -= fv.reshape(fa.shape)          # a F_vv = b F_vv^T
                else:
                    fa -= lib.dot(ac.reshape(-1, v2), f_vv).reshape(fa.shape)
                fv = None
                c1[y][j0:j1, :oy] -= lib.dot(fa.reshape(j1 - j0, -1), bm.T)
                fa = None
            r_occ[x] = r_occ[x] + _right_oo(a, b)
            r_vir[x] = r_vir[x] + (_right_vv_sym(a) if same else _right_vv(a, b))

    for x in {b[0] for b in blocks}:
        # channels without amplitudes (e.g. no beta electron) get zero arrays
        if not isinstance(r_occ[x], numpy.ndarray):
            r_occ[x] = numpy.zeros((nocc[x], nocc[x]))
            r_vir[x] = numpy.zeros((nmo[x] - nocc[x], nmo[x] - nocc[x]))
    for s in range(nchan):
        if isinstance(r_occ[s], numpy.ndarray):
            ns = nocc[s]
            c1[s][:, :ns] -= fock[s][:, :ns].dot(r_occ[s].T)
            c1[s][:, ns:] -= fock[s][:, ns:].dot(r_vir[s])
    return c0, c1, (r_occ, r_vir)


def correlation_potential(ints, blocks, fock, nocc, bch_order=2, weight=1.):
    '''One-body correlation potential and constant of OBMP2.

    Args:
        ints : integral backend (see :mod:`pycmf.mol.integrals`)
        blocks : amplitude blocks (see :mod:`pycmf.core.amplitudes`)
        fock : list of HF Fock matrices in the current MO basis
        nocc : list of occupation numbers
        bch_order : 2 (default) for the full second-order expression; 1 for
            the half-weighted first commutator H + 1/2 [H, A]_1
        weight : weight of the constants (2 for a restricted reference, where
            the spin-flipped blocks are not built)

    Returns:
        v : list of symmetric matrices, one per spin channel
        c0 : constant
        rdm : (r_occ, r_vir) intermediates of the unrelaxed MP2-like density
            (None for bch_order = 1)
    '''
    nchan = len(fock)
    if not blocks:
        return [numpy.zeros_like(f) for f in fock], 0., None
    plan = _plan(blocks)
    c0, c1 = first_order(ints, blocks, fock, nocc, weight, plan)
    rdm = None
    if bch_order == 2:
        c0_2, c1_2, rdm = second_order(blocks, fock, nocc, weight, plan)
        c0 += c0_2
        c1 = [a + b for a, b in zip(c1, c1_2)]
    elif bch_order == 1:
        c0 *= .5
        c1 = [a * .5 for a in c1]
    else:
        raise ValueError('bch_order must be 1 or 2')
    v = [(c1[s] + c1[s].T) * .5 for s in range(nchan)]
    return v, c0, rdm


def density_intermediates(blocks, nchan):
    '''Occupied-occupied and virtual-virtual parts of the unrelaxed
    second-order density, per spin channel:

        r_occ[i,k] = sum_ajb t[i,a,j,b] tbar[k,a,j,b]
        r_vir[a,c] = sum_ijb t[i,a,j,b] tbar[i,c,j,b]

    so that gamma_oo = 1 - r_occ and gamma_vv = r_vir.
    '''
    r_occ = [0] * nchan
    r_vir = [0] * nchan
    for block in blocks:
        x, t, tb = block[0], block[2], get_tbar(block)
        r_occ[x] = r_occ[x] + lib.einsum('iajb,kajb->ik', t, tb)
        r_vir[x] = r_vir[x] + lib.einsum('iajb,icjb->ac', t, tb)
    return r_occ, r_vir
