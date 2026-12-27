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
Amplitudes that make the second-order energy functional stationary.  EXPERIMENTAL.

The expectation value of the OBMP2+W Hamiltonian for a fixed determinant,

    E[T] = E_HF + <[H, A]> + 1/2 <[[F + c_w W, A], A]>,

is quadratic in the doubles amplitudes (the Hylleraas functional for c_w = 0).
Its stationary point solves the linearised coupled-cluster doubles equations

    <ij||ab> + P(ab) f_bc t_ijac - P(ij) f_kj t_ikab + c_w R_ijab[t] = 0,

with the HF Fock matrix of the current orbitals and R of
:mod:`pycmf.mol.bch_w`.  First-order amplitudes are the zeroth iteration; they
leave the oscillations of the MPn series in the energy and in the correlation
potential, which the stationary amplitudes sum to infinite order.  The equations
become singular for strongly correlated systems.
'''

import numpy
from pyscf import lib
from pyscf.lib import logger

from pycmf.core.amplitudes import Block


class Tensors(dict):
    '''Antisymmetrised amplitudes t[x, y][i,a,j,b]; one channel stores (0, 1)
    only, two channels (0, 0), (1, 1), (0, 1).'''

    def __init__(self, nchan, *args):
        dict.__init__(self, *args)
        self.nchan = nchan

    def __call__(self, x, y):
        if self.nchan == 1:
            t = self[0, 1]
            return t if x != y else t - t.transpose(0, 3, 2, 1)
        return self[x, y] if (x, y) in self else self[y, x].transpose(2, 3, 0, 1)

    def blocks(self):
        '''Blocks for :mod:`pycmf.mol.bch` (tbar = t - t^T for equal spins).'''
        t = self[0, 1]
        if self.nchan == 1:
            return [Block(0, 0, t, True, scale_of=(t, 1.)), Block(0, 0, t, False)]
        return [Block(0, 0, .5 * self[0, 0], True), Block(1, 1, .5 * self[1, 1], True),
                Block(0, 1, t, False),
                Block(1, 0, t.transpose(2, 3, 0, 1), False, transpose_of=t)]

    def rotate(self, u_occ, u_vir):
        '''Amplitudes in rotated occupied and virtual orbitals.'''
        out = Tensors(self.nchan)
        for (x, y), t in self.items():
            sx, sy = x % self.nchan, y % self.nchan
            for a, u in enumerate((u_occ[sx], u_vir[sx], u_occ[sy], u_vir[sy])):
                t = numpy.tensordot(t, u, axes=(0, 0))      # cycles the axes
            out[x, y] = t
        return out


def solve(mp, ovov, residuals, fock, nocc, ncore, c_w=1., t0=None, tol=1e-7, max_cycle=50,
          exclude=()):
    '''Solve the linear amplitude equations with DIIS.

    Args:
        ovov : function (x, y) -> (ia|jb)
        residuals : function t -> (function (x, y) -> R), t a :class:`Tensors`
        fock : HF Fock matrices in the current orbitals
        ncore : number of frozen orbitals per channel (no amplitudes)
        t0 : starting amplitudes
        exclude : amplitudes ((x, y), (i, a, j, b)) kept at zero, e.g. one
            that is internal to a multi-determinant reference
    '''
    log = logger.new_logger(mp)
    nchan = len(nocc)
    keys = [(0, 1)] if nchan == 1 else [(0, 0), (1, 1), (0, 1)]
    v, den, mask = {}, {}, {}
    f = [fock[x % nchan] for x in (0, 1)]
    no = [nocc[x % nchan] for x in (0, 1)]
    nc = [ncore[x % nchan] for x in (0, 1)]
    for x, y in keys:
        g = ovov(x, y)
        if x == y:
            g = g - g.transpose(0, 3, 2, 1)
        ex, ey = f[x].diagonal(), f[y].diagonal()
        d = ((ex[:no[x], None] - ex[None, no[x]:])[:, :, None, None]
             + (ey[:no[y], None] - ey[None, no[y]:])[None, None])
        v[x, y], den[x, y] = g, d
        if nc[x] or nc[y]:
            m = numpy.ones(d.shape, dtype=bool)
            m[:nc[x]] = False
            m[:, :, :nc[y]] = False
            mask[x, y] = m
    for k, idx in exclude:
        if k not in keys:
            raise ValueError('exclude: no amplitude block %s' % (k,))
        mask.setdefault(k, numpy.ones(den[k].shape, dtype=bool))[idx] = False
    foo = [a[:n, :n] - numpy.diag(a.diagonal()[:n]) for a, n in zip(f, no)]
    fvv = [a[n:, n:] - numpy.diag(a.diagonal()[n:]) for a, n in zip(f, no)]
    t = t0
    if t is None:
        t = Tensors(nchan, {k: v[k] / den[k] for k in keys})
    for k in mask:
        t[k] = t[k] * mask[k]
    size = [v[k].size for k in keys]
    diis = lib.diis.DIIS()
    diis.space, diis.verbose = 6, 0
    for it in range(max_cycle):
        new = {}
        residual = residuals(t) if c_w else None
        for x, y in keys:
            tt = t[x, y]
            r = v[x, y].copy()
            if c_w:
                r += c_w * residual(x, y)
            r += lib.einsum('ac,icjb->iajb', fvv[x], tt) + lib.einsum('bd,iajd->iajb', fvv[y], tt)
            r -= lib.einsum('ki,kajb->iajb', foo[x], tt) + lib.einsum('kj,iakb->iajb', foo[y], tt)
            r /= den[x, y]
            if (x, y) in mask:
                r *= mask[x, y]
            new[x, y] = r
        a = numpy.hstack([new[k].ravel() for k in keys])
        err = a - numpy.hstack([t[k].ravel() for k in keys])
        norm = abs(err).max()
        log.debug1('    amplitudes: iteration %d, max change %.2e', it + 1, norm)
        if not norm < 1e3:
            raise RuntimeError('The stationary amplitudes diverge: the system is too '
                               'strongly correlated for OBLCCD.')
        if norm > tol:
            a = diis.update(a, xerr=err)
        p = numpy.cumsum([0] + size)
        t = Tensors(nchan, {k: a[p[i]:p[i + 1]].reshape(v[k].shape)
                            for i, k in enumerate(keys)})
        if norm <= tol:
            break
    else:
        log.warn('Amplitude equations not converged: max change %.2e', norm)
    log.debug('  amplitudes: %d iterations', it + 1)
    return t
