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
Ionization potentials in the space of one-hole and two-hole-one-particle
configurations of the OBMP2 determinant.  EXPERIMENTAL.

The orbital energies of OBMP2 contain the loss of pair correlation on ionization
(the 2p1h part of the second-order self-energy) but not the relaxation of the
ion (the 2h1p part), so -e_HOMO is about 2 eV too large.  Here the transformed
Hamiltonian is diagonalised in the space {a_k, a+_a a_j a_i}:

    1h / 1h        - fbar (correlated Fock matrix)
    1h / 2h1p      - <ka||ij> - c_w ( 1/2 <ka||bc> t_ijbc + P(ij) <kl||ib> t_jlab )
    2h1p / 2h1p    F + W to first order

The coupling is the matrix element of W + c_w [W, A]; its one-body part f_ov vanishes
at self-consistency.  Every matrix-vector product is O(N^5) or cheaper (the
amplitudes are always contracted with the trial vector first).
'''

import numpy
from pyscf import lib
from pyscf.lib import logger

from pycmf.mol import bch_w

einsum = lib.einsum


class _Eris:
    '''MO integral blocks (chemists' order) of the spins (x, y).'''

    def __init__(self, mp, mo_coeff, nocc):
        self.nchan = len(nocc)
        self.nocc = nocc
        self.ints = mp.ao2mo().update(mo_coeff, nocc)
        self.df = mp.with_df is not None
        self.cache = {}
        if self.df:
            from pyscf.ao2mo import _ao2mo
            self.b = []
            for c in mo_coeff:
                n = c.shape[1]
                b = [_ao2mo.nr_e2(e, numpy.asarray(c, order='F'), (0, n, 0, n), aosym='s2')
                     for e in mp.with_df.loop()]
                self.b.append(numpy.vstack(b).reshape(-1, n, n))

    def _sl(self, x, c):
        n = self.nocc[x]
        return slice(0, n) if c == 'o' else slice(n, None)

    def get(self, x, y, s):
        x, y = x % self.nchan, y % self.nchan
        key = (x, y, s)
        if key not in self.cache:
            sl = [self._sl(x, s[0]), self._sl(x, s[1]), self._sl(y, s[2]), self._sl(y, s[3])]
            if self.df:
                bx, by = self.b[x][:, sl[0], sl[1]], self.b[y][:, sl[2], sl[3]]
                g = lib.dot(bx.reshape(bx.shape[0], -1).T, by.reshape(by.shape[0], -1))
                g = g.reshape(bx.shape[1:] + by.shape[1:])
            else:
                g = self.ints.full(x, y)[tuple(sl)].copy()
            self.cache[key] = g
        return self.cache[key]

    def ladder(self, x, y, r, t):
        '''sum_k,bc r_k (kb|ac) t[ib,jc] -> [i,j,a]'''
        if not self.df:
            return einsum('bac,ibjc->ija', einsum('k,kbac->bac', r, self.get(x, y, 'ovvv')), t)
        bx, by = self.b[x % self.nchan], self.b[y % self.nchan]
        nx, ny = self.nocc[x % self.nchan], self.nocc[y % self.nchan]
        rb = einsum('k,Qkb->Qb', r, bx[:, :nx, nx:])
        return einsum('Qijc,Qac->ija', einsum('Qb,ibjc->Qijc', rb, t), by[:, ny:, ny:])

    def ladder_t(self, x, y, v, t):
        '''Transpose of :meth:`ladder`: sum v[i,j,a] (kb|ac) t[ib,jc] -> [k]'''
        w = einsum('ija,ibjc->bac', v, t)
        if not self.df:
            return einsum('kbac,bac->k', self.get(x, y, 'ovvv'), w)
        bx, by = self.b[x % self.nchan], self.b[y % self.nchan]
        nx, ny = self.nocc[x % self.nchan], self.nocc[y % self.nchan]
        return einsum('Qkb,Qb->k', bx[:, :nx, nx:], einsum('Qac,bac->Qb', by[:, ny:, ny:], w))


def _asym(s):
    return s - s.transpose(1, 0, 2)


class _Matrix:
    '''Matrix for the removal of an electron of spin x; y is the other spin.

    Vectors: r[k_x], s[i_x,j_x,a_x] (antisymmetric), p[i_x,j_y,a_y].'''

    def __init__(self, eris, tb, fbar, fock, nocc, nmo, x, c_w):
        self.e, self.tb, self.c_w = eris, tb, c_w
        self.x, self.y = x, 1 - x
        ch = len(nocc)
        ox, oy = nocc[x % ch], nocc[(1 - x) % ch]
        self.ox, self.oy = ox, oy
        self.vx, self.vy = nmo[x % ch] - ox, nmo[(1 - x) % ch] - oy
        fx, fy = fock[x % ch], fock[(1 - x) % ch]
        self.fb = fbar[x % ch][:ox, :ox]
        self.foo, self.fvv = (fx[:ox, :ox], fy[:oy, :oy]), (fx[ox:, ox:], fy[oy:, oy:])
        self.tri = numpy.tril_indices(ox, -1)
        self.n1, self.ns = ox, len(self.tri[0]) * self.vx
        self.np = ox * oy * self.vy
        self.size = self.n1 + self.ns + self.np

    def pack(self, r, s, p):
        return numpy.hstack([r, s[self.tri].ravel(), p.ravel()])

    def unpack(self, v):
        r = v[:self.n1]
        s = numpy.zeros((self.ox, self.ox, self.vx))
        s[self.tri] = v[self.n1:self.n1 + self.ns].reshape(-1, self.vx)
        return r, _asym(s), v[self.n1 + self.ns:].reshape(self.ox, self.oy, self.vy)

    def diag(self):
        (a, b), (c, d) = [[m.diagonal() for m in f] for f in (self.foo, self.fvv)]
        s = -a[:, None, None] - a[None, :, None] + c
        p = -a[:, None, None] - b[None, :, None] + d
        return self.pack(-self.fb.diagonal(), s, p)

    def couple(self, r):
        '''2h1p components of the coupling applied to r_k.'''
        x, y, g, tb, cw = self.x, self.y, self.e.get, self.tb, self.c_w
        # s is returned before the antisymmetrisation P(ij)
        s = -einsum('k,kiaj->ija', r, g(x, x, 'oovo'))
        p = -einsum('k,kiaj->ija', r, g(x, y, 'oovo'))
        txx, txy, tyy = tb(x, x), tb(x, y), tb(y, y)
        if cw:
            if txx is not None:
                s -= .5 * cw * self.e.ladder(x, x, r, txx)
            if txy is not None:
                p -= cw * self.e.ladder(x, y, r, txy)
            w = einsum('k,kilb->ilb', r, g(x, x, 'ooov'))
            wx = w - einsum('k,kbli->ilb', r, g(x, x, 'ovoo'))
            wy = einsum('k,kilb->ilb', r, g(x, y, 'ooov'))
            for t, w in ((txx, wx), (txy, wy)):
                if t is not None:
                    s -= cw * einsum('ilb,jalb->ija', w, t)
            for t, w in ((tb(y, x), wx), (tyy, wy)):
                if t is not None:
                    p -= cw * einsum('ilb,jalb->ija', w, t)
            if txy is not None:
                w = einsum('k,kblj->blj', r, g(x, y, 'ovoo'))
                p += cw * einsum('blj,ibla->ija', w, txy)
        return _asym(s), p

    def couple_t(self, s, p):
        '''Transpose of :meth:`couple` (s antisymmetric, i < j counted once).'''
        x, y, g, tb, cw = self.x, self.y, self.e.get, self.tb, self.c_w
        out = -einsum('kiaj,ija->k', g(x, x, 'oovo'), s)
        out -= einsum('kiaj,ija->k', g(x, y, 'oovo'), p)
        txx, txy, tyy = tb(x, x), tb(x, y), tb(y, y)
        if cw:
            if txx is not None:
                out -= .5 * cw * self.e.ladder_t(x, x, s, txx)
            if txy is not None:
                out -= cw * self.e.ladder_t(x, y, p, txy)
            wx = numpy.zeros((self.ox, self.ox, self.vx))
            wy = numpy.zeros((self.ox, self.oy, self.vy))
            for t, w, z in ((txx, wx, s), (txy, wy, s), (tb(y, x), wx, p), (tyy, wy, p)):
                if t is not None:
                    w -= cw * einsum('ija,jalb->ilb', z, t)
            out += einsum('kilb,ilb->k', g(x, x, 'ooov'), wx)
            out -= einsum('kbli,ilb->k', g(x, x, 'ovoo'), wx)
            out += einsum('kilb,ilb->k', g(x, y, 'ooov'), wy)
            if txy is not None:
                out += cw * einsum('kblj,blj->k', g(x, y, 'ovoo'), einsum('ija,ibla->blj', p, txy))
        return out

    def matvec(self, vec):
        x, y, g = self.x, self.y, self.e.get
        r, s, p = self.unpack(vec)
        r1 = -self.fb.dot(r) + self.couple_t(s, p)
        s1, p1 = self.couple(r)
        (ox, oy), (vx, vy) = self.foo, self.fvv
        # F
        a = -einsum('ki,kja->ija', ox, s) + .5 * einsum('ab,ijb->ija', vx, s)
        p1 += einsum('ab,ijb->ija', vy, p) - einsum('ki,kja->ija', ox, p) \
            - einsum('kj,ika->ija', oy, p)
        # W: hole-hole
        a += .5 * einsum('kilj,kla->ija', g(x, x, 'oooo'), s)
        p1 += einsum('kilj,kla->ija', g(x, y, 'oooo'), p)
        # W: particle-hole
        a -= einsum('kiab,kjb->ija', g(x, x, 'oovv'), s)
        a += einsum('kbia,kjb->ija', g(x, x, 'ovov'), s)
        a -= einsum('iakb,jkb->ija', g(x, y, 'ovov'), p)
        p1 -= einsum('kiab,kjb->ija', g(x, y, 'oovv'), p)
        p1 -= einsum('kjab,ikb->ija', g(y, y, 'oovv'), p)
        p1 += einsum('kbja,ikb->ija', g(y, y, 'ovov'), p)
        p1 += einsum('kbja,ikb->ija', g(x, y, 'ovov'), s)
        return self.pack(r1, s1 + _asym(a), p1)


def ionization_potentials(mp, nroots=1, tol=1e-6, max_cycle=100):
    '''Lowest principal ionization potentials.

    Args:
        mp : converged ROBMP2 or UOBMP2 object (any ``c_w`` and ``amplitudes``)
    Returns:
        ip : list over the spin channels of arrays (Hartree)
        weight : one-hole weights of the same shape
    '''
    log = logger.new_logger(mp)
    im = mp.get_intermediates(with_amplitudes=True)
    _, mo_coeff, nocc = mp._channels()
    tb = bch_w.spin_tensors(im.blocks, len(nocc))
    eris = _Eris(mp, mo_coeff, nocc)
    nmo = [c.shape[1] for c in mo_coeff]
    ips, weights = [], []
    for x in range(len(nocc)):
        m = _Matrix(eris, tb, im.fock_mo, im.fock_hf, nocc, nmo, x, mp.c_w)
        n = min(nroots, nocc[x])
        if n == 0:
            ips.append(numpy.zeros(0))
            weights.append(numpy.zeros(0))
            continue
        d = m.diag()
        guess = numpy.zeros((n, m.size))
        guess[numpy.arange(n), numpy.argsort(d[:nocc[x]])[:n]] = 1

        def pick(w, v, nr, env):
            # states with the largest one-hole part, in order of energy
            x0 = numpy.array([lib.dot(v[:len(env['xs'])].T, numpy.asarray(env['xs'])[:, :m.n1])])[0]
            h = numpy.einsum('ik,ik->i', x0, x0)
            idx = numpy.where(h > .5)[0]
            if len(idx) < nr:
                idx = numpy.argsort(-h)[:nr]
            idx = idx[numpy.argsort(w[idx])]
            idx = numpy.append(idx, numpy.setdiff1d(numpy.arange(len(w)), idx))
            return w[idx], v[:, idx], idx

        conv, e, c = lib.davidson1(lambda vs: [m.matvec(v) for v in vs], list(guess),
                                   lambda r, e0, *a: r / numpy.where(abs(d - e0) < .05, .05, d - e0),
                                   tol=tol**2, tol_residual=tol, nroots=n, pick=pick,
                                   max_cycle=max_cycle, max_space=max(20, 8 * n), verbose=0)
        if not all(conv):
            log.warn('Ionization potentials of channel %d not converged.', x)
        ips.append(numpy.array(e))
        weights.append(numpy.array([v[:m.n1].dot(v[:m.n1]) for v in c]))
    return ips, weights
