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
1/2 [[W, A], A]_1 and the W part of the amplitude equations in O(N^5).  EXPERIMENTAL.

Same quantities as :mod:`pycmf.mol.bch_w` (equations there).  The Coulomb ring is
contracted with the density-fitting factors B, the ladders and the exchange
rings with the one-sided THC form (pq|rs) ~ sum_P X_pP X_qP V_P,rs of
:mod:`pycmf.mol.thc`, e.g. for the particle ladder

    sum_cd (ac|bd) t_ic,jd = sum_P X_aP [ sum_d V_P,bd ( sum_c X_cP t_ic,jd ) ].

Every step costs at most o^2 v^2 N_P.  No four-index quantity other than the
amplitudes is stored; N_P is processed in blocks.
'''

import numpy
from pyscf import lib
from pyscf.ao2mo import _ao2mo


class WTerm:
    '''Contractions of W with a set of antisymmetrised amplitudes.

    Args:
        thc : :class:`pycmf.mol.thc.THC`
        mo_coeff, nocc : lists over the spin channels (one: restricted)
    '''

    def __init__(self, thc, mo_coeff, nocc, max_memory=2000):
        self.nchan = len(nocc)
        self.nocc = nocc
        self.nmo = [c.shape[1] for c in mo_coeff]
        self.x, self.v, self.b = [], [], []
        for c in mo_coeff:
            x, v = thc.mo_factors(c)
            self.x.append(x)
            self.v.append(v)
            n = c.shape[1]
            b = [_ao2mo.nr_e2(e, numpy.asarray(c, order='F'), (0, n, 0, n), aosym='s2')
                 for e in thc.with_df.loop()]
            self.b.append(numpy.vstack(b).reshape(-1, n, n))
        self.npt = thc.npt
        # about ten arrays o^2 v per point
        o, u = max(nocc), max(n - m for n, m in zip(self.nmo, nocc))
        self.blk = max(1, min(self.npt, int(max_memory * 1e6 / 8 / (10. * o * o * u + 1))))

    def _ch(self, x):
        return x % self.nchan

    def bov(self, x):
        x = self._ch(x)
        no = self.nocc[x]
        b = self.b[x][:, :no, no:]
        return b.reshape(b.shape[0], -1)

    def ovov(self, x, y):
        x, y = self._ch(x), self._ch(y)
        o1, o2 = self.nocc[x], self.nocc[y]
        return lib.dot(self.bov(x).T, self.bov(y)).reshape(
            o1, self.nmo[x] - o1, o2, self.nmo[y] - o2)

    def _points(self):
        for p0 in range(0, self.npt, self.blk):
            yield slice(p0, min(self.npt, p0 + self.blk))

    def _fac(self, x, p):
        '''Xo[P,i], Xv[P,a], Voo[P,i,j], Vvv[P,a,b], V[P,p,i], Xall[p,P]'''
        x = self._ch(x)
        no = self.nocc[x]
        xx, v = self.x[x][:, p], self.v[x][p]
        return xx[:no], xx[no:], v[:, :no, :no], v[:, no:, no:], v[:, :, :no], xx

    def ring_vectors(self, tb, x):
        '''sum_y tbar[x,y] B_y as (naux, o_x v_x).'''
        out = 0.
        for y in (0, 1):
            t = tb(x, y)
            if t is not None:
                out = out + lib.dot(self.bov(y), t.reshape(t.shape[0] * t.shape[1], -1).T)
        return out

    def _ladders(self, t, x, y, p):
        '''With the point P in place of an index of the first pair:

            hp[P,i,j,b] = sum_cd X_cP V^y_P,bd t[i,c,j,d]
            hh[P,a,j,b] = sum_kl X_kP V^y_P,lj t[k,a,l,b]
        '''
        o1, v1, o2, v2 = t.shape
        xo, xv = self._fac(x, p)[:2]
        voo, vvv = self._fac(y, p)[2:4]
        n = xo.shape[1]
        tp = lib.dot(xv.T, t.transpose(1, 0, 2, 3).reshape(v1, -1)).reshape(n, o1 * o2, v2)
        hp = numpy.matmul(tp, vvv).reshape(n, o1, o2, v2)
        to = lib.dot(xo.T, t.reshape(o1, -1)).reshape(n, v1, o2, v2)
        hh = numpy.matmul(voo[:, None], to)
        return hp, hh, tp.reshape(n, o1, o2, v2)

    def residual(self, tb, x, y, rings=None):
        '''R[i,a,j,b] of :mod:`pycmf.mol.bch_w` for the spins (x, y).'''
        t = tb(x, y)
        o1, v1, o2, v2 = t.shape
        r = numpy.zeros(t.shape)
        same = x == y
        rx = self.ring_vectors(tb, x) if rings is None else rings[x]
        d = lib.dot(rx.T, self.bov(y)).reshape(t.shape)
        if same:
            m = d
        else:
            ry = self.ring_vectors(tb, y) if rings is None else rings[y]
            d += lib.dot(self.bov(x).T, ry).reshape(t.shape)
            r += d
        for p in self._points():
            xox, xvx, voox = self._fac(x, p)[:3]
            xvy, vooy = self._fac(y, p)[1:3]
            n = xox.shape[1]
            hp, hh, tp = self._ladders(t, x, y, p)
            if not same:
                # - (kj|ac) t[ic,kb] - (ki|ac) t[kc,jb], both with X_aP X_cP
                hp -= numpy.matmul(vooy[:, None], tp)
                hp -= numpy.matmul(voox, tp.reshape(n, o1, -1)).reshape(hp.shape)
            r += lib.dot(xvx, hp.reshape(n, -1)).reshape(v1, o1, o2, v2).transpose(1, 0, 2, 3)
            r += lib.dot(xox, hh.reshape(n, -1)).reshape(t.shape)
            hp = hh = tp = None
            # exchange rings with X_bP X_cP: - (kj|bc) t[ia,kc] (- (ki|bc) t[ka,jc])
            tq = lib.dot(xvy.T, t.transpose(3, 0, 1, 2).reshape(v2, -1)).reshape(n, o1 * v1, o2)
            h = -numpy.matmul(tq, vooy)
            if not same:
                h -= numpy.matmul(voox, tq.reshape(n, o1, -1)).reshape(h.shape)
            h = lib.dot(xvy, h.reshape(n, -1)).reshape(v2, o1, v1, o2).transpose(1, 2, 3, 0)
            if same:
                m += h
            else:
                r += h
            tq = h = None
        if same:
            m = m + m.transpose(2, 3, 0, 1)
            r += m - m.transpose(2, 1, 0, 3)
        return r

    def residuals(self, tb):
        '''Function (x, y) -> R for the amplitudes tb.'''
        rings = [self.ring_vectors(tb, x) for x in (0, 1)]
        return lambda x, y: self.residual(tb, x, y, rings)

    def potential(self, tb, weight, resid=None):
        '''(v, c0, e_w) as :func:`pycmf.mol.bch_w.second_order_w`.'''
        spins = (0, 1)
        half = lambda x, y: .5 if x == y else 1.
        nocc, nmo, ch = self.nocc, self.nmo, self._ch
        rings = [self.ring_vectors(tb, x) for x in spins]
        dens = []
        for x in spins:
            no, n = nocc[ch(x)], nmo[ch(x)]
            d = numpy.zeros((n, n))
            for y in spins:
                t = tb(x, y)
                if t is not None:
                    o1, v1 = t.shape[:2]
                    a = t.reshape(o1, -1)
                    d[:no, :no] -= half(x, y) * lib.dot(a, a.T)
                    for i in range(o1):
                        a = t[i].reshape(v1, -1)
                        d[no:, no:] += half(x, y) * lib.dot(a, a.T)
            dens.append(d)
        # Coulomb density and exchange of the second-order density
        rho = sum(numpy.einsum('Qpq,pq->Q', self.b[ch(x)], dens[x]) for x in spins)
        s1 = []
        for x in spins:
            no = nocc[ch(x)]
            bx = self.b[ch(x)]
            # sum_y tbar[x,y] B_y = rings[x]; legs (ac|, (ki|
            m = numpy.asarray(rings[x]).reshape(bx.shape[0], no, -1) \
                if isinstance(rings[x], numpy.ndarray) else None
            if m is None:
                s1.append(numpy.zeros((no, nmo[ch(x)] - no)))
                continue
            s1.append(lib.einsum('Qic,Qac->ia', m, bx[:, no:, no:])
                      - lib.einsum('Qka,Qki->ia', m, bx[:, :no, :no]))
        v, e_w = [], 0.
        for x in range(self.nchan):
            n, no = nmo[x], nocc[x]
            nv = n - no
            b = self.b[x]
            naux = b.shape[0]
            vx = lib.dot(rho[None], b.reshape(naux, -1)).reshape(n, n)
            tmp = numpy.matmul(b, dens[x])
            vx = vx - lib.dot(tmp.transpose(1, 0, 2).reshape(n, -1),
                              b.transpose(1, 0, 2).reshape(n, -1).T)
            oo, vv = numpy.zeros((no, no)), numpy.zeros((nv, nv))
            ov, c = numpy.zeros((no, nv)), numpy.zeros((n, n))
            # Coulomb ring
            z = 0.
            for y in spins:
                t = tb(x, y)
                if t is not None and isinstance(rings[y], numpy.ndarray):
                    z = z + lib.dot(rings[y], t.reshape(no * nv, -1).T)
                    ov += t.reshape(no * nv, -1).dot(s1[y].ravel()).reshape(no, nv)
            if isinstance(z, numpy.ndarray):
                z = z.reshape(naux, no, nv)
                c[:, :no] += lib.einsum('Qpb,Qjb->pj', b[:, :, no:], z)
                c[:, no:] -= lib.einsum('Qpj,Qjb->pb', b[:, :, :no], z)
            for y in spins:
                t = tb(x, y)
                if t is None:
                    continue
                w = half(x, y)
                r = self.residual(tb, x, y, rings) if resid is None else resid(x, y)
                a = t.reshape(no, -1)
                oo += w * lib.dot(a, r.reshape(no, -1).T)
                for i in range(no):
                    vv -= w * lib.dot(t[i].reshape(nv, -1), r[i].reshape(nv, -1).T)
                e_w += weight * .5 * w * numpy.dot(t.ravel(), r.ravel())
                r = None
                o2, v2 = t.shape[2:]
                tv = t.transpose(1, 0, 2, 3).reshape(nv, -1)
                for p in self._points():
                    xo, xv, voo, _, vpo, xp = self._fac(x, p)
                    xvy, vooy = self._fac(y, p)[1:3]
                    np_ = xo.shape[1]
                    hp, hh, tp = self._ladders(t, x, y, p)
                    c[:, :no] += w * lib.dot(xp, lib.dot(hh.reshape(np_, -1), a.T))
                    gv = -w * lib.dot(hp.reshape(np_, -1), tv.T)
                    hp = hh = None
                    # exchange rings.  Points on the pair (ab|:
                    # W^P_kj = sum t'[k,..,P] t'[j,..,P], both from tbar[x,y]
                    # same-spin pair (ab) of x: sum over the partner y
                    tk = tp.reshape(np_, no, -1)
                    wp = numpy.matmul(tk, tk.transpose(0, 2, 1))
                    tk = None
                    # points on (pa|, occupied pair (kj| of spin x or y
                    h = numpy.matmul(voo, tp.reshape(np_, no, -1)).reshape(tp.shape)
                    if x != y:
                        h += numpy.matmul(vooy[:, None], tp)
                        tq = lib.dot(xvy.T, t.transpose(3, 0, 1, 2).reshape(v2, -1))
                        tq = tq.reshape(np_, no, -1)
                        wp += numpy.matmul(tq, tq.transpose(0, 2, 1))
                        tq = None
                    gv += lib.dot(h.reshape(np_, -1), tv.T)
                    h = tp = None
                    c[:, no:] += lib.dot(xp, gv)
                    c[:, :no] -= lib.einsum('Ppk,Pkj->pj', vpo, wp)
            vx[:no, :no] += .5 * (c[:no, :no] + c[:no, :no].T) + .5 * (oo + oo.T)
            vx[no:, no:] += .5 * (c[no:, no:] + c[no:, no:].T) + .5 * (vv + vv.T)
            ov += c[:no, no:] + c[no:, :no].T
            vx[:no, no:] += ov
            vx[no:, :no] += ov.T
            v.append(vx)
        c0 = e_w - weight * sum(numpy.trace(a[:n, :n]) for a, n in zip(v, nocc))
        return v, c0, e_w
