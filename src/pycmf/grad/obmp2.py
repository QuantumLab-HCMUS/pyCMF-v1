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
Analytic nuclear gradient of OBMP2, O2BMP2, OBDH and O2BDH with density fitting,
restricted (closed shell) and unrestricted references.

OBMP2 is not variational.  With y = (kappa_pq (p > q), eps_p) per spin channel the
solution is defined by the conditions

    F_pq(y) = fbar_pq = 0  (p > q),        F_p(y) = fbar_pp - eps_p = 0,

where fbar = F_ref(D) + a_c v(B, F_HF(D), eps) is the correlated Fock matrix (F_ref = F_HF and
a_c = 1 for OBMP2, F_ref = F_KS for OBDH) and the energy is E = E_ref(D) + a_c E_c.  The
gradient is that of the Lagrangian

    L = E + sum_s <Lam_s, fbar_s> - lam_eps . eps,

whose multipliers solve the Z-vector equations J^T lambda = -dE/dy (GMRES with J^T products).
The derivatives of the correlation part a_c (wE E_c + <Lam, v>) with respect to the DF
tensor B, the HF Fock matrix in the MO basis and the orbital energies are the adjoint of the
working equations of :mod:`pycmf.mol.bch` (:class:`_Correlation`), written out by hand.  The
orbital change C -> C (1 + M) gives

    Y = dL/dM = 2 sum_Q B^Q sym(Gamma^Q) + 2 F_ref sym(Lam) + 2 F_HF sym(W)
                + 2 occ [C^T G C]_{:, occ},
    G = wE F_ref + R_ref[C sym(Lam) C^T] + R_HF[C sym(W) C^T]     (Fock response kernels),

and the nuclear derivative at fixed orbital coefficients collects hcore, J/K, XC and DF (3c
and 2c) integral derivatives, -1/2 <Y, S^R_MO> for the symmetric connection and V_nn^R.

Scope: the correlation part uses the auxiliary basis of ``mp.with_df``; the mean-field part
uses exact integrals.  Frozen core follows the energy code (amplitudes with a frozen
occupied index are zero; the frozen orbitals are still relaxed by fbar).  No FNO or Laplace
path, no grid response of the DFT quadrature; global hybrid GGA (or LDA) functionals only.
'''

import numpy
import scipy.linalg
import scipy.sparse.linalg as sla
from pyscf import df, lib
from pyscf.lib import logger
from pyscf.grad import rhf as rhf_grad


def _sym(a):
    return .5 * (a + a.T)


def _tt(t):
    return t.transpose(0, 3, 2, 1)


# Products of an amplitude-shaped array t[i,a,j,b] with a matrix on one index, and
# contractions of two such arrays over three indices, as GEMMs.
def _l1(m, t):
    '''sum_k m_ik t[k,a,j,b]'''
    return m.dot(t.reshape(t.shape[0], -1)).reshape((m.shape[0],) + t.shape[1:])


def _l2(m, t):
    '''sum_c m_ac t[i,c,j,b]'''
    i, a, j, b = t.shape
    return numpy.matmul(m, t.reshape(i, a, j * b)).reshape(i, m.shape[0], j, b)


def _l3(m, t):
    '''sum_k m_jk t[i,a,k,b]'''
    i, a, j, b = t.shape
    return numpy.matmul(m, t.reshape(i * a, j, b)).reshape(i, a, m.shape[0], b)


def _l4(m, t):
    '''sum_d m_bd t[i,a,j,d]'''
    return t.reshape(-1, t.shape[3]).dot(m.T).reshape(t.shape[:3] + (m.shape[0],))


def _c1(x, y):
    '''sum x[i,a,j,b] y[k,a,j,b] -> (i, k)'''
    return x.reshape(x.shape[0], -1).dot(y.reshape(y.shape[0], -1).T)


def _c2(x, y):
    '''sum x[i,a,j,b] y[i,c,j,b] -> (a, c)'''
    out = 0
    for i in range(x.shape[0]):
        out = out + x[i].reshape(x.shape[1], -1).dot(y[i].reshape(y.shape[1], -1).T)
    return out


def _c3(x, y):
    '''sum x[i,a,j,b] y[i,a,k,b] -> (j, k)'''
    i, a, j, b = x.shape
    x = x.reshape(i * a, j, b)
    y = y.reshape(i * a, y.shape[2], b)
    out = 0
    for p in range(i * a):
        out = out + x[p].dot(y[p].T)
    return out


def _c4(x, y):
    '''sum x[i,a,j,b] y[i,a,j,d] -> (b, d)'''
    return x.reshape(-1, x.shape[3]).T.dot(y.reshape(-1, y.shape[3]))


def _outer(pairs):
    '''sum_k u_k[i,a] w_k[j,b] as an (i,a,j,b) array.'''
    u = numpy.stack([p[0].ravel() for p in pairs], axis=1)
    w = numpy.stack([p[1].ravel() for p in pairs], axis=1)
    return u.dot(w.T).reshape(pairs[0][0].shape + pairs[0][1].shape)


class _Correlation:
    '''E_c, v and the adjoint of (E_c, v) -> (B, F_HF, eps) for one set of orbitals.

    Bs[s]: (naux, n, n) MO three-index tensors; Fs[s]: HF Fock matrix (MO); eps[s]: orbital
    energies of the amplitudes; nocc[s].  Transcription of :mod:`pycmf.mol.bch` on full
    amplitude arrays (spin blocks (x, y, t, tbar)).'''

    def __init__(self, Bs, Fs, eps, nocc, c_os=1., c_ss=1., bch_order=2, shift=0.,
                 restricted=True, ncore=None, internal=None):
        if bch_order not in (1, 2):
            raise ValueError('bch_order must be 1 or 2')
        self.Bs, self.Fs, self.eps, self.nocc = Bs, Fs, eps, nocc
        # frozen core: no amplitude carries one of the ncore[s] lowest occupied orbitals
        self.ncore = list(ncore) if ncore is not None else [0] * len(Bs)
        # internal = (i, a, j, b): one opposite-spin amplitude of block (0, 1) held at zero
        # (the amplitude internal to the two-determinant reference of ROSS, pycmf.grad.roexcited)
        self.internal = tuple(internal) if internal is not None else None
        self.c_os, self.c_ss, self.order, self.shift = c_os, c_ss, bch_order, shift
        self.restricted = restricted
        self.w = 2. if restricted else 1.
        self.ov = [B[:, :o, o:] for B, o in zip(Bs, nocc)]
        self.eia = [e[:o, None] - e[None, o:] for e, o in zip(eps, nocc)]
        self._amplitudes()
        self._forward()

    # ---- amplitudes
    def _raw(self, x, y):
        g = lib.einsum('Qia,Qjb->iajb', self.ov[x], self.ov[y])
        d = self.eia[x][:, :, None, None] + self.eia[y][None, None] - self.shift
        return self._mask(x, y, g / d)

    def _mask(self, x, y, t):
        t[:self.ncore[x]] = 0.
        t[:, :, :self.ncore[y]] = 0.
        if self.internal is not None and (x, y) == (0, 1):
            t[self.internal] = 0.
        return t

    def _amplitudes(self):
        '''self.raw: {(x, y): g/D}; self.items: [(x, y, t, tbar, kind)].'''
        cs, co = self.c_ss, self.c_os
        self.raw = {}
        items = []
        nch = len(self.Bs)
        if self.restricted:
            if cs or co:
                t = self.raw[0, 0] = self._raw(0, 0)
            if cs:
                ts = cs * t
                items.append((0, 0, ts, ts - _tt(ts), 'ss'))
            if co:
                items.append((0, 0, co * t, co * t, 'os'))
        else:
            if cs:
                for x in range(nch):
                    t = self.raw[x, x] = self._raw(x, x)
                    ts = cs * t
                    items.append((x, x, ts, ts - _tt(ts), 'ss'))
            if co:
                t = self.raw[0, 1] = self._raw(0, 1)
                items.append((0, 1, co * t, co * t, 'os'))
                t2 = (co * t).transpose(2, 3, 0, 1)
                items.append((1, 0, t2, t2, 'os2'))
        self.items = items
        tsum = {}
        for x, y, _, tb, _ in items:
            tsum[x, y] = tsum[x, y] + tb if (x, y) in tsum else tb.copy()
        self.tsum = tsum

    # ---- forward
    def _forward(self):
        Bs, Fs, nocc, w = self.Bs, self.Fs, self.nocc, self.w
        nch = len(Bs)
        n = [B.shape[1] for B in Bs]
        c1 = [numpy.zeros((k, k)) for k in n]
        c0 = 0.
        self.m = {}
        if not self.items:
            self.e_c, self.v = 0., c1
            return
        h1 = .5 if self.order == 1 else 1.
        for y in range(nch):
            keys = [k for k in self.tsum if k[1] == y]
            if not keys:
                continue
            o = nocc[y]
            m = sum(lib.einsum('Qia,iakl->Qkl', self.ov[x], self.tsum[x, y]) for x, _ in keys)
            self.m[y] = m
            c0 -= h1 * w * numpy.dot(self.ov[y].ravel(), m.ravel())
            c1[y][:, :o] += 2 * h1 * lib.einsum('Qpl,Qkl->pk', Bs[y][:, :, o:], m)
            c1[y][:, o:] -= 2 * h1 * lib.einsum('Qkp,Qkl->pl', Bs[y][:, :o, :], m)
        for (x, y), tb in self.tsum.items():
            fov = Fs[x][:nocc[x], nocc[x]:]
            c1[y][:nocc[y], nocc[y]:] += 2 * h1 * lib.einsum('ia,iakl->kl', fov, tb)
        if self.order == 2:
            y1 = [None] * nch
            for (x, y), tb in self.tsum.items():
                fov = Fs[x][:nocc[x], nocc[x]:]
                d = lib.einsum('ia,iakl->kl', fov, tb)
                y1[y] = d if y1[y] is None else y1[y] + d
            self.y1 = y1
            for (x, y), tb in self.tsum.items():
                c1[x][:nocc[x], nocc[x]:] += lib.einsum('iakl,kl->ia', tb, y1[y])
            r_occ = [None] * nch
            r_vir = [None] * nch
            for x, y, a, b, _ in self.items:
                f, ox, oy = Fs[x], nocc[x], nocc[y]
                fv = _l2(f[ox:, ox:], b)
                gg = _l1(f[:ox, :ox], b)
                c1[x][:ox, :ox] += _c1(a, fv)
                c1[x][ox:, ox:] += _c2(a, gg)
                gg -= fv
                fv = None
                c1[y][:oy, :oy] -= _c3(a, gg)
                c1[y][oy:, oy:] += _c4(a, gg)
                c0 += w * numpy.dot(a.ravel(), gg.ravel())
                gg = None
                ro = _c1(a, b)
                rv = _c2(a, b)
                r_occ[x] = ro if r_occ[x] is None else r_occ[x] + ro
                r_vir[x] = rv if r_vir[x] is None else r_vir[x] + rv
            self.r_occ, self.r_vir = r_occ, r_vir
            for s in range(nch):
                if r_occ[s] is None:
                    continue
                o = nocc[s]
                c1[s][:, :o] -= Fs[s][:, :o].dot(r_occ[s].T)
                c1[s][:, o:] -= Fs[s][:, o:].dot(r_vir[s])
        self.v = [_sym(c) for c in c1]
        self.e_c = c0 + self.w * sum(numpy.trace(v[:o, :o]) for v, o in zip(self.v, nocc))

    # ---- adjoint
    def vjp(self, ce, lam):
        '''Derivatives of ce E_c + sum_s <lam_s, v_s> with respect to B (general, not
        symmetrised), F_HF (MO, general) and eps.'''
        Bs, Fs, nocc, w = self.Bs, self.Fs, self.nocc, self.w
        nch = len(Bs)
        gB = [numpy.zeros_like(B) for B in Bs]
        gF = [numpy.zeros_like(F) for F in Fs]
        ge = [numpy.zeros_like(e) for e in self.eps]
        if not self.items:
            return gB, gF, ge
        # c1 enters through v = sym(c1) and E_c = c0 + w sum_occ v_ii
        G = []
        for s in range(nch):
            g = _sym(lam[s]).copy()
            g[numpy.diag_indices(nocc[s])] += ce * w
            G.append(g)
        c0b = ce
        tb_bar = {k: numpy.zeros_like(v) for k, v in self.tsum.items()}
        a_bar = [numpy.zeros_like(it[2]) for it in self.items]
        b_bar = [numpy.zeros_like(it[3]) for it in self.items]
        h1 = .5 if self.order == 1 else 1.
        gov = [numpy.zeros_like(x) for x in self.ov]
        # first order
        for y, m in self.m.items():
            o = nocc[y]
            g = G[y]
            mb = -h1 * w * c0b * self.ov[y]
            mb = mb + 2 * h1 * lib.einsum('pk,Qpl->Qkl', g[:, :o], Bs[y][:, :, o:])
            mb -= 2 * h1 * lib.einsum('pl,Qkp->Qkl', g[:, o:], Bs[y][:, :o, :])
            gov[y] -= h1 * w * c0b * m
            gB[y][:, :, o:] += 2 * h1 * lib.einsum('pk,Qkl->Qpl', g[:, :o], m)
            gB[y][:, :o, :] -= 2 * h1 * lib.einsum('pl,Qkl->Qkp', g[:, o:], m)
            for (x, yy), tb in self.tsum.items():
                if yy != y:
                    continue
                tb_bar[x, y] += lib.einsum('Qia,Qkl->iakl', self.ov[x], mb)
                gov[x] += lib.einsum('iakl,Qkl->Qia', tb, mb)
        if self.order == 2:
            y1b = [None] * nch
            for (x, y), tb in self.tsum.items():
                ox = nocc[x]
                d = lib.einsum('iakl,ia->kl', tb, G[x][:ox, ox:])
                y1b[y] = d if y1b[y] is None else y1b[y] + d
        for (x, y), tb in self.tsum.items():
            ox, oy = nocc[x], nocc[y]
            gyov = G[y][:oy, oy:]
            fov = Fs[x][:ox, ox:]
            pairs = [(2 * h1 * fov, gyov)]
            m = 2 * h1 * gyov
            if self.order == 2:
                pairs += [(G[x][:ox, ox:], self.y1[y]), (fov, y1b[y])]
                m = m + y1b[y]
            tb_bar[x, y] += _outer(pairs)
            gF[x][:ox, ox:] += lib.einsum('iakl,kl->ia', tb, m)
        if self.order == 2:
            ro_b, rv_b = [None] * nch, [None] * nch
            for s in range(nch):
                if self.r_occ[s] is None:
                    continue
                o = nocc[s]
                g, f = G[s], Fs[s]
                ro_b[s] = -g[:, :o].T.dot(f[:, :o])
                rv_b[s] = -f[:, o:].T.dot(g[:, o:])
                gF[s][:, :o] -= g[:, :o].dot(self.r_occ[s])
                gF[s][:, o:] -= g[:, o:].dot(self.r_vir[s].T)
            for k, (x, y, a, b, _) in enumerate(self.items):
                f, ox, oy = Fs[x], nocc[x], nocc[y]
                gx, gy = G[x], G[y]
                fvv, foo = f[ox:, ox:], f[:ox, :ox]
                fv = _l2(fvv, b)
                gg = _l1(foo, b)
                hh = gg - fv
                ab = a_bar[k]
                ab += _l1(gx[:ox, :ox], fv)
                fvb = _l1(gx[:ox, :ox].T, a)
                ab += _l2(gx[ox:, ox:], gg)
                ggb = _l2(gx[ox:, ox:].T, a)
                fv = gg = None
                ab -= _l3(gy[:oy, :oy], hh)
                ab += _l4(gy[oy:, oy:], hh)
                ab += w * c0b * hh
                hh = None
                hb = _l4(gy[oy:, oy:].T, a)
                hb -= _l3(gy[:oy, :oy].T, a)
                hb += w * c0b * a
                ggb += hb
                fvb -= hb
                hb = None
                bb = b_bar[k]
                bb += _l2(fvv.T, fvb)
                gF[x][ox:, ox:] += _c2(fvb, b)
                bb += _l1(foo.T, ggb)
                gF[x][:ox, :ox] += _c1(ggb, b)
                fvb = ggb = None
                ab += _l1(ro_b[x], b)
                ab += _l2(rv_b[x], b)
                bb += _l1(ro_b[x].T, a)
                bb += _l2(rv_b[x].T, a)
        # items -> raw amplitudes g/D
        raw_bar = {k: numpy.zeros_like(v) for k, v in self.raw.items()}
        cs, co = self.c_ss, self.c_os
        for k, (x, y, a, b, kind) in enumerate(self.items):
            bb = b_bar[k] + tb_bar[x, y]
            if kind == 'ss':
                raw_bar[x, y] += cs * (a_bar[k] + bb - _tt(bb))
            elif kind == 'os':
                key = (0, 0) if self.restricted else (0, 1)
                raw_bar[key] += co * (a_bar[k] + bb)
            else:
                raw_bar[0, 1] += co * (a_bar[k] + bb).transpose(2, 3, 0, 1)
        # raw = (ov_x ov_y) / D
        for (x, y), r in self.raw.items():
            rb = self._mask(x, y, raw_bar[x, y])
            d = self.eia[x][:, :, None, None] + self.eia[y][None, None] - self.shift
            gb = rb / d
            db = -(rb * r) / d
            gov[x] += lib.einsum('iajb,Qjb->Qia', gb, self.ov[y])
            gov[y] += lib.einsum('iajb,Qia->Qjb', gb, self.ov[x])
            ex = db.sum(axis=(2, 3))
            ey = db.sum(axis=(0, 1))
            for s, e in ((x, ex), (y, ey)):
                o = nocc[s]
                ge[s][:o] += e.sum(1)
                ge[s][o:] -= e.sum(0)
        for s in range(nch):
            o = nocc[s]
            gB[s][:, :o, o:] += gov[s]
        return gB, gF, ge



def _int3c_blocks(mol, auxmol, intor='int3c2e', comp=1, max_mb=100.):
    '''(p0, p1, (comp,) nao x nao x (p1 - p0) block of (mn|P)) over blocks of auxiliary
    shells, so that only one block of the AO three-index tensor is held.'''
    from pyscf import gto
    intor = mol._add_suffix(intor)
    atm, bas, env = gto.mole.conc_env(mol._atm, mol._bas, mol._env,
                                      auxmol._atm, auxmol._bas, auxmol._env)
    nao = mol.nao
    aux_loc = auxmol.ao_loc_nr()
    per_fn = comp * nao * nao * 8e-6
    s0 = 0
    while s0 < auxmol.nbas:
        s1 = s0 + 1
        while s1 < auxmol.nbas and (aux_loc[s1 + 1] - aux_loc[s0]) * per_fn <= max_mb:
            s1 += 1
        sl = (0, mol.nbas, 0, mol.nbas, mol.nbas + s0, mol.nbas + s1)
        blk = gto.moleintor.getints(intor, atm, bas, env, sl, comp, 0, 's1')
        yield aux_loc[s0], aux_loc[s1], blk
        s0 = s1


def xc_deriv(ni, mol, grids, xc, dms, xs, wE, restricted, max_memory=2000):
    '''Per-atom derivative (natm, 3) of wE E_xc[D] + sum_s <X_s, v_xc,s[D]> at fixed density
    matrices (no grid response).  dms, xs: one total density (R) or two spin densities (U).'''
    from pyscf.grad.rks import _gga_grad_sum_
    xctype = ni._xc_type(xc)
    if xctype != 'GGA':
        raise NotImplementedError('%s functionals (GGA only)' % xctype)
    nao = mol.nao
    ao_loc = mol.ao_loc_nr()
    ns = len(dms)
    vw = numpy.zeros((ns, 3, nao, nao))
    vv = numpy.zeros((ns, 3, nao, nao))
    for ao, mask, weight, coords in ni.block_loop(mol, grids, nao, 2, max_memory):
        ao_r = ao[:4]
        rho = numpy.array([ni.eval_rho(mol, ao_r, d, mask, xctype, hermi=1) for d in dms])
        rhox = numpy.array([ni.eval_rho(mol, ao_r, d, mask, xctype, hermi=1) for d in xs])
        if restricted:
            vxc, fxc = ni.eval_xc_eff(xc, rho[0], 2, xctype=xctype)[1:3]
            vxc, fxc = vxc[None], fxc[None, :, None]
        else:
            vxc, fxc = ni.eval_xc_eff(xc, rho, 2, xctype=xctype)[1:3]
        wv_all = wE * vxc + numpy.einsum('axbyg,byg->axg', fxc, rhox)
        for s in range(ns):
            for out, pot in ((vw[s], wv_all[s]), (vv[s], vxc[s])):
                wv = weight * pot
                wv[0] *= .5
                _gga_grad_sum_(out, mol, ao, wv, mask, ao_loc)
    de = numpy.zeros((mol.natm, 3))
    for a, (p0, p1) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        for s in range(ns):
            de[a] -= 2 * numpy.einsum('xij,ij->x', vw[s][:, p0:p1], dms[s][p0:p1])
            de[a] -= 2 * numpy.einsum('xij,ij->x', vv[s][:, p0:p1], xs[s][p0:p1])
    return de


class Gradients(lib.StreamObject):
    '''Analytic nuclear gradient of a converged R/U OBMP2, O2BMP2, OBDH or O2BDH with density
    fitting (``mp.density_fit()``).

    Attributes:
        zvec_tol : float
            Relative residual of the Z-vector equations (GMRES).
        degen_tol : float
            Rotations between orbitals closer in energy than this are treated as redundant.

    Example:
        >>> mp = pycmf.OBMP2(mf).density_fit().run()
        >>> de = mp.nuc_grad_method().kernel()
    '''

    _keys = {'mp', 'mol', 'zvec_tol', 'degen_tol', 'de', 'info'}

    def __init__(self, mp):
        from pycmf.mol.obmp2 import ROBMP2, UOBMP2
        if not isinstance(mp, (ROBMP2, UOBMP2)):
            raise NotImplementedError('analytic gradient for %s' % type(mp).__name__)
        if mp.with_df is None:
            raise NotImplementedError('the analytic gradient needs density fitting: '
                                      'mp.density_fit()')
        if getattr(mp, 'laplace', False):
            raise NotImplementedError('analytic gradient with laplace=True')
        for key in ('fno_thresh', 'fno_nvir', 'with_solvent'):
            if getattr(mp, key, None):
                raise NotImplementedError('analytic gradient with %s' % key)
        if getattr(mp, 'amplitudes', 'mp1') != 'mp1' or getattr(mp, 'c_w', 0):
            raise NotImplementedError('analytic gradient for W/LCCD amplitudes')
        self.mp = mp
        self.mol = mp.mol
        self.verbose = mp.verbose
        self.stdout = mp.stdout
        self.zvec_tol = 1e-10
        self.degen_tol = 1e-8
        self.de = None
        self.info = {}

    # ---- setup
    def _blk_mb(self):
        '''Size (MB) of one block of the AO three-index tensor: a quarter of the memory
        left under ``mp.max_memory``, at least 20 MB.'''
        return max(20., .25 * (self.mp.max_memory - lib.current_memory()[0]))

    def _init(self):
        mp, mol = self.mp, self.mol
        from pycmf.mol.obmp2 import ROBMP2
        self.restricted = isinstance(mp, ROBMP2)
        self.occ = 2. if self.restricted else 1.
        e, c, nocc = mp._channels()
        self.ncore = list(mp._ncore(nocc))
        self.eps = [numpy.asarray(x) for x in e]
        self.c = [numpy.asarray(x) for x in c]
        self.nocc = list(nocc)
        self.hf = mp.get_hf()
        if getattr(self.hf, 'with_df', None) is not None:
            raise NotImplementedError('mean field with density fitting')
        self.is_dh = hasattr(mp, 'get_ks') and hasattr(mp, '_functional')
        if self.is_dh:
            self.ks = mp.get_ks()
            self.xc, self.ac = mp._functional()
            ni = self.ks._numint
            omega, alpha, hyb = ni.rsh_and_hybrid_coeff(self.xc, spin=mol.spin)
            if omega != 0 or self.ks.do_nlc():
                raise NotImplementedError('range-separated or NLC functionals')
            self.kref = hyb
        else:
            self.ac, self.kref = 1., 1.
        self.opts = dict(c_os=float(mp.c_os), c_ss=float(mp.c_ss), bch_order=int(mp.bch_order),
                         shift=float(mp.level_shift), restricted=self.restricted,
                         ncore=self.ncore)

    def _densities(self):
        return [self.occ * c[:, :o].dot(c[:, :o].T) for c, o in zip(self.c, self.nocc)]

    def _pack(self, xs):
        return xs[0] if self.restricted else numpy.asarray(xs)

    def _jk_resp(self, xs, kfac):
        '''<X, F(D + d)> - <X, F(D)> = <R[X], d> for the J - kfac K part of the Fock matrix.'''
        if self.restricted:
            vj, vk = self.hf.get_jk(self.mol, xs[0], hermi=1)
            return [vj - .5 * kfac * vk]
        vj, vk = self.hf.get_jk(self.mol, numpy.asarray(xs), hermi=1)
        return [vj[0] + vj[1] - kfac * vk[s] for s in range(2)]

    def _setup(self):
        mp, mol = self.mp, self.mol
        auxmol = df.addons.make_auxmol(mol, mp.with_df.auxbasis)
        self.auxmol = auxmol
        nao, naux = mol.nao, auxmol.nao
        j2c = auxmol.intor('int2c2e', hermi=1)
        self.L = scipy.linalg.cholesky(j2c, lower=True)
        # (P|pq) in the MO basis from blocks of the AO tensor, then L^-1 over P
        nmo = [c.shape[1] for c in self.c]
        mo3 = [numpy.empty((naux, n * n)) for n in nmo]
        for p0, p1, blk in _int3c_blocks(mol, auxmol, max_mb=self._blk_mb()):
            blk = blk.reshape(nao, nao, p1 - p0).transpose(2, 0, 1)
            for m, c, n in zip(mo3, self.c, nmo):
                m[p0:p1] = numpy.matmul(c.T, numpy.matmul(blk, c)).reshape(p1 - p0, n * n)
            blk = None
        self.B = [scipy.linalg.solve_triangular(self.L, m, lower=True, overwrite_b=True)
                  .reshape(naux, n, n) for m, n in zip(mo3, nmo)]
        mo3 = None
        h = self.hf.get_hcore()
        dms = self._densities()
        vhf = self.hf.get_veff(mol, self._pack(dms))
        vhf = [vhf] if self.restricted else list(vhf)
        self.fhf_ao = [h + v for v in vhf]
        if self.is_dh:
            vxc = self.ks.get_veff(mol, self._pack(dms))
            self.e_ref = self.ks.energy_elec(self._pack(dms), h, vxc)[0]
            vxc = [vxc] if self.restricted else list(vxc)
            self.fref_ao = [h + v for v in vxc]
            mo_coeff = self._pack(self.c)
            mo_occ = self._pack([numpy.where(numpy.arange(c.shape[1]) < o, self.occ, 0.)
                                 for c, o in zip(self.c, self.nocc)])
            # PySCF sizes the response grid blocks for at least 2000 MB by default
            mem = max(100., .5 * (self.mp.max_memory - lib.current_memory()[0]))
            vr = self.ks.gen_response(mo_coeff, mo_occ, hermi=1, max_memory=mem)
            if self.restricted:
                self.resp_ref = lambda xs: [vr(xs[0])]
            else:
                self.resp_ref = lambda xs: list(vr(numpy.asarray(xs)))
        else:
            self.e_ref = self.hf.energy_elec(self._pack(dms), h, self._pack(vhf))[0]
            self.fref_ao = self.fhf_ao
            self.resp_ref = lambda xs: self._jk_resp(xs, 1.)
        self.fhf = [c.T.dot(f).dot(c) for c, f in zip(self.c, self.fhf_ao)]
        self.fref = [c.T.dot(f).dot(c) for c, f in zip(self.c, self.fref_ao)]
        self.corr = _Correlation(self.B, self.fhf, self.eps, self.nocc, **self.opts)
        self.e_c = self.corr.e_c
        self.e_tot = self.e_ref + self.ac * self.e_c + mol.energy_nuc()
        self.fbar = [fr + self.ac * v for fr, v in zip(self.fref, self.corr.v)]

    # ---- Lagrangian derivatives
    def _derivs(self, wE, lam):
        '''Y_s = dL/dM_s, dL/deps_s and the pieces of the nuclear gradient for
        L = wE E + sum_s <Lam_s, fbar_s> - lam_eps . eps.'''
        ac = self.ac
        gB, gF, ge = self.corr.vjp(wE * ac, [ac * x for x in lam])
        gB = [.5 * (x + x.transpose(0, 2, 1)) for x in gB]
        lsym = [_sym(x) for x in lam]
        wsym = [_sym(x) for x in gF]
        xl = [c.dot(m).dot(c.T) for c, m in zip(self.c, lsym)]
        xw = [c.dot(m).dot(c.T) for c, m in zip(self.c, wsym)]
        if self.is_dh:
            r1 = self.resp_ref(xl)
            r2 = self._jk_resp(xw, 1.)
            g = [wE * f + a + b for f, a, b in zip(self.fref_ao, r1, r2)]
        else:
            r = self._jk_resp([a + b for a, b in zip(xl, xw)], 1.)
            g = [wE * f + a for f, a in zip(self.fref_ao, r)]
        ys, des = [], []
        for s in range(len(self.c)):
            c, o = self.c[s], self.nocc[s]
            y = 2 * lib.einsum('Qtq,Qpq->tp', self.B[s], gB[s])
            y += 2 * self.fref[s].dot(lsym[s]) + 2 * self.fhf[s].dot(wsym[s])
            y[:, :o] += 2 * self.occ * c.T.dot(g[s]).dot(c[:, :o])
            ys.append(y)
            des.append(ge[s] - numpy.diag(lam[s]))
        return ys, des, dict(gB=gB, xl=xl, xw=xw)

    def kernel(self):
        cput0 = (logger.process_clock(), logger.perf_counter())
        log = logger.new_logger(self)
        self._init()
        self._setup()
        if abs(self.e_tot - self.mp.e_tot) > 1e-6:
            log.warn('energy of the gradient code %.10f differs from mp.e_tot %.10f',
                     self.e_tot, self.mp.e_tot)
        nch = len(self.c)
        idx = []
        for s in range(nch):
            e = self.eps[s]
            il = numpy.tril_indices(len(e), -1)
            keep = abs(e[il[0]] - e[il[1]]) >= self.degen_tol
            idx.append((il[0][keep], il[1][keep]))
        self.info['n_redundant'] = int(sum(len(numpy.tril_indices(len(e), -1)[0]) - len(i[0])
                                           for e, i in zip(self.eps, idx)))
        self.info['max_F'] = max(max(abs(fb[i]).max(initial=0), abs(numpy.diag(fb) - e).max())
                                 for fb, i, e in zip(self.fbar, idx, self.eps))
        if self.info['max_F'] > 1e-6:
            log.warn('the OBMP2 equations are not converged (max |F| = %.1e); tighten '
                     'conv_tol_grad', self.info['max_F'])

        def to_mats(vec):
            out, p = [], 0
            for s in range(nch):
                n, k = len(self.eps[s]), len(idx[s][0])
                m = numpy.zeros((n, n))
                m[idx[s]] = vec[p:p + k]
                m[numpy.diag_indices(n)] = vec[p + k:p + k + n]
                out.append(m)
                p += k + n
            return out

        def to_vec(ys, des):
            return numpy.concatenate([numpy.concatenate([(y - y.T)[idx[s]], des[s]])
                                      for s, (y, de) in enumerate(zip(ys, des))])

        zero = [numpy.zeros_like(f) for f in self.fbar]
        ys0, des0, _ = self._derivs(1., zero)
        dEdy = to_vec(ys0, des0)

        def matvec(v):
            return to_vec(*self._derivs(0., to_mats(v))[:2])

        d = numpy.concatenate([numpy.concatenate([e[i[0]] - e[i[1]], -numpy.ones(len(e))])
                               for e, i in zip(self.eps, idx)])
        N = len(dEdy)
        op = sla.LinearOperator((N, N), matvec=matvec, dtype=float)
        prec = sla.LinearOperator((N, N), matvec=lambda v: v / d, dtype=float)
        it = [0]
        kw = dict(M=prec, atol=0., restart=100, maxiter=20, callback_type='pr_norm',
                  callback=lambda r: it.__setitem__(0, it[0] + 1))
        try:
            lam, info = sla.gmres(op, -dEdy, rtol=self.zvec_tol, **kw)
        except TypeError:                     # SciPy < 1.12
            lam, info = sla.gmres(op, -dEdy, tol=self.zvec_tol, **kw)
        if info != 0:
            raise RuntimeError('Z-vector equations did not converge (GMRES info %d)' % info)
        self.info['zvec_iter'] = it[0]
        log.info('Z-vector: %d GMRES iterations', it[0])
        ys, des, parts = self._derivs(1., to_mats(lam))
        self.de = self._contract(ys, parts)
        log.timer('OBMP2 gradient', *cput0)
        if self.verbose >= logger.NOTE:
            log.note('--------------- %s gradients ---------------', type(self.mp).__name__)
            for a in range(self.mol.natm):
                log.note('%d %s  %15.10f %15.10f %15.10f', a, self.mol.atom_symbol(a),
                         *self.de[a])
            log.note('----------------------------------------------')
        return self.de

    grad = kernel

    def as_scanner(self):
        '''Energy and gradient at a new geometry, ``e, de = scanner(mol)``, for
        :func:`pyscf.geomopt.geometric_solver.optimize`.  The mean field and the OBMP2
        equations are solved again from the converged density of the previous point.'''
        return _GradScanner(self)


    # ---- nuclear derivative at fixed orbital coefficients
    def _contract(self, ys, parts):
        mol, auxmol = self.mol, self.auxmol
        nao, naux = mol.nao, auxmol.nao
        natm = mol.natm
        de = numpy.zeros((natm, 3))
        aoslices = mol.aoslice_by_atom()
        auxslices = auxmol.aoslice_by_atom()
        dms = self._densities()
        xl, xw = parts['xl'], parts['xw']
        # (1) DF integrals: Gamma^P_mn = L^-T [C gB C^T]
        gam = sum(numpy.matmul(c, numpy.matmul(g, c.T)) for g, c in zip(parts['gB'], self.c))
        parts['gB'] = None
        gam = scipy.linalg.solve_triangular(self.L, gam.reshape(naux, -1), lower=True,
                                            trans='T', overwrite_b=True)
        gam = gam.reshape(naux, nao, nao)
        # d/dV of the 2c metric: -1/2 Gamma (P|mn) V^-1 contracted, via the AO 3c tensor;
        # the 3c integrals and their derivatives are read in blocks of auxiliary shells
        mb = self._blk_mb()
        g2 = gam.reshape(naux, -1)
        dedv = numpy.empty((naux, naux))
        for p0, p1, blk in _int3c_blocks(mol, auxmol, max_mb=mb):
            dedv[:, p0:p1] = -.5 * g2.dot(blk.reshape(nao * nao, p1 - p0))
        blk = None
        dedv = scipy.linalg.solve_triangular(self.L, dedv.T, lower=True)
        dedv = scipy.linalg.solve_triangular(self.L, dedv, lower=True, trans='T').T
        dedv = _sym(dedv)
        t = numpy.zeros((3, nao))
        for p0, p1, blk in _int3c_blocks(mol, auxmol, 'int3c2e_ip1', 3, mb / 3):
            t += lib.einsum('xmnP,Pmn->xm', blk.reshape(3, nao, nao, p1 - p0), gam[p0:p1])
        u = numpy.empty((3, naux))
        for p0, p1, blk in _int3c_blocks(mol, auxmol, 'int3c2e_ip2', 3, mb / 3):
            u[:, p0:p1] = lib.einsum('xmnP,Pmn->xP', blk.reshape(3, nao, nao, p1 - p0),
                                     gam[p0:p1])
        blk = gam = g2 = None
        v2 = auxmol.intor('int2c2e_ip1', comp=3)
        w = numpy.einsum('xPQ,PQ->xP', v2, dedv)
        for a in range(natm):
            p0, p1 = aoslices[a, 2:]
            q0, q1 = auxslices[a, 2:]
            de[a] -= 2 * t[:, p0:p1].sum(1) + u[:, q0:q1].sum(1) + 2 * w[:, q0:q1].sum(1)
        # (2) hcore
        xtot = [a + b for a, b in zip(xl, xw)]
        hgen = rhf_grad.Gradients(self.hf).hcore_generator(mol)
        dsum = sum(dms) + sum(xtot)
        for a in range(natm):
            de[a] += numpy.einsum('xij,ij->x', hgen(a), dsum)
        # (3) Coulomb and exchange
        ns = len(dms)
        mats = dms + xl + xw
        vj, vk = rhf_grad.get_jk(mol, numpy.asarray(mats))
        vj = vj.reshape(len(mats), 3, nao, nao)
        vk = vk.reshape(len(mats), 3, nao, nao)
        iD = list(range(ns))
        iL = list(range(ns, 2 * ns))
        iW = list(range(2 * ns, 3 * ns))
        vjD, vjX = vj[iD].sum(0), vj[iL].sum(0) + vj[iW].sum(0)
        dt, xt = sum(dms), sum(xtot)
        kr = self.kref
        for a in range(natm):
            p0, p1 = aoslices[a, 2:]

            def dot(v, m):
                return numpy.einsum('xij,ij->x', v[:, p0:p1], m[p0:p1])
            de[a] += 2 * dot(vjD, dt) + 2 * dot(vjD, xt) + 2 * dot(vjX, dt)
            if self.restricted:
                D, L_, W_ = dms[0], xl[0], xw[0]
                de[a] -= kr * dot(vk[0], D)
                de[a] -= kr * (dot(vk[0], L_) + dot(vk[1], D))
                de[a] -= dot(vk[0], W_) + dot(vk[2], D)
            else:
                for s in range(2):
                    D, L_, W_ = dms[s], xl[s], xw[s]
                    de[a] -= 2 * kr * dot(vk[iD[s]], D)
                    de[a] -= 2 * kr * (dot(vk[iD[s]], L_) + dot(vk[iL[s]], D))
                    de[a] -= 2 * (dot(vk[iD[s]], W_) + dot(vk[iW[s]], D))
        # (4) exchange-correlation
        if self.is_dh:
            ks = self.ks
            de += xc_deriv(ks._numint, mol, ks.grids, self.xc, dms, xl, 1., self.restricted,
                           max_memory=max(50, ks.max_memory - lib.current_memory()[0]))
        # (5) orbital connection
        ipovlp = mol.intor('int1e_ipovlp', comp=3)
        for a in range(natm):
            p0, p1 = aoslices[a, 2:]
            s1 = numpy.zeros((3, nao, nao))
            s1[:, p0:p1] -= ipovlp[:, p0:p1]
            s1 = s1 + s1.transpose(0, 2, 1)
            for c, y in zip(self.c, ys):
                de[a] -= .5 * numpy.einsum('xpq,pq->x', lib.einsum('ip,xij,jq->xpq', c, s1, c), y)
        de += rhf_grad.grad_nuc(mol)
        return de


class _GradScanner(lib.GradScanner):
    def __init__(self, g):
        self.__dict__.update(g.__dict__)
        self.base = g.mp

    def __call__(self, mol_or_geom, **kwargs):
        from pyscf import gto
        if isinstance(mol_or_geom, gto.MoleBase):
            mol = mol_or_geom
        else:
            mol = self.mol.set_geom_(mol_or_geom, inplace=False)
        mp0 = self.base
        mf0 = mp0._scf
        dm0 = mf0.make_rdm1()
        mf = mf0.copy().reset(mol)
        mf.kernel(dm0=dm0)
        mp = mp0.copy().reset(mol)
        mp._scf = mf
        mp.mo_coeff, mp.mo_occ, mp.mo_energy = mf.mo_coeff, mf.mo_occ, None
        mp.e_hf = mf.e_tot
        if mp0.with_df is not None:
            mp.with_df = None
            mp.density_fit(auxbasis=mp0.with_df.auxbasis)
        mp.kernel()
        g = Gradients(mp)
        for key in ('zvec_tol', 'degen_tol', 'verbose'):
            setattr(g, key, getattr(self, key))
        de = g.kernel()
        self.mol, self.base, self.de, self.info = mol, mp, de, g.info
        return mp.e_tot, de
