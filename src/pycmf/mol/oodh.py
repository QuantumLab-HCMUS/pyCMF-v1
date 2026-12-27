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
Orbital-optimized double hybrids (OO-DH), unrestricted.

The energy of a double hybrid,

    E[C] = E_KS[a_x HF + (1 - a_x) X, (1 - a_c) C; D]  +  a_c E_2[C],

is minimized with respect to the orbitals.  E_2 is the MP2 energy built
with the Kohn-Sham Fock matrix of the same orbitals, in semicanonical form
(the occupied-occupied and virtual-virtual blocks of the Fock matrix are
diagonalized; the occupied-virtual block, i.e. the singles, is left out).
This is the Lagrangian of OO-MP2 with a Kohn-Sham reference:
U. Bozkaya, J. M. Turney, Y. Yamaguchi, H. F. Schaefer and C. D. Sherrill,
J. Chem. Phys. 135, 104103 (2011) [OO-MP2]; R. Peverati and
M. Head-Gordon, J. Chem. Phys. 139, 024110 (2013) [OO-DH];
F. Neese et al., J. Chem. Theory Comput. 5, 3060 (2009) [OO-RI-B2PLYP].

The energy is variational in the orbitals.  With the Hylleraas functional
written in spin orbitals,

    E_2 = 1/2 sum t_ijab <ij||ab> + sum_pq f_pq gamma_pq,

the derivative with respect to the rotation x_ai (phi_i -> phi_i + x_ai
phi_a) is

    dE/dx_ai = 2 f_ai + a_c [ sum_jbc t_ijbc <aj||bc> - sum_jkb t_jkab <jk||ib>
                              + 2 (f gamma - gamma f)_ai + 2 R[gamma]_ai ],

where gamma is the unrelaxed MP2 density correction and R[gamma] the
response of the Kohn-Sham Fock matrix to it (Coulomb, scaled exchange and
the exchange-correlation kernel).  The last term is what makes the
gradient exact for a functional of the density.  The self-consistent loop
of pyCMF diagonalizes

    fbar = f_KS + a_c v,     v_ai = 1/2 (dE/dx_ai - 2 f_ai) / a_c,  v_ij = v_ab = 0,

so that the converged fbar_ai is half the orbital gradient.

The functional is chosen as for OBDH, but the default is B2PLYP.  ``ax = ac = 1``
with ``xc_x = xc_c = ''`` is OO-MP2; ``ac = 0`` is hybrid DFT.  ``c_os`` and
``c_ss`` scale the two spin components (spin-component-scaled OO-DH).
Integrals are exact (four-index blocks in memory) or density fitted.

The default is the amplitude path.  With ``laplace=True`` (opt-in; density
fitting and ``c_ss = 0`` only) the
opposite-spin energy, gamma and the integral part of the gradient come from
Laplace-transformed denominators (:func:`pycmf.mol.laplace.os_lagrangian`)
without the amplitudes, in O(n_q N_aux^2 o v) operations; the gradient is
the exact one of the Laplace energy.
'''

import functools

import numpy
import scipy.linalg
from pyscf import ao2mo, dft, gto, lib, scf
from pyscf.lib import logger

from pycmf.core import status
from pycmf.mol import active, laplace
from pycmf.mol.obdh import _OBDHMixin, double_hybrid
from pycmf.mol.obmp2 import Intermediates, UOBMP2


class _Blocks:
    '''Two-electron integrals (pq|rs) with p, q, r, s in the occupied (o) or
    virtual (v) space of a spin.'''

    def __init__(self, mp, orbs):
        self.orbs = orbs        # [(Co, Cv) per spin]
        self.mol = mp.mol
        self.with_df = mp.with_df
        self._b = None
        if self.with_df is not None:
            self._b = self._df_factors()

    def _df_factors(self):
        '''B_oo and B_ov per spin; the vv factors (naux v^2, the largest) are
        not stored: B_vv Y products go through the AO integrals
        (:meth:`vv_dot`), and :meth:`get` builds them only on request.'''
        nao = self.mol.nao
        out = [{} for _ in self.orbs]
        chunks = {s: {k: [] for k in ('oo', 'ov')} for s in range(len(self.orbs))}
        for lpq in self.with_df.loop():
            lpq = lib.unpack_tril(lpq).reshape(-1, nao, nao)
            for s, (co, cv) in enumerate(self.orbs):
                half_o = lib.einsum('Lpq,qi->Lpi', lpq, co)
                chunks[s]['oo'].append(lib.einsum('pi,Lpj->Lij', co, half_o))
                chunks[s]['ov'].append(lib.einsum('Lpi,pa->Lia', half_o, cv))
        for s in range(len(self.orbs)):
            for k, v in chunks[s].items():
                out[s][k] = numpy.concatenate(v, axis=0)
            out[s]['vv_dot'] = functools.partial(self.vv_dot, s)
        return out

    def _vv(self, s):
        if 'vv' not in self._b[s]:
            nao = self.mol.nao
            cv = self.orbs[s][1]
            self._b[s]['vv'] = numpy.concatenate(
                [lib.einsum('pa,Lpq,qb->Lab', cv, lib.unpack_tril(lpq).reshape(-1, nao, nao), cv)
                 for lpq in self.with_df.loop()], axis=0)
        return self._b[s]['vv']

    def vv_dot(self, s, y, cols=None):
        '''sum_{Q,a} B^Q_{c,a} Y^Q_{k,a} -> [c, k] for all virtuals c of spin s;
        y has shape (naux, k, a), the a running over the virtuals ``cols``
        (all if None).  O(naux nao^2 k) through the AO integrals, without
        the naux v^2 factors.'''
        nao = self.mol.nao
        cv = self.orbs[s][1]
        cva = cv if cols is None else cv[:, cols]
        nk = y.shape[1]
        z = numpy.zeros((nao, nk))
        q0 = 0
        for lpq in self.with_df.loop():
            nq = lpq.shape[0]
            lpq = lib.unpack_tril(lpq).reshape(nq, nao, nao)
            # X^Q_{nu,k} = sum_a C[nu,a] Y^Q_{k,a}
            x = lib.einsum('na,Qka->Qnk', cva, y[q0:q0 + nq])
            z += lib.dot(lpq.transpose(1, 0, 2).reshape(nao, -1), x.reshape(-1, nk))
            q0 += nq
        return cv.T.dot(z)

    def get(self, s, pq, t, rs):
        '''(pq|rs), pq of spin s and rs of spin t, e.g. get(0, 'vv', 1, 'ov').'''
        if self._b is not None:
            bs = self._vv(s) if pq == 'vv' else self._b[s][pq]
            bt = self._vv(t) if rs == 'vv' else self._b[t][rs]
            return lib.einsum('Lpq,Lrs->pqrs', bs, bt)
        sel = {'o': 0, 'v': 1}
        cs = [self.orbs[s][sel[pq[0]]], self.orbs[s][sel[pq[1]]],
              self.orbs[t][sel[rs[0]]], self.orbs[t][sel[rs[1]]]]
        eri = ao2mo.general(self.mol, cs, compact=False)
        return eri.reshape([c.shape[1] for c in cs])


def _semicanonical(fock_mo, n):
    '''Rotation that diagonalizes the oo and vv blocks.'''
    eo, uo = scipy.linalg.eigh(fock_mo[:n, :n])
    ev, uv = scipy.linalg.eigh(fock_mo[n:, n:])
    return numpy.hstack((eo, ev)), scipy.linalg.block_diag(uo, uv)


def _semicanonical_blocks(fock_mo, bounds):
    '''Rotation that diagonalizes the diagonal blocks [b0:b1], [b1:b2], ...'''
    es, us = [], []
    for p0, p1 in zip(bounds[:-1], bounds[1:]):
        e, u = scipy.linalg.eigh(fock_mo[p0:p1, p0:p1])
        es.append(e)
        us.append(u)
    return numpy.hstack(es), scipy.linalg.block_diag(*us)


def _eri(ints, s, t, cs):
    '''(pq|rs) with coefficient blocks cs = (Cp, Cq) of spin s, (Cr, Cs) of
    spin t (exact integrals).'''
    eri = ao2mo.general(ints.mol, cs, compact=False)
    return eri.reshape([c.shape[1] for c in cs])


def mp2_lagrangian(ints, mo_energy, nocc, c_os=1., c_ss=1., ncore=None, nva=None,
                   extra=None):
    '''MP2 energy (semicanonical orbitals), the density correction gamma and
    the integral part of the orbital gradient.

    The amplitudes run over the active occupied orbitals (above ``ncore``)
    and the first ``nva`` virtuals of each spin.

    Returns:
        e_ss, e_os : same- and opposite-spin energies (unscaled)
        gamma : [(gamma_oo, gamma_vv)] per spin over the active orbitals, scaled
        w : [w_vo] per spin, sum t<aj||bc> - sum t<jk||ib>, scaled, over all
            virtuals and (with ``extra``) all occupied orbitals; without
            ``extra`` over the active ones
        extra : if a dict, receives 'gcore': [g_cj] per spin, sum_kbd
            t_jkbd <ck||bd> for c frozen core and j active (scaled)
    '''
    nchan = 2
    if ncore is None:
        ncore = [0] * nchan
    nvir = [len(e) - n for e, n in zip(mo_energy, nocc)]
    if nva is None:
        nva = nvir
    act = [slice(c, n) for c, n in zip(ncore, nocc)]
    kv = [slice(0, a) for a in nva]
    eo = [e[c:n] for e, c, n in zip(mo_energy, ncore, nocc)]
    ev = [e[n:n + a] for e, n, a in zip(mo_energy, nocc, nva)]
    df = ints._b is not None
    if not df:
        co = [o for o, v in ints.orbs]
        cv = [v for o, v in ints.orbs]

    def ovov(x, y):
        if df:
            return lib.einsum('Lia,Ljb->ijab', ints._b[x]['ov'][:, act[x], kv[x]],
                              ints._b[y]['ov'][:, act[y], kv[y]])
        g = _eri(ints, x, y, (co[x][:, act[x]], cv[x][:, kv[x]],
                              co[y][:, act[y]], cv[y][:, kv[y]]))
        return g.transpose(0, 2, 1, 3)

    def denom(x, y):
        return (eo[x][:, None, None, None] + eo[y][None, :, None, None]
                - ev[x][None, None, :, None] - ev[y][None, None, None, :])

    t, e = {}, {}
    for x, y in ((0, 0), (0, 1), (1, 1)):
        g = ovov(x, y)
        if x == y:
            g = g - g.transpose(0, 1, 3, 2)
            t[x, y] = g / denom(x, y)
            e[x, y] = .25 * numpy.einsum('ijab,ijab->', t[x, y], g)
        else:
            t[x, y] = g / denom(x, y)
            e[x, y] = numpy.einsum('ijab,ijab->', t[x, y], g)
        g = None
    t[1, 0] = t[0, 1].transpose(1, 0, 3, 2)

    gamma, w, gcore = [], [], []
    for s in (0, 1):
        o = 1 - s
        c = ncore[s]
        tss, tos = t[s, s], t[s, o]          # tos[i_s, j_o, a_s, b_o]
        goo = -(.5 * c_ss * lib.einsum('ikab,jkab->ij', tss, tss)
                + c_os * lib.einsum('ikab,jkab->ij', tos, tos))
        gvv = (.5 * c_ss * lib.einsum('ijac,ijbc->ab', tss, tss)
               + c_os * lib.einsum('ijac,ijbc->ab', tos, tos))
        gamma.append((goo, gvv))
        ka = nva[s]
        if df:
            b, bo = ints._b[s], ints._b[o]
            # Y_Q,ka = sum_jb t_kjab B_Q,jb over both spins of j
            y = (c_ss * lib.einsum('kjab,Qjb->Qka', tss, b['ov'][:, act[s], kv[s]])
                 + c_os * lib.einsum('kjab,Qjb->Qka', tos, bo['ov'][:, act[o], kv[o]]))
            # sum_jab t_kjab <cj||ab> = 2 sum_Qa B_Q,ca Y_Q,ka
            w1 = 2 * ints.vv_dot(s, y, kv[s])
            # sum_ijb t_ijcb <ij||kb> = 2 sum_Qi B_Q,ik Y_Q,ic
            w2 = 2 * lib.einsum('Qik,Qic->ck', b['oo'][:, act[s], :], y)
            gc = 2 * lib.einsum('Qcb,Qjb->cj', b['ov'][:, :c, kv[s]], y)
            y = None
        else:
            cvs, cos_ = cv[s][:, kv[s]], co[o][:, act[o]]
            w1 = 2 * (c_ss * lib.einsum('kjab,cajb->ck', tss, _eri(
                          ints, s, s, (cv[s], cvs, co[s][:, act[s]], cvs)))
                      + c_os * lib.einsum('kjab,cajb->ck', tos, _eri(
                          ints, s, o, (cv[s], cvs, cos_, cv[o][:, kv[o]]))))
            w2 = 2 * (c_ss * lib.einsum('ijcb,ikjb->ck', tss, _eri(
                          ints, s, s, (co[s][:, act[s]], co[s], co[s][:, act[s]], cvs)))
                      + c_os * lib.einsum('ijcb,ikjb->ck', tos, _eri(
                          ints, s, o, (co[s][:, act[s]], co[s], cos_, cv[o][:, kv[o]]))))
            gc = 2 * (c_ss * lib.einsum('jkbd,cbkd->cj', tss, _eri(
                          ints, s, s, (co[s][:, :c], cvs, co[s][:, act[s]], cvs)))
                      + c_os * lib.einsum('jkbd,cbkd->cj', tos, _eri(
                          ints, s, o, (co[s][:, :c], cvs, cos_, cv[o][:, kv[o]]))))
        # w1 has no core column: the core carries no amplitude
        wf = numpy.zeros((w1.shape[0], nocc[s]))
        wf[:, c:] = w1
        wf[:ka] -= w2
        if extra is None:
            wf = wf[:, c:]
        w.append(wf)
        gcore.append(gc)
    if extra is not None:
        extra['gcore'] = gcore
    return e[0, 0] + e[1, 1], e[0, 1], gamma, w


def _fno_density(ints, mo_energy, nocc, ncore, c_os, c_ss):
    '''Virtual block of the unrelaxed MP2 density (scaled as gamma_vv of
    :func:`mp2_lagrangian`) and E2 = c_ss e_ss + c_os e_os in the full
    virtual space, one active occupied orbital at a time.'''
    eo = [e[:n] for e, n in zip(mo_energy, nocc)]
    ev = [e[n:] for e, n in zip(mo_energy, nocc)]
    nvir = [len(v) for v in ev]
    dvir = [numpy.zeros((v, v)) for v in nvir]
    df = ints._b is not None
    e_ss = e_os = 0.

    def slice_i(x, y, i):
        # (ia|jb) as [a, j, b] for one i of spin x, j active of spin y
        if df:
            return lib.einsum('La,Ljb->ajb', ints._b[x]['ov'][:, i],
                              ints._b[y]['ov'][:, ncore[y]:])
        co, cv = ints.orbs[x]
        g = _eri(ints, x, y, (co[:, i:i + 1], cv, ints.orbs[y][0][:, ncore[y]:],
                              ints.orbs[y][1]))
        return g[0]

    for x in (0, 1):
        for i in range(ncore[x], nocc[x]):
            # opposite spin, x = 0 carries both densities; same spin per x
            for y in ((x, 1 - x) if x == 0 else (x,)):
                if y == x and c_ss == 0:
                    continue
                if y != x and c_os == 0:
                    continue
                g = slice_i(x, y, i)
                d = (eo[x][i] - ev[x][:, None, None] + eo[y][None, ncore[y]:, None]
                     - ev[y][None, None, :])
                if y == x:
                    ga = g - g.transpose(2, 1, 0)
                    tt = ga / d
                    e_ss += .25 * numpy.dot(tt.ravel(), ga.ravel())
                    dvir[x] += .5 * c_ss * lib.dot(tt.reshape(nvir[x], -1),
                                                   tt.reshape(nvir[x], -1).T)
                else:
                    tt = g / d
                    e_os += numpy.dot(tt.ravel(), g.ravel())
                    dvir[x] += c_os * lib.dot(tt.reshape(nvir[x], -1),
                                              tt.reshape(nvir[x], -1).T)
                    dvir[y] += c_os * lib.dot(tt.reshape(-1, nvir[y]).T,
                                              tt.reshape(-1, nvir[y]))
    return dvir, c_ss * e_ss + c_os * e_os


class UOODH(_OBDHMixin, UOBMP2):
    '''Orbital-optimized double hybrid with an unrestricted reference.

    Attributes are those of OBDH (``xc``, ``ax``, ``ac``, ``xc_x``, ``xc_c``,
    ``grids_level``) and of the self-consistent loop (``conv_tol``,
    ``conv_tol_grad``, ``max_cycle``, ``diis``, ``occupation``).  ``c_os`` and
    ``c_ss`` scale the opposite- and same-spin parts of E_2.

    Saved results:
        e_tot : orbital-optimized double-hybrid energy
        e_ref : Kohn-Sham part of the energy (E_SCF)
        e_pt2 : unscaled second-order energy E_2 (e_tot = e_ref + ac e_pt2)
        e_dh : non-optimized double-hybrid energy on the starting orbitals
    '''

    e_pt2 = None
    e_dh = None
    _variational = True
    # the Laplace cost is linear in the number of points here (n_q^2 for the
    # OBMP2 potential): 10 points, 3e-8 Ha in E_os for six waters/cc-pVDZ
    laplace_nquad = 10
    ax = 0.53   # B2PLYP, the standard OO-DH (pycmf.OBDH defaults to 0.5, 0.4)
    ac = 0.27
    _keys = UOBMP2._keys | _OBDHMixin._obdh_keys | {'e_pt2', 'e_dh'}

    _fno_own = True

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None):
        status.experimental('OO-DH')
        UOBMP2.__init__(self, mf, frozen, mo_coeff, mo_occ)

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('')
        log.info('******** %s ********', self.__class__)
        xc, ac = self._functional()
        log.info('XC functional = %s', xc)
        log.info('weight of the second-order energy a_c = %g', ac)
        log.info('c_os = %g  c_ss = %g', self.c_os, self.c_ss)
        log.info('occupation = %s', self.occupation)
        log.info('conv_tol = %g  conv_tol_grad = %s', self.conv_tol, self.conv_tol_grad)
        log.info('max_cycle = %d', self.max_cycle)
        if self.solver == 'gdm':
            log.info('solver = GDM, trust = %g, history = %d', self.gdm_trust, self.gdm_history)
        else:
            log.info('DIIS = %s, space = %d', self.diis, self.diis_space)
        log.info('integrals = %s', 'density fitting' if self.with_df is not None else 'exact')
        if self.laplace:
            log.info('Laplace-transformed denominators, %d points', self.laplace_nquad)
        return self

    def check_sanity(self):
        if self.level_shift:
            raise NotImplementedError('level_shift is not defined for OO-DH: the '
                                      'energy would no longer be the double-hybrid one.')
        return super().check_sanity()

    def ks_terms(self, mo_coeff, nocc):
        '''Kohn-Sham density, Fock matrix (AO) and energy of the determinant.'''
        ks = self.get_ks()
        dm = numpy.array(self._make_dm(mo_coeff, nocc))
        h1e = ks.get_hcore()
        vxc = ks.get_veff(self.mol, dm)
        e_ks = ks.energy_elec(dm, h1e, vxc)[0] + ks.energy_nuc()
        return dm, h1e + vxc, e_ks

    def build(self, mo_energy, mo_coeff, nocc):
        '''Energy and orbital gradient for a set of orbitals (``mo_energy`` is
        not used: the amplitudes take the semicanonical Kohn-Sham energies).'''
        if self.level_shift:
            raise NotImplementedError('level_shift is not defined for OO-DH.')
        if self._uses_w():
            raise NotImplementedError('c_w is not available for OO-DH.')
        ks = self.get_ks()
        ac = self._functional()[1]
        s1e = ks.get_ovlp()
        dm, fock_ks, e_ks = self.ks_terms(mo_coeff, nocc)

        ncore = self._ncore(nocc)
        fno = self._fno_on()
        if fno and self.laplace:
            raise NotImplementedError(
                'frozen natural virtuals are not available with laplace=True: the '
                'natural orbitals would cost as much as the full Laplace Lagrangian.')
        fock_mo, rot, e_sc, c_sc = [], [], [], []
        for c, f, n, nc in zip(mo_coeff, fock_ks, nocc, ncore):
            fm = c.T.dot(f).dot(c)
            # core, active occupied and virtual blocks are semicanonical
            # separately: the core-active block of the Fock matrix vanishes
            # only at convergence (it is the constraint that defines the core)
            e, u = _semicanonical_blocks(fm, sorted({0, nc, n, fm.shape[0]}))
            fock_mo.append(fm)
            rot.append(u)
            e_sc.append(e)
            c_sc.append(c.dot(u))

        ints = _Blocks(self, [(c[:, :n], c[:, n:]) for c, n in zip(c_sc, nocc)])
        nva = None
        e_fno = 0.
        if fno:
            dvir, e2_full = _fno_density(ints, e_sc, nocc, ncore, self.c_os, self.c_ss)
            spaces = [(numpy.zeros(0, dtype=int),) + active.natural_orbitals(d)
                      for d in dvir]
            nva = self._fno_count(spaces)
            for s_, (n, (_, _, vec)) in enumerate(zip(nocc, spaces)):
                r, ev = active.no_rotation(e_sc[s_][n:], [], vec, nva[s_])
                u = rot[s_].copy()
                u[:, n:] = u[:, n:].dot(r)
                rot[s_] = u
                e_sc[s_] = numpy.concatenate((e_sc[s_][:n], ev))
                c_sc[s_] = mo_coeff[s_].dot(u)
            ints = _Blocks(self, [(c[:, :n], c[:, n:]) for c, n in zip(c_sc, nocc)])
        extra = {}
        if self.laplace:
            self._check_laplace()
            e_ss, e_os, gamma, w = laplace.os_lagrangian(
                ints._b, e_sc, nocc, self.c_os, self.laplace_nquad,
                logger.new_logger(self), self._laplace_quad, ncore=ncore, extra=extra)
        else:
            e_ss, e_os, gamma, w = mp2_lagrangian(ints, e_sc, nocc, self.c_os, self.c_ss,
                                                  ncore, nva, extra)
        e_pt2 = self.c_ss * e_ss + self.c_os * e_os
        if fno and self.fno_correct:
            e_fno = e2_full - e_pt2

        # gamma over all occupied and virtual orbitals of each spin; with a
        # frozen core the core-active block holds the multiplier z of the
        # constraint F_cj = 0 (z-vector): the orbital gradient is then that of
        # the frozen-core energy, whose core is defined by F_cj = 0
        f_sc = [u.T.dot(fm).dot(u) for u, fm in zip(rot, fock_mo)]
        gfull = []
        for s_, (n, nc) in enumerate(zip(nocc, ncore)):
            nv = f_sc[s_].shape[0] - n
            go, gv = gamma[s_]
            goo = numpy.zeros((n, n))
            goo[nc:, nc:] = go
            gvv = numpy.zeros((nv, nv))
            gvv[:gv.shape[0], :gv.shape[0]] = gv
            if nc:
                f = f_sc[s_]
                # dE/dk_cj = gcore + 2 (f gamma - gamma f)_cj ;  + 2 (f_cc - f_jj) z_cj
                g = extra['gcore'][s_] + 2 * f[:nc, nc:n].dot(go)
                ed = numpy.diag(f)
                z = g / (2 * (ed[nc:n][None, :] - ed[:nc, None]))
                goo[:nc, nc:] = z
                goo[nc:, :nc] = z.T
            gfull.append((goo, gvv))
        gamma = gfull

        # response of the Kohn-Sham Fock matrix to gamma
        gam_ao = numpy.array([c[:, :n].dot(go).dot(c[:, :n].T) + c[:, n:].dot(gv).dot(c[:, n:].T)
                              for c, n, (go, gv) in zip(c_sc, nocc, gamma)])
        mo_occ = [numpy.where(numpy.arange(c.shape[1]) < n, 1., 0.) for c, n in zip(c_sc, nocc)]
        vresp = ks.gen_response(mo_coeff=numpy.array(c_sc), mo_occ=numpy.array(mo_occ), hermi=1)
        r_ao = vresp(gam_ao)

        v, rdm_o, rdm_v = [], [], []
        for s, (c, u, n) in enumerate(zip(c_sc, rot, nocc)):
            f_vo = f_sc[s][n:, :n]
            go, gv = gamma[s]
            grad = w[s] + 2 * (f_vo.dot(go) - gv.dot(f_vo)) + 2 * c[:, n:].T.dot(r_ao[s]).dot(c[:, :n])
            v_sc = numpy.zeros_like(f_sc[s])
            v_sc[n:, :n] = .5 * grad
            v_sc[:n, n:] = .5 * grad.T
            v.append(u.dot(v_sc).dot(u.T))
            uo, uv = u[:n, :n], u[n:, n:]
            # relaxed second-order density correction in the basis of mo_coeff,
            # in the convention of properties.rdm (occupied block subtracted)
            rdm_o.append(-ac * uo.dot(go).dot(uo.T))
            rdm_v.append(ac * uv.dot(gv).dot(uv.T))

        im = Intermediates()
        im.e_ref = e_ks
        im.e_pt2 = e_pt2 + e_fno
        im.e_fno = ac * e_fno
        im.e_corr = ac * (e_pt2 + e_fno)
        im.e_tot = e_ks + ac * (e_pt2 + e_fno)
        im.e_hf = None
        im.dm_chan = list(dm)
        im.fock_ao, im.fock_mo = [], []
        for s, c in enumerate(mo_coeff):
            sc = s1e.dot(c)
            im.fock_ao.append(fock_ks[s] + ac * sc.dot(v[s]).dot(sc.T))
            im.fock_mo.append(fock_mo[s] + ac * v[s])
        im.fock_hf = None
        im.v = v
        im.c0 = None
        im.rdm = (rdm_o, rdm_v)
        im.blocks = None
        im.nocc = list(nocc)
        return im

    def kernel(self):
        if self.solver == 'gdm' and (self.frozen or self._fno_on()):
            raise NotImplementedError("solver='gdm' is not available with a frozen core or "
                                      'frozen natural virtuals for OO-DH.')
        self._fno_nva = None
        mo_energy, mo_coeff, nocc = self._init_orbitals()
        im0 = self.build(mo_energy, mo_coeff, nocc)
        self.e_dh = im0.e_tot
        logger.info(self, 'non-optimized double hybrid on the starting orbitals: E = %.12g',
                    self.e_dh)
        e = UOBMP2.kernel(self)
        self.e_pt2 = self._last.e_pt2
        self._last.blocks = None
        return e

    def get_intermediates(self, with_amplitudes=False):
        if with_amplitudes:
            raise NotImplementedError('OO-DH does not store OBMP2 amplitude blocks.')
        return UOBMP2.get_intermediates(self)

    def make_rdm1(self, ao_repr=True, correlated=False):
        '''Density of the determinant, or with ``correlated=True`` the relaxed
        double-hybrid density D + a_c gamma (exact first derivative of the
        energy with respect to a one-electron perturbation, since the
        orbitals are optimized).'''
        return UOBMP2.make_rdm1(self, ao_repr, correlated)

    def spin_square(self, correlated=False):
        if correlated:
            raise NotImplementedError('correlated <S^2> is not available for OO-DH.')
        return UOBMP2.spin_square(self, False)

    def hfcc(self, atoms=None, correlated=False):
        if correlated:
            raise NotImplementedError('correlated hyperfine couplings are not available for OO-DH.')
        return UOBMP2.hfcc(self, atoms, False)


def OODH(mf, ax=None, ac=None, mo_coeff=None, mo_occ=None, xc=None, **kwargs):
    '''Orbital-optimized double hybrid.

    ``mf`` (HF or KS, restricted or unrestricted) gives the starting
    orbitals; the calculation is always unrestricted.  If ``mf`` is a
    :class:`pyscf.gto.Mole`, the Kohn-Sham equations of the hybrid part of
    the functional are solved first, so that ``e_dh`` is the usual
    (non-optimized) double-hybrid energy.  The functional is chosen as for
    :func:`pycmf.OBDH`; the default is B2PLYP.
    '''
    mol = mf if isinstance(mf, gto.MoleBase) else None
    if mol is not None:
        mf = dft.UKS(mol)
    elif not isinstance(mf, scf.uhf.UHF):
        mf = mf.to_uhf()
    mp = UOODH(mf, None, mo_coeff, mo_occ)
    if xc is not None:
        if double_hybrid(xc) is not None:
            mp.set_functional(xc)
        else:
            if ax is not None:
                raise ValueError('ax has no meaning together with a functional string; '
                                 'put the fraction of HF exchange in the string.')
            mp.xc = xc
    if ax is not None:
        mp.ax = ax
    if ac is not None:
        mp.ac = ac
    mp.set(**kwargs)
    if mol is not None:
        ks = mp.get_ks()
        ks.conv_tol = min(ks.conv_tol, mp.conv_tol * .1)
        ks.kernel()
        if not ks.converged:
            logger.warn(mp, 'Kohn-Sham calculation of the hybrid part not converged.')
        mp._scf = ks
        mp.mo_coeff, mp.mo_occ = ks.mo_coeff, ks.mo_occ
        mp.e_hf = None
    return mp
