#!/usr/bin/env python
'''
SC-OBDF, step A (experimental): self-consistency of the OBDF dressing with the
one-body density of the active-space state.

OBMP2 runs once and fixes the core and external orbitals and their orbital
energies.  The loop touches only the active space:

    1. H_act[gamma] = E_core + h1eff[gamma] + bare (tu|vw)
    2. FCI  ->  gamma (spin-free active 1-RDM)
    3. active orbitals -> natural orbitals of gamma, occupations n_t in (0, 2)
    4. rebuild the dressing v_ext, c0_ext with fractional occupations; go to 1

Dressing with fractional occupations.  The OBMP2 amplitudes and the BCH
potential (pycmf.mol.bch, restricted, bch_order=2) are written over the full
orbital range with the occupation weight of the pair excitations

    t[p,q,r,s] = W (pq|rs) / (e_p - e_q + e_r - e_s),
    W = h_p x_q h_r x_s,   h = n/2 (hole), x = 1 - n/2 (particle),

and W = 0 for p = q or r = s (no excitation).  For integer occupations this
is identical to OBMP2: the first cycle on the OBMP2 orbitals reproduces
pycmf.OBDF.  The reference Fock operator is F[D] = h + J[D] - K[D]/2 with
D = 2 P_core + gamma.  Active orbital energies after the first cycle:
diag(F[D] + v_ext) in the natural-orbital basis; core and external orbital
energies stay at their OBMP2 values.

Active/external split ('diff', the OBDF convention):
    v_ext = v[T] - v[T_act],  c0_ext = c0[T] - c0[T_act]
or 'excl': v_ext = v[T - T_act] (no cross terms T_act x T_ext).

The two-electron integrals stay bare (step A).  Dense integrals: small
molecules only.
'''

import numpy
from pyscf import ao2mo, fci, lib
from pyscf.lib import logger


def fock_mo(mf, C, n):
    '''Spin-free mean-field Fock matrix of D = sum_p n_p |p><p| in the basis C.'''
    D = (C * n).dot(C.T)
    return C.T.dot(mf.get_hcore() + mf.get_veff(mf.mol, D)).dot(C)


def amplitudes(eri, eps, n, shift=0., skip=None):
    '''Occupation-weighted first-order amplitudes t[p,q,r,s] (chemists' order);
    entries where ``skip`` is True are not built (zero).'''
    nmo = eps.size
    h = n / 2
    x = 1 - h
    hx = h[:, None] * x[None, :]
    hx[numpy.diag_indices(nmo)] = 0
    W = hx[:, :, None, None] * hx[None, None, :, :]
    e = eps[:, None] - eps[None, :]
    D = e[:, :, None, None] + e[None, None, :, :] - shift
    t = numpy.zeros_like(eri)
    m = W > 1e-14
    if skip is not None:
        m &= ~skip
    if (abs(D[m]) < 1e-8).any():
        raise RuntimeError('zero denominator in a weighted amplitude')
    t[m] = W[m] * eri[m] / D[m]
    return t


def potential(eri, F, t, weight=2.):
    '''pycmf.mol.bch.correlation_potential (restricted, bch_order=2, c_os = c_ss = 1)
    over the full orbital range.  Returns v (symmetric) and c0.'''
    blocks = [(t - t.transpose(0, 3, 2, 1), t), (t, t)]      # (tbar, t): same, opposite spin
    tbar = blocks[0][0] + blocks[1][0]
    # [H, A]_1
    c1 = 2 * lib.einsum('iapl,iakl->pk', eri, tbar)
    c1 -= 2 * lib.einsum('iakp,iakl->pl', eri, tbar)
    c0 = -weight * numpy.dot(eri.ravel(), tbar.ravel())
    c1 += 2 * lib.einsum('iajb,ia->jb', tbar, F)
    # 1/2 [[F, A], A]_1
    y1 = lib.einsum('ia,iajb->jb', F, tbar)
    for tb, _ in blocks:
        c1 += lib.einsum('iajb,jb->ia', tb, y1)
    r_occ = 0
    r_vir = 0
    for tb, tt in blocks:
        fv = lib.einsum('ac,icjd->iajd', F, tb)
        c1 += lib.einsum('iajb,iakb->jk', tt, fv)
        c1 += lib.einsum('iajb,kajb->ik', tt, fv)
        c0 -= weight * numpy.dot(tt.ravel(), fv.ravel())
        fo = lib.einsum('ik,kajb->iajb', F, tb)
        c1 -= lib.einsum('iajb,ialb->jl', tt, fo)
        c1 += lib.einsum('iajb,icjb->ac', tt, fo)
        c0 += weight * numpy.dot(tt.ravel(), fo.ravel())
        fo -= fv
        c1 += lib.einsum('iajb,iajd->bd', tt, fo)
        r_occ = r_occ + lib.einsum('iajb,kajb->ik', tt, tb)
        r_vir = r_vir + lib.einsum('iajb,icjb->ac', tt, tb)
    c1 -= F.dot(r_occ.T)
    c1 -= F.dot(r_vir)
    return (c1 + c1.T) * .5, c0


class SCOBDF(lib.StreamObject):
    '''Active-space self-consistent OBDF (step A: h1 from gamma, bare h2).

    Args:
        mf : RHF object (integrals, mean field)
        C : orbitals ordered core | active | external
        n : starting occupation numbers (0..2)
        eps : starting orbital energies (core and external ones are kept)
        ncore, ncas, nelecas : active-space definition
    '''

    split = 'excl'       # 'excl' (no T_act) or 'diff' (OBDF, integer occupations)
    max_cycle = 100
    conv_tol = 1e-9
    conv_tol_n = 1e-6
    damp = 0.            # gamma_in <- (1 - damp) gamma_out + damp gamma_in

    def __init__(self, mf, C, n, eps, ncore, ncas, nelecas):
        self.mf = mf
        self.mol = mf.mol
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.C = numpy.array(C)
        self.n = numpy.array(n, dtype=float)
        # only the active orbitals carry fractional occupations
        self.n[:ncore] = 2
        self.n[ncore + ncas:] = 0
        self.eps = numpy.array(eps, dtype=float)
        self.ncore, self.ncas, self.nelecas = ncore, ncas, nelecas
        self.history = []

    def _dressing(self, eri, F, n, eps):
        act = slice(self.ncore, self.ncore + self.ncas)
        mask = numpy.zeros(eps.size, dtype=bool)
        mask[act] = True
        allact = (mask[:, None, None, None] & mask[None, :, None, None] &
                  mask[None, None, :, None] & mask[None, None, None, :])
        if self.split == 'diff':
            # T_act with fractional occupations contains (t->u)(u->t) pairs with
            # a zero denominator: 'diff' is defined for integer occupations only
            frac = (n[act] > 1e-10) & (n[act] < 2 - 1e-10)
            if frac.any():
                raise RuntimeError("split='diff' needs integer active occupations")
            t = amplitudes(eri, eps, n)
            v, c0 = potential(eri, F, t)
            va, c0a = potential(eri, F, t * allact)
            return v - va, c0 - c0a
        return potential(eri, F, amplitudes(eri, eps, n, skip=allact))

    def _hamiltonian(self, C, v_ext, c0_ext):
        mf, ncore, ncas = self.mf, self.ncore, self.ncas
        h1e = mf.get_hcore()
        Cc = C[:, :ncore]
        Ca = C[:, ncore:ncore + ncas]
        dmc = 2 * Cc.dot(Cc.T)
        vhf = mf.get_veff(self.mol, dmc)
        e_core = mf.energy_elec(dmc, h1e, vhf)[0] + mf.energy_nuc()
        e_core += c0_ext + 2 * numpy.trace(v_ext[:ncore, :ncore])
        act = slice(ncore, ncore + ncas)
        h1 = Ca.T.dot(h1e + vhf).dot(Ca) + v_ext[act, act]
        h2 = ao2mo.restore(1, ao2mo.full(self.mol, Ca), ncas)
        return e_core, h1, h2

    def kernel(self):
        log = logger.new_logger(self)
        ncore, ncas = self.ncore, self.ncas
        act = slice(ncore, ncore + ncas)
        C, n, eps = self.C.copy(), self.n.copy(), self.eps.copy()
        Ca0 = C[:, act].copy()            # fixed basis for gamma (damping)
        S = self.mol.intor('int1e_ovlp')
        solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(self.mol), ss=0)
        solver.conv_tol = 1e-11
        gamma_in = None
        e_old = None
        ci = None
        for it in range(self.max_cycle):
            eri = ao2mo.restore(1, ao2mo.full(self.mol, C), C.shape[1])
            F = fock_mo(self.mf, C, n)
            v_ext, c0_ext = self._dressing(eri, F, n, eps)
            e_core, h1, h2 = self._hamiltonian(C, v_ext, c0_ext)
            e_cas, ci = solver.kernel(h1, h2, ncas, self.nelecas, ci0=None)
            e_tot = e_cas + e_core
            g = solver.make_rdm1(ci, ncas, self.nelecas)
            # gamma in the fixed basis Ca0
            R = Ca0.T.dot(S).dot(C[:, act])
            g0 = R.dot(g).dot(R.T)
            if gamma_in is not None and self.damp:
                g0 = (1 - self.damp) * g0 + self.damp * gamma_in
            dn = numpy.inf if gamma_in is None else abs(g0 - gamma_in).max()
            self.history.append(e_tot)
            log.info('cycle %d  E = %.12f  dE = %s  |d gamma| = %.2e', it, e_tot,
                     None if e_old is None else e_tot - e_old, dn)
            if e_old is not None and abs(e_tot - e_old) < self.conv_tol and dn < self.conv_tol_n:
                break
            e_old, gamma_in = e_tot, g0
            # natural orbitals of the (damped) gamma; active orbital energies
            occ, U = numpy.linalg.eigh(g0)
            occ, U = occ[::-1], U[:, ::-1]
            Ca_old = C[:, act].copy()
            C[:, act] = Ca0.dot(U)
            n[act] = occ
            Fn = fock_mo(self.mf, C, n)
            # v_ext of this cycle rotated to the new natural orbitals
            Rn = C[:, act].T.dot(S).dot(Ca_old)
            eps[act] = numpy.diag(Fn[act, act] + Rn.dot(v_ext[act, act]).dot(Rn.T))
        else:
            log.warn('SC-OBDF not converged')
        self.e_tot, self.ci, self.n_act = e_tot, ci, n[act].copy()
        self.converged = it < self.max_cycle - 1
        self.ncycle = it + 1
        self.s2 = solver.spin_square(ci, ncas, self.nelecas)[0]
        return e_tot
