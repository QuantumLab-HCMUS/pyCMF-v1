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
Spin-pure state-specific excited states with restricted open-shell orbitals
(experimental).

ESROOBMP2 / ESROOBDH
    High-spin RO-OBMP2 (RO-OBDH) for an arbitrary, possibly non-Aufbau,
    configuration [closed | open | virtual]: the equations of
    :class:`pycmf.mol.roobmp2.ROOBMP2`, with the occupation chosen after each
    diagonalization by maximum overlap with the closed and open spaces of the
    initial configuration (IMOM).  Triplets (one open pair) and closed-shell
    doubly excited configurations (``freeze_pairs``).

ROSSOBMP2 / ROSSOBDH
    Open-shell singlet [closed]^2 p^1 q^1 with one set of spatial orbitals
    (ROKS sum rule): E_S = 2 E_M - E_T, M the mixed determinant
    |.. p_alpha q_beta| and T the triplet |.. p_alpha q_alpha|, both evaluated
    with UOBMP2 (UOBDH) on the common orbitals.  The alpha-beta amplitude
    (p_a, q_b) -> (q_a, p_b) that leads to the spin partner of M is internal
    to the two-determinant reference and is excluded.

RO-OBDF  (build_roobdf, build_ross_obdf, solve_cas, pick_root)
    Spin-free active-space Hamiltonians from the converged RO solutions: the
    one-body external potential is spin averaged (vbar), so the active-space
    Hamiltonian commutes with S^2; a constant restores the energy of the
    unaveraged dressing on the reference determinant.  For a closed-shell
    reference RO-OBDF equals OBDF.

es_correction / ross_correction
    Second-order spin-polarization (core -> virtual triplet singles) missing
    in common-orbital solutions.

Unrestricted counterparts (uobdf_state, triplet_starts, bs_pair_overlap,
yamaguchi)
    U-OBDF on a converged state-specific UOBMP2 (UOBDH) solution, the two
    starts of the M_S = 1 triplet (RHF and broken-symmetry orbitals) with the
    overlap test that identifies the triplet of the same hole/particle pair,
    and the Yamaguchi spin projection of a broken-symmetry singlet.

Excitation energies are differences of total energies with the ground state
of the same model (OBMP2/OBDH and OBDF on the closed-shell RHF).
'''

import numpy
import scipy.linalg
from pyscf import ao2mo, fci, lib, scf
from pyscf.lib import logger
from pyscf.scf import rohf as pyscf_rohf

from pycmf.core import amplitudes, status
from pycmf.mol import bch
from pycmf.mol.obdh import _OBDHMixin, _configure
from pycmf.mol.obmp2 import UOBMP2
from pycmf.mol.roobmp2 import ROOBMP2


# --------------------------------------------------------------------------
# high-spin RO for a given configuration
# --------------------------------------------------------------------------
def configuration(mf_gs, holes=(), particles=()):
    '''Occupations (2/1/0) of a high-spin configuration made from the
    closed-shell ground state ``mf_gs``: one electron is moved from each hole
    to each particle (orbital numbering of ``mf_gs``).  ``holes=[i, i]``,
    ``particles=[a, a]`` gives the closed-shell double excitation i^2 -> a^2.'''
    occ = numpy.array(mf_gs.mo_occ, dtype=float)
    for i in holes:
        occ[i] -= 1
    for a in particles:
        occ[a] += 1
    if occ.min() < 0 or occ.max() > 2:
        raise ValueError('Invalid configuration: occupations %s' % occ)
    return occ


def _imom_order(p_closed, p_open, ncore, nopen):
    '''closed = the ncore orbitals with the largest projection on the initial
    closed space; open = the nopen of the rest with the largest projection on
    the initial open space; the rest virtual.'''
    nmo = p_closed.size
    closed = numpy.argsort(-p_closed, kind='stable')[:ncore]
    rest = numpy.setdiff1d(numpy.arange(nmo), closed)
    opn = rest[numpy.argsort(-p_open[rest], kind='stable')[:nopen]]
    vir = numpy.setdiff1d(rest, opn)
    return closed, opn, vir


def es_kernel(mp, verbose=None):
    '''Roothaan iterations of RO-OBMP2 with IMOM occupations.'''
    log = logger.new_logger(mp, verbose)
    mf = mp._rohf
    mo_occ = numpy.asarray(mp.mo_occ)
    ncore = int(numpy.count_nonzero(mo_occ == 2))
    nopen = int(numpy.count_nonzero(mo_occ == 1))
    nocc = [ncore + nopen, ncore]
    # freeze_pairs = [(open or particle orbital, virtual orbital)] in the numbering of
    # mp.mo_coeff: the rotation is frozen (orthogonality to a lower state of the same
    # symmetry); the virtual is followed by overlap.  Frozen virtuals are placed first.
    fpairs = list(mp.freeze_pairs or [])
    fvir = [y for _, y in fpairs]
    zeros = [k for k in numpy.where(mo_occ == 0)[0] if k not in fvir]
    idx = numpy.hstack([numpy.where(mo_occ == 2)[0], numpy.where(mo_occ == 1)[0],
                        fvir, zeros]).astype(int)
    pos = {int(k): n for n, k in enumerate(idx)}
    fpos = [(pos[x], pos[y]) for x, y in fpairs]
    coeff = numpy.array(mp.mo_coeff)[:, idx]
    nmo = coeff.shape[1]
    s1e = mf.get_ovlp()

    # starting denominators: diagonals of the RO(HF) spin Fock matrices
    mo = numpy.asarray(mp.mo_coeff)
    dm = mf.make_rdm1(mo, mo_occ)
    focka, fockb = mf.get_hcore() + mf.get_veff(mp.mol, dm)
    e_a = numpy.einsum('pi,pi->i', coeff, focka.dot(coeff))
    e_b = numpy.einsum('pi,pi->i', coeff, fockb.dot(coeff))

    occ_a = numpy.where(numpy.arange(nmo) < nocc[0], 1., 0.)
    occ_b = numpy.where(numpy.arange(nmo) < nocc[1], 1., 0.)
    c, o, v = slice(0, ncore), slice(ncore, nocc[0]), slice(nocc[0], nmo)
    conv_tol_grad = mp.conv_tol_grad or numpy.sqrt(mp.conv_tol)
    adiis = None
    if mp.diis:
        adiis = lib.diis.DIIS()
        adiis.space = mp.diis_space
        adiis.verbose = log.verbose
        adiis.stdout = mp.stdout
    coeff0 = coeff.copy()
    c0_closed, c0_open = coeff0[:, c], coeff0[:, o]
    mask = numpy.zeros((nmo, nmo), dtype=bool)
    for x, y in ((c, o), (c, v), (o, v)):
        mask[x, y] = True

    converged = False
    e_tot = 0.
    for cycle in range(mp.max_cycle):
        im = mp.build([e_a, e_b], [coeff, coeff], nocc)
        e_last, e_tot = e_tot, im.e_tot
        fa, fb = im.fock_mo
        f_eff = pyscf_rohf.get_roothaan_fock(
            (fa, fb), (numpy.diag(occ_a), numpy.diag(occ_b)), numpy.eye(nmo))
        for x, y in fpos:
            f_eff[x, y] = f_eff[y, x] = 0.
        norm_g = numpy.sqrt(sum(numpy.linalg.norm(f_eff[x, y])**2
                                for x, y in ((c, o), (c, v), (o, v))))
        norm_e = max(abs(numpy.diag(fa) - e_a).max(), abs(numpy.diag(fb) - e_b).max())
        log.info('ES cycle= %d E= %.15g  dE= %4.3g  |g|= %4.3g  |d eps|= %4.3g',
                 cycle + 1, e_tot, e_tot - e_last, norm_g, norm_e)
        if (cycle > 0 and abs(e_tot - e_last) < mp.conv_tol and norm_g < conv_tol_grad
                and norm_e < mp.conv_tol_denom):
            converged = True
            break
        if cycle == mp.max_cycle - 1:
            break
        if adiis is not None and cycle >= mp.diis_start_cycle:
            w = coeff0.T.dot(s1e).dot(coeff)
            err = numpy.where(mask, f_eff, 0.)
            err = w.dot(err - err.T).dot(w.T)
            f0 = adiis.update(w.dot(f_eff).dot(w.T), xerr=err)
            f_eff = w.T.dot(f0).dot(w)
        e_eff, u = scipy.linalg.eigh(f_eff)
        cnew = coeff.dot(u)
        p_cl = (c0_closed.T.dot(s1e).dot(cnew)**2).sum(0)
        p_op = (c0_open.T.dot(s1e).dot(cnew)**2).sum(0)
        cl, op, vi = _imom_order(p_cl, p_op, ncore, nopen)
        fz = []
        for _, y in fpos:               # follow each frozen virtual by overlap
            pv = (coeff0[:, y].dot(s1e).dot(cnew[:, vi]))**2
            fz.append(vi[numpy.argmax(pv)])
            vi = vi[vi != fz[-1]]
        if fpos and nopen:              # open orbitals keep their initial order
            po = (c0_open.T.dot(s1e).dot(cnew[:, op]))**2
            op = op[numpy.argsort(po.argmax(0), kind='stable')]
        if not fpos:                    # inside each block: by effective-Fock energy
            order = numpy.hstack([b[numpy.argsort(e_eff[b], kind='stable')] for b in (cl, op, vi)])
        else:
            order = numpy.hstack([cl[numpy.argsort(e_eff[cl], kind='stable')], op,
                                  numpy.array(fz, dtype=int),
                                  vi[numpy.argsort(e_eff[vi], kind='stable')]])
        u = u[:, order]
        e_a = numpy.einsum('pi,pi->i', u, fa.dot(u))
        e_b = numpy.einsum('pi,pi->i', u, fb.dot(u))
        coeff = coeff.dot(u)
        mp.min_proj = min(p_cl[cl].min(), p_op[op].min() if nopen else 1.)

    im = mp._fno_finish([e_a, e_b], [coeff, coeff], nocc, im)
    e_tot = im.e_tot
    mo_energy = lib.tag_array(numpy.diag(f_eff).copy(), mo_ea=e_a, mo_eb=e_b)
    return converged, e_tot, mo_energy, coeff, occ_a + occ_b, im


class ESROOBMP2(ROOBMP2):
    '''High-spin RO-OBMP2 for a given, possibly non-Aufbau, configuration
    (experimental).

    Args:
        mf : ROHF object of a molecule whose ``spin`` equals the number of open
            orbitals of the configuration (only its integrals and Fock
            builder are used)
        mo_coeff : starting orbitals (e.g. the canonical RHF orbitals)
        mo_occ : occupations 2/1/0 per orbital, see :func:`configuration`

    Additional attributes:
        freeze_pairs : list of (occupied, virtual) orbital pairs (numbering of
            ``mo_coeff``) whose rotation is frozen, e.g. ``[(a, i)]`` for the
            closed-shell double excitation i^2 -> a^2 (keeps it orthogonal to
            the ground state)
        min_proj : smallest projection of the final closed/open orbitals on
            the initial closed/open spaces (state-following diagnostic)

    With an Aufbau configuration it reproduces ROOBMP2.
    '''
    freeze_pairs = None
    min_proj = None
    _w_ok = True
    _keys = ROOBMP2._keys | {'freeze_pairs', 'min_proj'}

    def __init__(self, mf, mo_coeff, mo_occ, frozen=None):
        nopen = int(numpy.count_nonzero(numpy.asarray(mo_occ) == 1))
        if mf.mol.spin != nopen:
            raise ValueError('mol.spin (%d) must equal the number of open orbitals (%d).'
                             % (mf.mol.spin, nopen))
        ROOBMP2.__init__(self, mf, frozen, mo_coeff, mo_occ)
        status.experimental('ESROOBMP2')

    def kernel(self):
        self._fno_nva = None
        self.dump_flags()
        (self.converged, self.e_tot, self.mo_energy, self.mo_coeff, self.mo_occ,
         im) = es_kernel(self)
        self.e_ref = im.e_ref
        self.e_corr = self.e_tot - self.e_hf
        im.blocks = None
        self._last = im
        self._finalize()
        return self.e_tot


class ESROOBDH(_OBDHMixin, ESROOBMP2):
    '''OBDH version of :class:`ESROOBMP2` (experimental).'''
    _keys = ESROOBMP2._keys | _OBDHMixin._obdh_keys

    def __init__(self, mf, mo_coeff, mo_occ, frozen=None, xc=None, ax=None, ac=None):
        ESROOBMP2.__init__(self, mf, mo_coeff, mo_occ, frozen)
        _configure(self, ax, ac, xc, {})


# --------------------------------------------------------------------------
# restricted open-shell singlet (ROSS)
# --------------------------------------------------------------------------
class UOBMP2Int(UOBMP2):
    '''UOBMP2 evaluator that can drop one alpha-beta doubles amplitude
    ``internal = (i_alpha, a_alpha, j_beta, b_beta)`` (channel numbering).'''
    internal = None
    _w_ok = True
    _keys = UOBMP2._keys | {'internal'}

    def _zero_amplitudes(self):
        return () if self.internal is None else (((0, 1), tuple(self.internal)),)


class UOBDHInt(_OBDHMixin, UOBMP2Int):
    _keys = UOBMP2Int._keys | _OBDHMixin._obdh_keys


_W = {'M': 2., 'T': -1.}


class ROSSOBMP2(lib.StreamObject):
    '''Restricted open-shell singlet OBMP2 (experimental).

    Open-shell singlet hole -> particle of the closed-shell RHF ``mf_gs`` with
    one set of spatial orbitals C = [closed | p | q | virtual]:
    E_S = 2 E_M - E_T (UOBMP2 energies of the mixed and triplet determinants
    on the common orbitals, each with its own diagonal denominators).  The
    orbital equations G_xy = 2 sum_d w_d sum_s (n^s_dx - n^s_dy) F^s_d,xy = 0
    (w = 2, -1) are solved Roothaan-style with DIIS; the blocks are assigned
    by maximum overlap with the initial ones (IMOM).

    Args:
        mf_gs : converged closed-shell RHF
        hole, particle : orbital indices in ``mf_gs``
        conv_tol, conv_tol_grad, conv_tol_denom, max_cycle : convergence
        exclude_internal : drop the internal amplitude of M (default True)
        freeze_pq : keep the p-q rotation frozen (default True; otherwise the
            singlet can collapse to the closed-shell ground state)
        pq_condition : 'frozen' (= freeze_pq=True), 'free' (= freeze_pq=False) or
            'fbar': the p-q rotation fixed by Fbar_pq = 0 (the condition of the
            redundant pairs).  'frozen' only drops the p-q element of each Roothaan
            step, so where symmetry allows p-q mixing the converged mixing depends on
            the start orbitals and E_S is not a smooth function of the geometry;
            'fbar' gives a unique, smooth solution (no collapse) and equals 'frozen'
            where symmetry forbids the mixing.  Use 'fbar' with
            :class:`pycmf.grad.roexcited.ROSSGradients` for geometry optimization.
        freeze_virt : virtual orbitals (RHF numbering) that are the particles
            of lower states of the same symmetry; their rotation with q is
            frozen and they are followed by overlap
        **kwargs : settings of the correlation model (c_os, c_ss, ...)

    Results:
        e_tot (E_S), e_M, e_T, C (orbitals in the order above), p, q, ncore,
        converged
    '''
    _mp_class = UOBMP2Int

    def __init__(self, mf_gs, hole, particle, conv_tol=1e-9, conv_tol_grad=1e-6,
                 conv_tol_denom=1e-6, max_cycle=300, verbose=0, exclude_internal=True,
                 freeze_pq=True, freeze_virt=(), pq_condition=None, **kwargs):
        if not isinstance(mf_gs, scf.hf.RHF) or isinstance(mf_gs, (scf.uhf.UHF, scf.rohf.ROHF)):
            raise TypeError('ROSSOBMP2 needs a closed-shell RHF reference.')
        status.experimental(type(self).__name__)
        self.mol = mf_gs.mol
        self.stdout = mf_gs.mol.stdout
        self.mf_gs = mf_gs
        self.mp = self._make_mp(scf.addons.convert_to_uhf(mf_gs), kwargs)
        self.mp.verbose = 0
        nocc = mf_gs.mol.nelectron // 2
        if not (0 <= hole < nocc <= particle < mf_gs.mo_coeff.shape[1]):
            raise ValueError('hole must be occupied and particle virtual in mf_gs.')
        self.ncore = nocc - 1
        C = mf_gs.mo_coeff
        nmo = C.shape[1]
        closed = [k for k in range(nocc) if k != hole]
        self.freeze_virt = [k for k in freeze_virt if k != particle]
        vir = self.freeze_virt + [k for k in range(nocc, nmo)
                                  if k != particle and k not in self.freeze_virt]
        self.order0 = closed + [hole, particle] + vir
        self.C = C[:, self.order0].copy()
        self.conv_tol, self.conv_tol_grad = conv_tol, conv_tol_grad
        self.conv_tol_denom, self.max_cycle = conv_tol_denom, max_cycle
        self.verbose = verbose
        self.nmo = nmo
        c, p, q = self.ncore, self.ncore, self.ncore + 1
        self.p, self.q = p, q
        n = numpy.zeros((nmo,))
        n[:c] = 1
        a = n.copy()
        a[p] = a[q] = 1
        occ = {'T': (a, n.copy())}
        a = n.copy()
        a[p] = 1
        b = n.copy()
        b[q] = 1
        occ['M'] = (a, b)
        self.occ = occ
        ident = numpy.arange(nmo)
        sw = ident.copy()
        sw[p], sw[q] = q, p
        self.perm = {'T': (ident, ident), 'M': (ident, sw)}
        self.nocc = {'T': [c + 2, c], 'M': [c + 1, c + 1]}
        self.exclude_internal = exclude_internal
        if pq_condition is None:
            pq_condition = 'frozen' if freeze_pq else 'free'
        if pq_condition not in ('frozen', 'fbar', 'free'):
            raise ValueError("pq_condition must be 'frozen', 'fbar' or 'free'")
        self.pq_condition = pq_condition
        self.freeze_pq = pq_condition != 'free'
        self.dets, self.W = 'MT', dict(_W)
        self.converged = False
        self.e_tot = self.e_M = self.e_T = None

    def _make_mp(self, uhf, kwargs):
        return self._mp_class(uhf).set(**kwargs)

    def set_det(self, d):
        c = self.ncore
        self.mp.internal = (c, 0, c, 0) if (d == 'M' and self.exclude_internal) else None
        # stationary (LCCD) amplitudes: each determinant restarts from its own
        cache = self.__dict__.setdefault('_t_cache', {})
        if getattr(self, '_det', None) is not None:
            cache[self._det] = self.mp._t_last
        self.mp._t_last, self._det = cache.get(d), d

    def _hf_fock_diag(self, C):
        hf = self.mp.get_hf()
        out = {}
        for d in self.dets:
            dm = [C @ numpy.diag(o) @ C.T for o in self.occ[d]]
            f = hf.get_hcore() + hf.get_veff(self.mol, numpy.array(dm))
            out[d] = [numpy.einsum('pi,pi->i', C, fs.dot(C)) for fs in f]
        return out

    def evaluate(self, C, eps, with_im=False):
        '''E_S and, per determinant, (energy, correlated spin Fock matrices in
        the common order, intermediates).'''
        res = {}
        for d in self.dets:
            pa, pb = self.perm[d]
            self.set_det(d)
            im = self.mp.build([eps[d][0][pa], eps[d][1][pb]], [C[:, pa], C[:, pb]],
                               self.nocc[d])
            F = []
            for f, pm in zip(im.fock_mo, (pa, pb)):
                Fc = numpy.empty_like(f)
                Fc[numpy.ix_(pm, pm)] = f
                F.append(Fc)
            res[d] = (im.e_tot, F, im if with_im else None)
        return self.energy(res), res

    def energy(self, res):
        return sum(self.W[d] * res[d][0] for d in self.dets)

    def gradient(self, res):
        nmo = self.nmo
        G = numpy.zeros((nmo, nmo))
        N = numpy.zeros((nmo, nmo))
        for d in self.dets:
            for s in range(2):
                n = self.occ[d][s]
                dn = n[:, None] - n[None, :]
                G += 2 * self.W[d] * dn * res[d][1][s]
                N += 2 * abs(self.W[d] * dn)
        for x, y in self.frozen_pairs():
            G[x, y] = G[y, x] = 0.
            N[x, y] = N[y, x] = 0.
        if self.pq_condition == 'fbar':
            p, q = self.p, self.q
            G[p, q] = G[q, p] = self.fbar(res)[p, q]
            N[p, q] = N[q, p] = 1.
        return G, N

    def frozen_pairs(self):
        pairs = [(self.p, self.q)] if self.pq_condition == 'frozen' else []
        return pairs + [(self.q, self.q + 1 + k) for k in range(len(self.freeze_virt))]

    def fbar(self, res):
        '''weighted average Fock matrix (diagonal blocks of the effective Fock)'''
        return sum(self.W[d] * .5 * (res[d][1][0] + res[d][1][1]) for d in self.dets)

    def kernel(self, C0=None):
        '''Solve; ``C0`` (optional) replaces the starting orbitals (same order
        [closed | p | q | virtual], e.g. ``other.C`` of a converged ROSS
        object of another model).'''
        self.mp._fno_nva = None
        log = logger.new_logger(self, self.verbose)
        S = self.mol.intor('int1e_ovlp')
        if C0 is not None:
            self.C = numpy.array(C0, copy=True)
        C = self.C
        eps = self._hf_fock_diag(C)
        nmo, c, p, q = self.nmo, self.ncore, self.p, self.q
        nf = len(self.freeze_virt)
        blocks = ([numpy.arange(c), numpy.array([p]), numpy.array([q])]
                  + [numpy.array([q + 1 + k]) for k in range(nf)] + [numpy.arange(q + 1 + nf, nmo)])
        C0 = C.copy()
        adiis = lib.diis.DIIS()
        adiis.space = 10
        e_last = 0.
        self.converged = False
        for cycle in range(self.max_cycle):
            e_s, res = self.evaluate(C, eps)
            G, N = self.gradient(res)
            nonred = N > 0
            Feff = self.fbar(res)
            Feff = numpy.where(nonred, 0., Feff)
            for x, y in self.frozen_pairs():
                Feff[x, y] = Feff[y, x] = 0.
            off = numpy.zeros_like(G)
            off[nonred] = G[nonred] / N[nonred]
            off = numpy.triu(off)
            off = off + off.T
            Feff = Feff + off
            gnorm = numpy.abs(G[nonred]).max() if nonred.any() else 0.
            dden = max(abs(numpy.diag(res[d][1][s]) - eps[d][s]).max()
                       for d in self.dets for s in range(2))
            log.info('ROSS cycle %d E_S %.12f dE %.2e |G| %.2e |d eps| %.2e',
                     cycle, e_s, e_s - e_last, gnorm, dden)
            if (cycle > 0 and abs(e_s - e_last) < self.conv_tol and gnorm < self.conv_tol_grad
                    and dden < self.conv_tol_denom):
                self.converged = True
                break
            e_last = e_s
            w = C0.T @ S @ C
            err = w @ numpy.where(nonred, off, 0.) @ w.T
            Fd = adiis.update(w @ Feff @ w.T, xerr=err)
            Feff = w.T @ Fd @ w
            e, u = scipy.linalg.eigh(Feff)
            Cn = C @ u
            ov = (C0.T @ S @ Cn) ** 2
            taken = numpy.zeros(nmo, dtype=bool)
            newidx = []
            for b in blocks:
                proj = ov[b].sum(0)
                proj[taken] = -1
                sel = numpy.argsort(-proj)[:len(b)]
                sel = sel[numpy.argsort(e[sel])]
                taken[sel] = True
                newidx.append(sel)
            newidx = numpy.concatenate(newidx)
            u = u[:, newidx]
            C = C @ u
            for d in self.dets:
                eps[d] = [numpy.einsum('pi,pi->i', u, res[d][1][s].dot(u)) for s in range(2)]
        if not self.converged:
            log.warn('ROSS not converged in %d cycles', self.max_cycle)
        self.C, self.eps, self.e_tot = C, eps, e_s
        self.res = res
        self.e_M, self.e_T = res['M'][0], res['T'][0]
        return e_s

    run = lib.StreamObject.run

    @property
    def mo_coeff(self):
        return self.C

    def nuc_grad_method(self):
        '''Analytic nuclear gradient (:class:`pycmf.grad.roexcited.ROSSGradients`,
        experimental; needs ``self.mp.density_fit()``; use ``pq_condition='fbar'``
        unless symmetry forbids p-q mixing).'''
        from pycmf.grad.roexcited import ROSSGradients
        return ROSSGradients(self)

    Gradients = nuc_grad_method


class ROSSOBDH(ROSSOBMP2):
    '''One-body double-hybrid version of :class:`ROSSOBMP2` (experimental).
    ``xc`` (named double hybrid), ``ax``, ``ac`` as in :func:`pycmf.OBDH`;
    other keyword arguments (c_os, c_ss, xc_x, xc_c, ...) are set on the
    UOBDH evaluator.'''
    _mp_class = UOBDHInt

    def __init__(self, mf_gs, hole, particle, xc=None, ax=None, ac=None, **kwargs):
        self._dh = (xc, ax, ac)
        ROSSOBMP2.__init__(self, mf_gs, hole, particle, **kwargs)

    def _make_mp(self, uhf, kwargs):
        xc, ax, ac = self._dh
        return _configure(UOBDHInt(uhf), ax, ac, xc, kwargs)


def ESROOBLCCD(mf, mo_coeff, mo_occ, frozen=None, c_w=1., **kwargs):
    '''High-spin RO-OBLCCD for a given configuration (experimental): the
    stationary-amplitude model of :func:`pycmf.mol.obmp2.OBLCCD` with the
    orbital equations of :class:`ESROOBMP2`.'''
    return ESROOBMP2(mf, mo_coeff, mo_occ, frozen).set(c_w=c_w, amplitudes='lccd', **kwargs)


def ROSSOBLCCD(mf_gs, hole, particle, c_w=1., **kwargs):
    '''Open-shell singlet RO-OBLCCD (experimental): :class:`ROSSOBMP2` with
    stationary (LCCD) amplitudes for the mixed and triplet determinants.  The
    amplitude (p_a, q_b) -> (q_a, p_b) of the mixed determinant, internal to
    the two-determinant reference, is kept at zero; with it the LCCD
    equations of the single mixed determinant are nearly singular.'''
    return ROSSOBMP2(mf_gs, hole, particle, c_w=c_w, amplitudes='lccd', **kwargs)


# --------------------------------------------------------------------------
# RO-OBDF
# --------------------------------------------------------------------------
class ActiveHam:
    '''Spin-free active-space Hamiltonian: e_core, h1, h2 (full 4-index), ncas,
    nelec_act, ref_occ (reference occupations), mo_act (active orbitals).'''


def _vext_full(mp, act):
    mo_energy, mo_coeff, nocc = mp._channels()
    im = mp.build(mo_energy, mo_coeff, nocc)
    occ_act, vir_act = [], []
    for s in range(len(nocc)):
        mask = numpy.zeros(mo_coeff[s].shape[1], dtype=bool)
        mask[act] = True
        occ_act.append(mask[:nocc[s]])
        vir_act.append(mask[nocc[s]:])
    blocks_act = amplitudes.restrict_to_active(im.blocks, occ_act, vir_act)
    v_act, c0_act, _ = bch.correlation_potential(
        mp.ao2mo(), blocks_act, im.fock_hf, nocc, mp.bch_order, weight=mp._occ)
    v_ext = [v - va for v, va in zip(im.v, v_act)]
    return v_ext, im.c0 - c0_act


def _core_and_h2(mp, C, core, act):
    '''Bare one-electron Hamiltonian (with ECP), HF potential of the doubly
    occupied core and (tu|vw) of the active orbitals, from the integrals of
    the OBMP2 object (density fitting when the dressing uses it).'''
    hf = mp.get_hf()
    mol = mp.mol
    h1e = hf.get_hcore()
    dmc = 2 * C[:, core] @ C[:, core].T
    vj, vk = hf.get_jk(mol, dmc)
    vhf = vj - .5 * vk
    Ca = C[:, act]
    n = len(act)
    if mp.with_df is not None:
        h2 = mp.with_df.ao2mo((Ca,) * 4, compact=False).reshape((n,) * 4)
    else:
        eri = getattr(mp._scf, '_eri', None)
        h2 = ao2mo.restore(1, ao2mo.full(mol if eri is None else eri, Ca), n)
    return h1e, dmc, vhf, h2


def build_roobdf(mp, ncas, ncore_cas, shift=True):
    '''RO-OBDF Hamiltonian of a converged OBMP2 (closed shell), ROOBMP2 or
    ESROOBMP2 object.  Orbital order of mp: [closed | open | virtual].  Core =
    the ``ncore_cas`` lowest closed orbitals; active = the remaining closed,
    all open and the lowest virtuals (``ncas`` in total).  ``shift`` adds the
    constant Delta = 1/2 sum_open (v^a_pp - v^b_pp).'''
    mol = mp.mol
    mo_energy, mo_coeff, nocc = mp._channels()
    C = numpy.asarray(mo_coeff[0])
    if len(nocc) == 1:
        nocc = [nocc[0], nocc[0]]
    nclosed, nopen = nocc[1], nocc[0] - nocc[1]
    core = numpy.arange(ncore_cas)
    act = numpy.arange(ncore_cas, ncore_cas + ncas)
    if ncore_cas > nclosed or ncore_cas + ncas < nocc[0]:
        raise ValueError('The active space must contain all open orbitals.')
    v_ext, dc0 = _vext_full(mp, act)
    vbar = sum(v_ext) / len(v_ext) if len(v_ext) == 2 else v_ext[0]
    h1e, dmc, vhf, h2 = _core_and_h2(mp, C, core, act)
    e_core = numpy.einsum('ij,ji->', dmc, h1e + .5 * vhf) + mol.energy_nuc() + dc0
    e_core += 2 * numpy.trace(vbar[numpy.ix_(core, core)])
    opn = numpy.arange(nclosed, nocc[0])
    delta = 0.
    if len(v_ext) == 2 and nopen:
        delta = 0.5 * sum(v_ext[0][p, p] - v_ext[1][p, p] for p in opn)
    H = ActiveHam()
    H.e_core = e_core + (delta if shift else 0.)
    H.delta = delta
    Ca = C[:, act]
    H.h1 = Ca.T @ (h1e + vhf) @ Ca + vbar[numpy.ix_(act, act)]
    H.h2 = h2
    H.ncas = ncas
    H.mo_act = Ca
    occ = numpy.zeros(ncas)
    occ[:nclosed - ncore_cas] = 2
    occ[nclosed - ncore_cas:nocc[0] - ncore_cas] = 1
    H.ref_occ = occ
    H.nelec_act = int(occ.sum())
    return H


def _vext_det(r, d, act):
    pa, pb = r.perm[d]
    nocc = r.nocc[d]
    eps = r.eps[d]
    r.set_det(d)
    im = r.mp.build([eps[0][pa], eps[1][pb]], [r.C[:, pa], r.C[:, pb]], nocc)
    occ_act, vir_act = [], []
    for s, pm in enumerate((pa, pb)):
        mask = numpy.isin(pm, act)
        occ_act.append(mask[:nocc[s]])
        vir_act.append(mask[nocc[s]:])
    blocks_act = amplitudes.restrict_to_active(im.blocks, occ_act, vir_act)
    v_act, c0_act, _ = bch.correlation_potential(
        r.mp.ao2mo(), blocks_act, im.fock_hf, nocc, r.mp.bch_order, weight=r.mp._occ)
    out = []
    for v, va, pm in zip(im.v, v_act, (pa, pb)):
        V = numpy.empty_like(v)
        V[numpy.ix_(pm, pm)] = v - va
        out.append(V)
    return out, im.c0 - c0_act


def build_ross_obdf(r, ncas, ncore_cas):
    '''ROSS-OBDF Hamiltonian of a converged :class:`ROSSOBMP2`: the dressing
    of the singlet vbar_S = 2 vbar_M - vbar_T (each spin averaged, common
    orbitals), constant E_S,core = 2 E_M,core - E_T,core; bare (tu|vw).'''
    mol = r.mol
    C = r.C
    c, p, q = r.ncore, r.p, r.q
    nvir_act = ncas - (c - ncore_cas) - 2
    if nvir_act < 0 or ncore_cas > c:
        raise ValueError('Active space too small for the open pair.')
    core = numpy.arange(ncore_cas)
    act = numpy.concatenate([numpy.arange(ncore_cas, c), [p, q],
                             numpy.arange(q + 1, q + 1 + nvir_act)]).astype(int)
    h1e, dmc, vhf, h2 = _core_and_h2(r.mp, C, core, act)
    e_hf_core = numpy.einsum('ij,ji->', dmc, h1e + .5 * vhf) + mol.energy_nuc()
    Ca = C[:, act]
    fcore = Ca.T @ (h1e + vhf) @ Ca
    e_core, h1 = 0., 0.
    for d in 'MT':
        v, dc0 = _vext_det(r, d, act)
        vbar = .5 * (v[0] + v[1])
        delta = sum(r.occ[d][s][x] * v[s][x, x] for s in range(2) for x in (p, q)) \
            - sum(vbar[x, x] for x in (p, q))
        ec = e_hf_core + dc0 + 2 * numpy.trace(vbar[numpy.ix_(core, core)]) + delta
        e_core += _W[d] * ec
        h1 = h1 + _W[d] * (fcore + vbar[numpy.ix_(act, act)])
    H = ActiveHam()
    H.e_core, H.h1, H.ncas = e_core, h1, ncas
    H.h2 = h2
    H.mo_act = Ca
    occ = numpy.zeros(ncas)
    occ[:c - ncore_cas] = 2
    occ[c - ncore_cas:c - ncore_cas + 2] = 1
    H.ref_occ, H.nelec_act = occ, int(occ.sum())
    return H


def solve_cas(H, ss, nroots=6, ms=0):
    '''Spin-adapted CAS-CI roots of ``H`` with S(S+1) = ``ss`` (0 singlet, 2
    triplet) and M_S = ``ms``.  Returns (total energies, CI vectors, diagonal
    occupations of the active orbitals, nelec).'''
    n = H.nelec_act
    nelec = ((n + 2 * ms) // 2, (n - 2 * ms) // 2)
    cis = fci.addons.fix_spin_(fci.direct_spin1.FCI(), ss=ss, shift=0.5)
    e, c = cis.kernel(H.h1, H.h2, H.ncas, nelec, nroots=nroots, max_cycle=300, tol=1e-10)
    e = numpy.atleast_1d(e)
    c = c if nroots > 1 else [c]
    occ = [numpy.diag(fci.direct_spin1.make_rdm1(x, H.ncas, nelec)) for x in c]
    return e + H.e_core, c, occ, nelec


def pick_root(occs, target):
    '''Index of the root whose occupations are closest to ``target`` (e.g.
    ``H.ref_occ``), and the distance.'''
    d = [numpy.linalg.norm(o - target) for o in occs]
    i = int(numpy.argmin(d))
    return i, d[i]


# --------------------------------------------------------------------------
# second-order spin polarization
# --------------------------------------------------------------------------
def _pt2(f_occ, f_vir, v, groups=None):
    no, nv = v.shape
    og, vg, excl = groups if groups else ([numpy.arange(no)], [numpy.arange(nv)], ())
    e = 0.
    for x, io in enumerate(og):
        if len(io) == 0:
            continue
        eo, uo = scipy.linalg.eigh(f_occ[numpy.ix_(io, io)])
        for y, ia in enumerate(vg):
            if (x, y) in excl or len(ia) == 0:
                continue
            ev, uv = scipy.linalg.eigh(f_vir[numpy.ix_(ia, ia)])
            w = uo.T @ v[numpy.ix_(io, ia)] @ uv
            e -= (w**2 / (ev[None, :] - eo[:, None])).sum()
    return e


def _cas_groups(c, nv, ncore_cas, nva):
    return ([numpy.arange(ncore_cas), numpy.arange(ncore_cas, c)],
            [numpy.arange(nva), numpy.arange(nva, nv)], [(1, 0)])


def es_correction(es, ncore_cas=None, ncas=None):
    '''Spin polarization of a converged high-spin :class:`ESROOBMP2`: RMP2
    singles of the correlated spin Fock matrices (Knowles et al., CPL 186,
    130 (1991)).  With ``ncore_cas``, ``ncas``: only the core -> virtual pairs
    outside the CAS of RO-OBDF (spin-averaged denominators).'''
    occ = numpy.asarray(es.mo_occ)
    c, o = int((occ == 2).sum()), int((occ == 1).sum())
    fa, fb = es._last.fock_mo
    if ncas is None:
        return sum(_pt2(f[:n, :n], f[n:, n:], f[:n, n:]) for f, n in ((fa, c + o), (fb, c)))
    fs = .5 * (fa + fb)
    v = numpy.sqrt(.5) * (fa - fb)[:c, c + o:]
    nva = ncas - (c - ncore_cas) - o
    return _pt2(fs[:c, :c], fs[c + o:, c + o:], v, _cas_groups(c, v.shape[1], ncore_cas, nva))


def ross_correction(r, ncore_cas=None, ncas=None):
    '''Spin polarization of a converged :class:`ROSSOBMP2` singlet:
    V_cv = (sqrt(3)/2) (F^a - F^b)_cv of the mixed determinant, weighted
    average Fock denominators.  With ``ncore_cas``, ``ncas``: only the pairs
    outside the CAS of ROSS-OBDF.'''
    c, q = r.ncore, r.q
    fa, fb = r.res['M'][1]
    fbar = r.fbar(r.res)
    v = numpy.sqrt(.75) * (fa - fb)[:c, q + 1:]
    groups = None
    if ncas is not None:
        groups = _cas_groups(c, v.shape[1], ncore_cas, ncas - (c - ncore_cas) - 2)
    return _pt2(fbar[:c, :c], fbar[q + 1:, q + 1:], v, groups)


# --------------------------------------------------------------------------
# unrestricted counterparts: U-OBDF, triplet starts, Yamaguchi projection
# --------------------------------------------------------------------------
def sort_occupied_first(mp):
    '''Reorder each spin channel of a converged UOBMP2 object to
    [occupied | virtual], each by orbital energy (in place; OBDF takes the
    first nocc orbitals of a channel as occupied).'''
    cs, es, os_ = [numpy.array(x) for x in (mp.mo_coeff, mp.mo_energy, mp.mo_occ)]
    for s in (0, 1):
        o = os_[s] > 0
        p = numpy.r_[numpy.where(o)[0][numpy.argsort(es[s][o])],
                     numpy.where(~o)[0][numpy.argsort(es[s][~o])]]
        cs[s], es[s], os_[s] = cs[s][:, p], es[s][p], os_[s][p]
    mp.mo_coeff, mp.mo_energy, mp.mo_occ = cs, es, os_
    return mp


def uobdf_state(mp, ncas, ncore=None, nroots=6):
    '''U-OBDF energy of a state-specific (non-Aufbau) UOBMP2/UOBDH solution.

    CAS(ncas) of the highest occupied and lowest virtual orbitals of each spin
    channel (``ncore`` core orbitals per channel; default: the average number
    of occupied orbitals minus ncas/2), solved with the unrestricted FCI
    solver for ``nroots`` roots; the root closest to the reference
    occupations is returned as a dict with ``e_tot``, ``dist`` (distance of
    its diagonal spin occupations from the reference), ``s2`` and ``root``.
    ``mp`` is reordered in place (:func:`sort_occupied_first`).'''
    from pycmf.downfold.obdf import OBDF
    sort_occupied_first(mp)
    nocc = [int((o > 0).sum()) for o in mp.mo_occ]
    if ncore is None:
        ncore = (nocc[0] + nocc[1]) // 2 - ncas // 2
    nel = tuple(k - ncore for k in nocc)
    d = OBDF(mp, ncas, nel)
    d.build()
    e, c = fci.direct_uhf.FCI().kernel(d.h1eff, d.h2eff, ncas, nel, nroots=nroots,
                                       max_cycle=300, tol=1e-10)
    e = numpy.atleast_1d(e)
    c = c if nroots > 1 else [c]
    ref = [numpy.r_[numpy.ones(k), numpy.zeros(ncas - k)] for k in nel]
    s1e = mp.mol.intor('int1e_ovlp')
    best = None
    for k, (ek, ck) in enumerate(zip(e, c)):
        da, db = fci.direct_uhf.make_rdm1s(ck, ncas, nel)
        dist = float(numpy.linalg.norm(numpy.diag(da) - ref[0])
                     + numpy.linalg.norm(numpy.diag(db) - ref[1]))
        if best is None or dist < best['dist']:
            s2 = fci.spin_op.spin_square(ck, ncas, nel, mo_coeff=d.mo_coeff, ovlp=s1e)[0]
            best = dict(e_tot=float(ek + d.e_core), dist=dist, s2=float(s2), root=k)
    return best


def yamaguchi(e_bs, s2_bs, e_t, s2_t):
    '''Yamaguchi spin projection of a broken-symmetry singlet:
    E_S = (E_BS <S^2>_T - E_T <S^2>_BS) / (<S^2>_T - <S^2>_BS).'''
    return (e_bs * s2_t - e_t * s2_bs) / (s2_t - s2_bs)


def _particle_channel(mf_bs, s1e, c_particle):
    cb, ob = numpy.asarray(mf_bs.mo_coeff), numpy.asarray(mf_bs.mo_occ)
    return int(numpy.argmax([((cb[s][:, ob[s] > 0].T @ s1e @ c_particle) ** 2).sum()
                             for s in (0, 1)]))


def triplet_starts(mf_gs, mf_bs, hole, particle):
    '''Two starting determinants (mo_coeff, mo_occ) of the M_S = 1 triplet
    hole -> particle (alpha): 'rhf' from the closed-shell orbitals of
    ``mf_gs``, 'bs' from the broken-symmetry (M_S = 0) UHF ``mf_bs`` (its
    particle channel gets the hole back, the other channel loses its orbital
    closest to the hole).  With a diffuse RHF particle (large basis) the
    'rhf' start can end on a diffuse Rydberg-like triplet; the 'bs' start
    follows the relaxed particle of the singlet.'''
    c = mf_gs.mo_coeff
    n = mf_gs.mol.nelectron // 2
    occ = numpy.zeros((2, c.shape[1]))
    occ[:, :n] = 1.
    occ[0, particle] = 1.
    occ[1, hole] = 0.
    s1e = mf_gs.mol.intor('int1e_ovlp')
    cb, ob = numpy.asarray(mf_bs.mo_coeff), numpy.asarray(mf_bs.mo_occ)
    k = _particle_channel(mf_bs, s1e, c[:, particle])
    l = 1 - k
    oa, obb = ob[k].copy(), ob[l].copy()
    v = numpy.where(oa == 0)[0]
    oa[v[numpy.argmax((cb[k][:, v].T @ s1e @ c[:, hole]) ** 2)]] = 1
    o = numpy.where(obb > 0)[0]
    obb[o[numpy.argmax((cb[l][:, o].T @ s1e @ c[:, hole]) ** 2)]] = 0
    return {'rhf': ((c, c), occ), 'bs': ((cb[k], cb[l]), numpy.array([oa, obb]))}


def bs_pair_overlap(mp_t, mf_bs, mf_gs, hole, particle):
    '''(ov_q, ov_p) of a converged M_S = 1 triplet ``mp_t``: projection of the
    broken-symmetry particle orbital on the triplet's alpha occupied space and
    of the broken-symmetry hole orbital on its beta virtual space.  Both close
    to 1: the triplet of the same pair as the singlet.'''
    s1e = mf_gs.mol.intor('int1e_ovlp')
    c = mf_gs.mo_coeff
    cb, ob = numpy.asarray(mf_bs.mo_coeff), numpy.asarray(mf_bs.mo_occ)
    k = _particle_channel(mf_bs, s1e, c[:, particle])
    o, v = numpy.where(ob[k] > 0)[0], numpy.where(ob[k] == 0)[0]
    qb = cb[k][:, o[numpy.argmax((cb[k][:, o].T @ s1e @ c[:, particle]) ** 2)]]
    pb = cb[k][:, v[numpy.argmax((cb[k][:, v].T @ s1e @ c[:, hole]) ** 2)]]
    ct, ot = numpy.asarray(mp_t.mo_coeff), numpy.asarray(mp_t.mo_occ)
    ao, bv = ct[0][:, ot[0] > 0], ct[1][:, ot[1] == 0]
    return float(((ao.T @ s1e @ qb) ** 2).sum()), float(((bv.T @ s1e @ pb) ** 2).sum())
