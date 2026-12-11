'''
OO-OBDF-VQE: orbital-optimised one-body downfolding with a VQE active solver.

Energy (see the derivation note oo_obdf_vqe_derivation.pdf):

    E(kappa, theta) = <psi(theta)| H_act(kappa) |psi(theta)>
                    = E_CAS[h + v_ext](kappa, theta) + dc0(kappa)

* theta : UCCSD-VQE on the OBDF active Hamiltonian (statevector).
* kappa : orbital rotations between core, active and external spaces.
  Because VQE is variational in theta, dE/dkappa needs only the active 1- and
  2-RDM of the VQE state:

    dE/dkappa_xy = 2 (F_xy - F_yx) + R_xy,
    F_xy = sum_r h'_xr D_yr + sum_qrs (xq|rs) G_yqrs,   h' = h + v_ext.

Two levels:
  level='full'   : R from finite differences of the (classical) dressing
                   energy E_dr = dc0 + tr(v_ext D) at fixed RDMs; minimises E.
  level='frozen' : R = 0 inside; v_ext is rebuilt in an outer loop
                   (reduces to the OBMP2 condition Fbar_ai = 0 for an empty
                   active space, to CASSCF/OO-VQE without external space).

Orbital steps: quasi-Newton (BFGS) in the tangent space at the current
orbitals, with backtracking on the energy and a trust radius.
'''

import numpy
from pyscf import lib
from pyscf.lib import logger

import obdf_vqe_scf as _vqe      # UCCSD, qubit_hamiltonian, rdm12, _annihilators
import oo_obdf as _oo            # dressing, mo_integrals, full_rdms, orbital_gradient


def spin_summed_rdms(g, G, ncas):
    '''Spin-orbital RDMs (2p = alpha) -> spin-summed pyscf RDMs:
    dm1[p,q] = sum_s <p_s+ q_s>,  dm2[p,q,r,s] = sum_{st} <p_s+ r_t+ s_t q_s>.'''
    dm1 = numpy.zeros((ncas, ncas))
    dm2 = numpy.zeros((ncas,) * 4)
    for s in range(2):
        dm1 += g[s::2, s::2].real
        for t in range(2):
            # G[P,R,S,Q] = <P+ R+ S Q>  ->  dm2[p,q,r,s] = G[p_s, r_t, s_t, q_s]
            dm2 += G[s::2, t::2, t::2, s::2].real.transpose(0, 3, 1, 2)
    return dm1, dm2


class OOOBDFVQE(lib.StreamObject):

    def __init__(self, mf, ncas, nelecas, bch_order=2, level='full'):
        self.mf = mf
        self.mol = mf.mol
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.ncas = ncas
        self.nelecas = (nelecas // 2, nelecas // 2) if isinstance(nelecas, int) else tuple(nelecas)
        self.nocc = int(numpy.count_nonzero(mf.mo_occ > 0))
        self.ncore = self.nocc - self.nelecas[0]
        self.bch_order = bch_order
        self.level = level
        self.dressing = True          # False: plain OO-VQE (CASSCF-like), for testing
        self.prerelax = True          # level 'full': run the frozen level first
        self.max_cycle = 100
        self.max_outer = 40           # frozen level: dressing updates
        self.conv_tol = 1e-8
        self.conv_tol_grad = 1e-5
        self.max_step = 0.2
        self.fd_step = 1e-5
        self._ansatz = _vqe.UCCSD(ncas, self.nelecas, singles=True)
        self._ann = _vqe._annihilators(2 * ncas)
        self._theta = None
        self.history = []

    # ------------------------------------------------------------ pieces
    def _pairs(self, nmo):
        return _oo.nonredundant(self.ncore, self.ncas, nmo)

    def _dressing(self, C):
        nmo = C.shape[1]
        if not self.dressing:
            return numpy.zeros((nmo, nmo)), 0.
        eps = _oo.hf_orbital_energies(self.mf, C, self.nocc)
        return _oo.dressing(self.mf, C, eps, self.ncore, self.ncas, self.bch_order)

    def _solve_active(self, h, eri, vmo, dc0):
        '''VQE on the dressed active Hamiltonian; returns E, D, G (full MO space).'''
        c, a = slice(0, self.ncore), slice(self.ncore, self.ncore + self.ncas)
        hd = h + vmo
        J = numpy.einsum('pqii->pq', eri[:, :, c, c])
        K = numpy.einsum('piiq->pq', eri[:, c, c, :])
        fcore = hd + 2 * J - K
        ecore = self.mf.energy_nuc() + numpy.trace(hd[c, c] + fcore[c, c]) + dc0
        H = _vqe.qubit_hamiltonian(fcore[a, a], eri[a, a, a, a])
        e_cas, psi, self._theta = self._ansatz.kernel(H, self._theta, gtol=1e-9)
        g, G = _vqe.rdm12(psi, self._ann)
        dm1, dm2 = spin_summed_rdms(g, G, self.ncas)
        D, Gm = _oo.full_rdms(dm1, dm2, self.ncore, self.ncas, h.shape[0])
        return e_cas + ecore, D, Gm

    def _dressing_energy(self, C, D):
        v, dc0 = self._dressing(C)
        return dc0 + numpy.einsum('pq,pq', v, D)

    def _evaluate(self, C, frozen=None):
        '''Energy and non-redundant gradient at orbitals C.
        frozen = (V_AO, dc0): fixed dressing (inner problem of level 'frozen').'''
        h, eri = _oo.mo_integrals(self.mf, C)
        if frozen is None:
            vmo, dc0 = self._dressing(C)
        else:
            vmo, dc0 = C.T.dot(frozen[0]).dot(C), frozen[1]
        e, D, G = self._solve_active(h, eri, vmo, dc0)
        pairs = self._pairs(C.shape[1])
        if frozen is not None or not self.dressing:
            gfull = _oo.orbital_gradient(h + vmo, eri, D, G)
            return e, numpy.array([gfull[x, y] for x, y in pairs])
        # full: CAS part with bare h (analytic) + d E_dr / d kappa at fixed RDMs (FD)
        gcas = _oo.orbital_gradient(h, eri, D, G)
        grad = numpy.empty(len(pairs))
        nmo = C.shape[1]
        for k, (x, y) in enumerate(pairs):
            kap = numpy.zeros((nmo, nmo))
            kap[x, y], kap[y, x] = self.fd_step, -self.fd_step
            ep = self._dressing_energy(_oo.rotate(C, kap), D)
            em = self._dressing_energy(_oo.rotate(C, -kap), D)
            grad[k] = gcas[x, y] + (ep - em) / (2 * self.fd_step)
        return e, grad

    # ------------------------------------------------------------ optimiser
    def _minimize(self, C, frozen=None, log=None):
        '''Quasi-Newton in the tangent space, recentred at every step.'''
        nmo = C.shape[1]
        pairs = self._pairs(nmo)

        def kappa_of(x):
            k = numpy.zeros((nmo, nmo))
            for val, (p, q) in zip(x, pairs):
                k[p, q], k[q, p] = val, -val
            return k

        e, g = self._evaluate(C, frozen)
        Hinv = numpy.eye(len(pairs)) * 0.5
        conv = False
        for it in range(self.max_cycle):
            gnorm = numpy.linalg.norm(g)
            self.history.append((e, gnorm))
            if log:
                log.info('  OO step %3d  E = %.12f  |g| = %.3e', it, e, gnorm)
            if gnorm < self.conv_tol_grad:
                conv = True
                break
            step = -Hinv.dot(g)
            sn = numpy.linalg.norm(step)
            if sn > self.max_step:
                step *= self.max_step / sn
            alpha, theta_save = 1., self._theta
            while True:                        # backtracking on the energy
                C_new = _oo.rotate(C, kappa_of(alpha * step))
                e_new, g_new = self._evaluate(C_new, frozen)
                if e_new <= e + 1e-4 * alpha * g.dot(step) or alpha < 1e-3:
                    break
                alpha *= .5
                self._theta = theta_save
            s, y = alpha * step, g_new - g
            sy = s.dot(y)
            if sy > 1e-12:                     # BFGS update of the inverse Hessian
                rho = 1. / sy
                I = numpy.eye(len(s))
                Hinv = (I - rho * numpy.outer(s, y)).dot(Hinv).dot(I - rho * numpy.outer(y, s)) \
                    + rho * numpy.outer(s, s)
            de = e_new - e
            C, e, g = C_new, e_new, g_new
            if abs(de) < self.conv_tol and numpy.linalg.norm(g) < 10 * self.conv_tol_grad:
                conv = True
                self.history.append((e, numpy.linalg.norm(g)))
                break
        return e, C, conv

    def kernel(self, mo_coeff=None):
        log = logger.new_logger(self)
        if mo_coeff is None:
            import pycmf
            mp = pycmf.OBMP2(self.mf)
            mp.bch_order = self.bch_order
            mp.verbose = 0
            mp.kernel()
            mo_coeff = numpy.asarray(mp.mo_coeff)
        C = numpy.asarray(mo_coeff).copy()
        self.history = []
        if not self.dressing:
            self.e_tot, self.mo_coeff, self.converged = self._minimize(C, None, log)
            return self.e_tot
        if self.level == 'frozen':
            self.e_tot, self.mo_coeff, self.converged = self._frozen(C, log)
            return self.e_tot
        # level 'full'.  E has several local minima (e.g. LiH CAS(2,2): from the
        # OBMP2 orbitals the minimiser stops 5 mHa above the minimum reached from
        # the frozen-dressing orbitals), so by default the frozen level is run
        # first to enter the right basin.
        if self.prerelax:
            _, C, _ = self._frozen(C, log)
        self.e_tot, self.mo_coeff, self.converged = self._minimize(C, None, log)
        return self.e_tot

    def _frozen(self, C, log):
        '''Frozen-dressing level: outer loop over v_ext, inner OO at fixed dressing.'''
        s1e = self.mf.get_ovlp()
        e_old = None
        for outer in range(self.max_outer):
            vmo, dc0 = self._dressing(C)
            SC = s1e.dot(C)
            V_AO = SC.dot(vmo).dot(SC.T)
            _, C, _ = self._minimize(C, (V_AO, dc0), log)
            h, eri = _oo.mo_integrals(self.mf, C)
            vmo, dc0 = self._dressing(C)
            e, _, _ = self._solve_active(h, eri, vmo, dc0)
            log.info('outer %d  E = %.12f', outer, e)
            if e_old is not None and abs(e - e_old) < self.conv_tol:
                return e, C, True
            e_old = e
        return e, C, False
