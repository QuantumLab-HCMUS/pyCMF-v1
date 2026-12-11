'''
SC-OBDF-VQE: self-consistent orbital-optimised one-body downfolding with a
VQE active-space solver (experimental; follows claude/sc-obdf-vqe-proposal.md).

The OBDF dressing v_ext = v[T] - v[T_act] (OBMP2 BCH potential, full MO
space) is added to the one-electron Hamiltonian and the orbitals are
optimised by CASSCF (pyscf two-step algorithm) with a UCCSD-VQE active solver:

    E = E_CASSCF[h + v_ext] + dc0,      dc0 = c0[T] - c0[T_act]

Variant B1 (frozen): v_ext and dc0 built once at the converged OBMP2 orbitals
    (orbital energies = eigenvalues of the correlated Fock matrix, as in
    pycmf.OBDF), kept fixed as an AO operator.  v_ao = S C v_mo C^T S.
Variant B2 (self-consistent): outer loop; at the CASSCF orbitals of the
    previous step, v_ext and dc0 are rebuilt (single-shot dressing, the
    orbitals are NOT re-optimised by OBMP2), then CASSCF again.

Gauge of B2.  The dressing is built on the determinant that occupies the first
nocc orbitals and uses diagonal orbital energies, so it is not invariant to
rotations inside the core, active and external spaces.  Before every rebuild
the active orbitals are turned into natural orbitals of the active state
(descending occupation) and the core and external orbitals into eigenvectors
of the Fock matrix of that determinant.  Orbital energies: 'hf' (diagonal of
that Fock matrix) or 'fbar' (diagonal of the correlated Fock matrix
F + v, solved to self-consistency at fixed orbitals); at converged OBMP2
orbitals 'fbar' is what pycmf.OBDF uses.
'''

import numpy
from pyscf import ao2mo, fci, lib, mcscf
from pyscf.lib import logger

import pycmf
import obdf_vqe_scf as _vqe      # UCCSD, qubit_hamiltonian, rdm12, _annihilators
import oo_obdf as _oo            # dressing, mo_integrals
from oo_obdf_vqe import spin_summed_rdms


# ------------------------------------------------------------- VQE fcisolver
class VQESolver(lib.StreamObject):
    '''UCCSD-VQE with the part of the pyscf fcisolver interface used by the
    CASCI and two-step CASSCF drivers.  The "CI vector" is the JW statevector.'''

    def __init__(self, ncas, nelecas, singles=True, gtol=1e-9):
        self.ncas = ncas
        self.nelecas = tuple(nelecas)
        self.ansatz = _vqe.UCCSD(ncas, self.nelecas, singles=singles)
        self.ann = _vqe._annihilators(2 * ncas)
        self.gtol = gtol
        self.theta = None          # warm start between calls
        self.nroots = 1
        self.spin = 0
        self.ncalls = 0
        self.converged = True

    def kernel(self, h1, h2, norb, nelec, ci0=None, ecore=0, **kwargs):
        assert norb == self.ncas
        h2 = ao2mo.restore(1, numpy.asarray(h2), norb)
        H = _vqe.qubit_hamiltonian(numpy.asarray(h1), h2, ecore)
        e, psi, self.theta = self.ansatz.kernel(H, self.theta, gtol=self.gtol)
        self.ncalls += 1
        return e, psi

    def make_rdm12(self, psi, norb, nelec, **kwargs):
        g, G = _vqe.rdm12(psi, self.ann)
        return spin_summed_rdms(g, G, norb)

    def make_rdm1(self, psi, norb, nelec, **kwargs):
        return self.make_rdm12(psi, norb, nelec)[0]

    def make_rdm1s(self, psi, norb, nelec, **kwargs):
        g, _ = _vqe.rdm12(psi, self.ann)
        return g[0::2, 0::2].real, g[1::2, 1::2].real

    def spin_square(self, psi, norb, nelec):
        return 0., 1.

    def dump_flags(self, verbose=None):
        pass


def fci_solver(mol):
    return fci.direct_spin1.FCI(mol)


# ------------------------------------------------------------- dressing
def to_ao(mf, C, v_mo):
    '''AO matrix of an MO-basis one-body operator: v_ao = S C v C^T S.'''
    SC = mf.get_ovlp().dot(C)
    return SC.dot(v_mo).dot(SC.T)


def ref_fock_mo(mf, C, nocc):
    dm = 2 * C[:, :nocc].dot(C[:, :nocc].T)
    return C.T.dot(mf.get_fock(dm=dm)).dot(C)


def fbar_orbital_energies(mf, C, nocc, bch_order=2, tol=1e-9, max_cycle=100):
    '''Diagonal of Fbar = F_ref + v[T(eps)] at fixed orbitals, self-consistent in eps.'''
    eps = numpy.diag(ref_fock_mo(mf, C, nocc)).copy()
    mp = pycmf.OBMP2(mf)
    mp.bch_order = bch_order
    mp.verbose = 0
    for _ in range(max_cycle):
        im = mp.build([eps], [C], [nocc])
        new = numpy.diag(im.fock_mo[0]).copy()
        if numpy.max(abs(new - eps)) < tol:
            return new
        eps = new
    raise RuntimeError('Fbar orbital energies did not converge')


def standard_gauge(mf, C, ncore, ncas, dm1_act):
    '''Active -> natural orbitals (descending occupation); core and external ->
    eigenvectors of the Fock matrix of the determinant [core | top active NOs].'''
    nmo = C.shape[1]
    c, a, x = slice(0, ncore), slice(ncore, ncore + ncas), slice(ncore + ncas, nmo)
    C = C.copy()
    n, U = numpy.linalg.eigh(dm1_act)
    idx = numpy.argsort(-n)
    C[:, a] = C[:, a].dot(U[:, idx])
    nocc = int(numpy.count_nonzero(mf.mo_occ > 0))
    f = ref_fock_mo(mf, C, nocc)
    for blk in (c, x):
        if blk.stop > blk.start:
            w, V = numpy.linalg.eigh(f[blk, blk])
            C[:, blk] = C[:, blk].dot(V)
    return C, n[idx]


# ------------------------------------------------------------- driver
class SCOBDFVQE(lib.StreamObject):
    '''SC-OBDF with a VQE (default) or FCI active solver.

    Attributes:
        variant : 'B1' (frozen v_ext from OBMP2) or 'B2' (self-consistent)
        solver : 'vqe' or 'fci'
        eps : 'fbar' or 'hf', orbital energies of the B2 rebuilds
        bch_order : 1 or 2
    '''

    def __init__(self, mf, ncas, nelecas, variant='B1', solver='vqe', bch_order=2):
        self.mf = mf
        self.mol = mf.mol
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.ncas = ncas
        self.nelecas = (nelecas // 2, nelecas // 2) if isinstance(nelecas, int) else tuple(nelecas)
        self.nocc = int(numpy.count_nonzero(mf.mo_occ > 0))
        self.ncore = self.nocc - self.nelecas[0]
        self.variant = variant
        self.solver = solver
        self.eps = 'fbar'
        self.bch_order = bch_order
        self.max_outer = 50
        self.conv_tol = 1e-8           # outer loop (B2), energy
        self.casscf_conv_tol = 1e-10
        self.history = []

    def _fcisolver(self):
        if self.solver == 'vqe':
            if getattr(self, '_vqe', None) is None:
                self._vqe = VQESolver(self.ncas, self.nelecas)
            return self._vqe
        return fci_solver(self.mol)

    def run_obmp2(self):
        mp = pycmf.OBMP2(self.mf)
        mp.bch_order = self.bch_order
        mp.verbose = 0
        mp.max_cycle = 300
        mp.kernel()
        if not mp.converged:
            logger.warn(self, 'OBMP2 not converged')
        self.mp = mp
        return mp

    def _casscf(self, C, v_ext_ao):
        hcore = self.mf.get_hcore() + v_ext_ao
        mc = mcscf.CASSCF(self.mf, self.ncas, self.nelecas)
        mc.verbose = 0
        mc.fcisolver = self._fcisolver()
        mc.get_hcore = lambda *args, _h=hcore: _h
        mc.conv_tol = self.casscf_conv_tol
        mc.conv_tol_grad = 1e-5
        mc.canonicalization = False
        mc.natorb = False
        mc.max_cycle_macro = 200
        mc.kernel(C, _kern=mcscf.mc2step.kernel)
        self.mc = mc
        return mc

    def _dressing(self, C, eps):
        v_mo, dc0 = _oo.dressing(self.mf, C, eps, self.ncore, self.ncas, self.bch_order)
        return to_ao(self.mf, C, v_mo), dc0

    def kernel(self, mp=None):
        log = logger.new_logger(self)
        mp = self.run_obmp2() if mp is None else mp
        self.mp = mp
        C = numpy.asarray(mp.mo_coeff)
        eps = numpy.asarray(mp.mo_energy)
        v_ao, dc0 = self._dressing(C, eps)
        e_old = None
        for it in range(self.max_outer if self.variant == 'B2' else 1):
            mc = self._casscf(C, v_ao)
            e = mc.e_tot + dc0
            self.history.append(e)
            log.info('outer %d  E = %.10f  casscf_conv=%s', it, e, mc.converged)
            if self.variant == 'B1':
                break
            if e_old is not None and abs(e - e_old) < self.conv_tol:
                break
            e_old = e
            dm1 = mc.fcisolver.make_rdm1(mc.ci, self.ncas, self.nelecas)
            C, _ = standard_gauge(self.mf, mc.mo_coeff, self.ncore, self.ncas, dm1)
            eps = fbar_orbital_energies(self.mf, C, self.nocc, self.bch_order) if self.eps == 'fbar' \
                else numpy.diag(ref_fock_mo(self.mf, C, self.nocc))
            v_ao, dc0 = self._dressing(C, eps)
        self.converged = (self.variant == 'B1' and mc.converged) or \
            (e_old is not None and abs(e - e_old) < self.conv_tol)
        self.e_tot = e
        self.dc0 = dc0
        self.mo_coeff = mc.mo_coeff
        dm1 = mc.fcisolver.make_rdm1(mc.ci, self.ncas, self.nelecas)
        self.natocc = numpy.sort(numpy.linalg.eigvalsh(dm1))[::-1]
        return e
