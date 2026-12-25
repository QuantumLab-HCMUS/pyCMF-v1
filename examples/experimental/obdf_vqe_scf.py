'''
Self-consistent OBDF-VQE (experimental).

Each macro-iteration, for the current orbitals C(n):
  1. OBDF Hamiltonian of the active space (v_ext from MP2 amplitudes with at
     least one external index), pycmf.OBDF.
  2. VQE (UCCSD, full exponential, statevector) on that Hamiltonian.
  3. Active 1- and 2-RDM of the VQE state and their cumulant.
  4. T_total: MP2 amplitudes everywhere, the purely active block replaced by
     the cumulant  lambda[a_alpha, b_beta, j_beta, i_alpha]  (= c0^2 c/c0).
  5. Correlated Fock matrix from T_total in one contraction (OBMP2 BCH).
  6. DIIS (or damping) on the correlated Fock matrix, diagonalise -> C(n+1).
E_total = E_cas(VQE) + E_core(OBDF).

Needs openfermion for the qubit Hamiltonian.  The cumulant -> amplitude map is
the point that was wrong in the first version of this script: the excitation
block of the 2-RDM is <a+_a a+_b a_j a_i>, not lambda[i, a, j, b].
'''

import numpy
import scipy.linalg
import scipy.optimize
from scipy.sparse.linalg import expm_multiply
import openfermion as of
from pyscf import fci, lib, scf
from pyscf.lib import logger

import pycmf
from pycmf.mol import obmp2 as _obmp2


# ---------------------------------------------------------------- qubit tools
def qubit_hamiltonian(h1, h2, ecore=0.):
    '''Sparse JW matrix of sum h1 a+a + 1/2 (pq|rs) a+_p a+_r a_s a_q
    (chemists' h2, restricted spatial orbitals, spin-orbital 2p = alpha).'''
    n = h1.shape[0]
    inter = of.InteractionOperator(ecore, *_spin_orbital_integrals(h1, h2))
    return of.get_sparse_operator(inter, n_qubits=2 * n).tocsc()


def _spin_orbital_integrals(h1, h2):
    n = h1.shape[0]
    one = numpy.zeros((2 * n, 2 * n))
    two = numpy.zeros((2 * n,) * 4)
    for s in range(2):
        one[s::2, s::2] = h1
    # openfermion: 1/2 sum_{pqrs} g[p,q,r,s] a+_p a+_q a_r a_s
    # with g[p,q,r,s] = (ps|qr) for matching spins of (p,s) and (q,r)
    g = h2.transpose(0, 2, 3, 1)
    for s in range(2):
        for t in range(2):
            two[s::2, t::2, t::2, s::2] = g
    return one, .5 * two


def _annihilators(nso):
    return [of.get_sparse_operator(of.FermionOperator(((p, 0),)), nso).tocsc()
            for p in range(nso)]


def rdm12(psi, ann):
    '''Spin-orbital 1-RDM g[p,q] = <p+ q> and 2-RDM G[p,q,r,s] = <p+ q+ r s>.'''
    nso = len(ann)
    phi1 = numpy.array([a @ psi for a in ann])                  # a_q |psi>
    g = phi1.conj() @ phi1.T                                     # <a_p psi|a_q psi>
    phi2 = numpy.zeros((nso, nso, psi.size), dtype=psi.dtype)   # a_r a_s |psi>
    for r in range(nso):
        for s in range(nso):
            if r != s:
                phi2[r, s] = ann[r] @ phi1[s]
    flat = phi2.reshape(nso * nso, -1)
    # <psi| p+ q+ r s |psi> = <a_q a_p psi | a_r a_s psi>
    G = (flat.conj() @ flat.T).reshape(nso, nso, nso, nso).transpose(1, 0, 2, 3)
    return g, G


def cumulant(g, G):
    return G - numpy.einsum('ps,qr->pqrs', g, g) + numpy.einsum('pr,qs->pqrs', g, g)


def active_amplitudes(lam, nocc_act, ncas):
    '''Opposite-spin amplitude t[i,a,j,b] (pyCMF chemists' order, local active
    indices) from the spin-orbital cumulant: lambda[a_alpha, b_beta, j_beta, i_alpha].'''
    nvir_act = ncas - nocc_act
    t = numpy.zeros((nocc_act, nvir_act, nocc_act, nvir_act))
    for i in range(nocc_act):
        for a in range(nvir_act):
            for j in range(nocc_act):
                for b in range(nvir_act):
                    A, B = nocc_act + a, nocc_act + b
                    t[i, a, j, b] = lam[2 * A, 2 * B + 1, 2 * j + 1, 2 * i].real
    return t


def active_amplitudes_v0(lam, nocc_act, ncas):
    '''The mapping of the first script (wrong block, kept for comparison).'''
    ls = numpy.zeros((ncas,) * 4)
    for p, q, r, s in numpy.ndindex(ls.shape):
        for sp in range(2):
            for sq in range(2):
                ls[p, q, r, s] += lam[2*p+sp, 2*q+sq, 2*r+sq, 2*s+sp].real
    return ls[:nocc_act, nocc_act:, :nocc_act, nocc_act:].copy()


# ---------------------------------------------------------------- VQE solver
class UCCSD:
    '''Spin-orbital UCCSD, single exponential exp(sum_k theta_k (G_k - G_k+)).'''

    def __init__(self, ncas, nelecas, singles=True):
        na, nb = nelecas
        self.nso = nso = 2 * ncas
        occ = [2 * i for i in range(na)] + [2 * i + 1 for i in range(nb)]
        vir = [p for p in range(nso) if p not in occ]
        self.ref = of.jw_configuration_state(occ, nso).astype(complex)
        gens = []
        if singles:
            for i in occ:
                for a in vir:
                    if a % 2 == i % 2:
                        gens.append(((a, 1), (i, 0)))
        for x, i in enumerate(occ):
            for j in occ[x + 1:]:
                for y, a in enumerate(vir):
                    for b in vir[y + 1:]:
                        if (a % 2 + b % 2) == (i % 2 + j % 2):
                            gens.append(((a, 1), (b, 1), (j, 0), (i, 0)))
        self.ops = []
        for gterm in gens:
            op = of.FermionOperator(gterm)
            op = op - of.hermitian_conjugated(op)
            self.ops.append(of.get_sparse_operator(op, nso).tocsc())
        self.nparam = len(self.ops)

    def state(self, theta):
        gen = sum(t * o for t, o in zip(theta, self.ops))
        return expm_multiply(gen, self.ref)

    def kernel(self, H, theta0=None, gtol=1e-8):
        theta0 = numpy.zeros(self.nparam) if theta0 is None else theta0

        def energy(theta):
            psi = self.state(theta)
            return numpy.vdot(psi, H @ psi).real

        res = scipy.optimize.minimize(energy, theta0, method='BFGS',
                                      options={'gtol': gtol, 'maxiter': 2000})
        psi = self.state(res.x)
        return res.fun, psi / numpy.linalg.norm(psi), res.x


# ---------------------------------------------------------------- SCF driver
class OBDFVQESCF(lib.StreamObject):
    '''Self-consistent OBDF-VQE.

    Attributes:
        amp_source : 'cumulant' (default), 'ci' (t = c/c0, tailored-CC limit)
            or 'cumulant_v0' (mapping of the first script, for comparison)
        update_orbitals : False gives single-shot OBDF-VQE on the start orbitals
    '''

    def __init__(self, mf, ncas, nelecas, bch_order=2):
        self.mf = mf
        self.mol = mf.mol
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.ncas = ncas
        self.nelecas = (nelecas // 2, nelecas // 2) if isinstance(nelecas, int) else nelecas
        self.bch_order = bch_order
        self.amp_source = 'cumulant'
        self.singles = True
        self.diis = True
        self.damping = 0.     # used only without DIIS
        self.update_orbitals = True
        self.fock_transform = 'sc'   # 'c' reproduces the first script's C F C^T
        self.max_cycle = 50
        self.conv_tol = 1e-8
        self.conv_tol_grad = 1e-5
        self.history = []

    def _make_mp(self, mo_energy, mo_coeff):
        mp = pycmf.OBMP2(self.mf)
        mp.bch_order = self.bch_order
        mp.verbose = 0
        mp.mo_energy = mo_energy
        mp.mo_coeff = mo_coeff
        mp.mo_occ = self.mf.mo_occ
        return mp

    def kernel(self, mo_energy=None, mo_coeff=None):
        log = logger.new_logger(self)
        mf = self.mf
        s1e = mf.get_ovlp()
        nocc = int(numpy.count_nonzero(mf.mo_occ > 0))
        na = self.nelecas[0]
        ncore = nocc - na
        if mo_coeff is None:
            mp0 = pycmf.OBMP2(mf)
            mp0.bch_order = self.bch_order
            mp0.verbose = 0
            mp0.kernel()
            mo_energy, mo_coeff = mp0.mo_energy, mp0.mo_coeff
        ansatz = UCCSD(self.ncas, self.nelecas, self.singles)
        ann = _annihilators(2 * self.ncas)
        adiis = scf.diis.CDIIS() if self.diis else None
        theta = None
        f_old = None
        e_old = None
        self.history = []
        for cycle in range(self.max_cycle):
            mp = self._make_mp(mo_energy, mo_coeff)
            ham = pycmf.OBDF(mp, self.ncas, self.nelecas)
            ham.verbose = 0
            ham.build()
            H = qubit_hamiltonian(ham.h1eff, ham.h2eff)
            e_cas, psi, theta = ansatz.kernel(H, theta)
            e_fci_cas = fci.direct_spin1.FCI().kernel(ham.h1eff, ham.h2eff, self.ncas,
                                                     self.nelecas)[0]
            e_tot = e_cas + ham.e_core
            rec = {'cycle': cycle, 'e_tot': e_tot, 'e_obdf_fci': e_fci_cas + ham.e_core,
                   'e_core': ham.e_core}

            if not self.update_orbitals:
                self.history.append(rec)
                log.info('single shot  E = %.10f  (OBDF-FCI %.10f)', e_tot, rec['e_obdf_fci'])
                break

            # --- amplitudes of the active block from the VQE state
            g, G = rdm12(psi, ann)
            lam = cumulant(g, G)
            if self.amp_source == 'cumulant':
                t_act = active_amplitudes(lam, na, self.ncas)
            elif self.amp_source == 'cumulant_v0':
                t_act = active_amplitudes_v0(lam, na, self.ncas)
            elif self.amp_source == 'ci':
                c0 = numpy.vdot(ansatz.ref, psi)
                t_act = active_amplitudes(lam, na, self.ncas) / abs(c0) ** 2
            else:
                raise ValueError(self.amp_source)
            oa = slice(ncore, nocc)                      # active occupied
            va = slice(0, self.ncas - na)                # active virtual, relative to nocc

            def make_amplitudes(e, c, n, ints=None, _mp=mp):
                blocks = _obmp2.OBMP2Base.make_amplitudes(_mp, e, c, n, ints)
                for blk in blocks:
                    blk[2][oa, va, oa, va] = t_act       # overwrite the purely active block
                return blocks
            mp.make_amplitudes = make_amplitudes
            im = mp.build([numpy.asarray(mo_energy)], [numpy.asarray(mo_coeff)], [nocc])
            if self.fock_transform == 'c':
                # transform of the first script, C F_mo C^T (wrong unless S = 1)
                fock = mo_coeff.dot(im.fock_mo[0]).dot(mo_coeff.T)
            else:
                fock = im.fock_ao[0]                     # S C F_mo C^T S
            fock = (fock + fock.T) * .5

            dm = mf.make_rdm1(mo_coeff, mf.mo_occ)
            grad = mo_coeff[:, :nocc].T.dot(fock).dot(mo_coeff[:, nocc:])
            gnorm = numpy.linalg.norm(grad)
            rec['grad'] = gnorm
            if adiis is not None:
                fock = adiis.update(s1e, dm, fock)
            elif self.damping and f_old is not None:
                fock = (1 - self.damping) * fock + self.damping * f_old
            f_old = fock
            mo_energy, mo_coeff = scipy.linalg.eigh(fock, s1e)
            self.history.append(rec)
            de = None if e_old is None else e_tot - e_old
            log.info('cycle %2d  E = %.10f  dE = %s  |g_ov| = %.2e  (OBDF-FCI %.10f)',
                     cycle, e_tot, None if de is None else '%.2e' % de, gnorm, rec['e_obdf_fci'])
            if de is not None and abs(de) < self.conv_tol and gnorm < self.conv_tol_grad:
                self.converged = True
                break
            e_old = e_tot
        else:
            self.converged = False
        self.e_tot = self.history[-1]['e_tot']
        self.mo_coeff, self.mo_energy = mo_coeff, mo_energy
        return self.e_tot
