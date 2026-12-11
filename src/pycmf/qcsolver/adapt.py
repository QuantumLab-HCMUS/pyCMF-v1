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
ADAPT-VQE for OBDF active-space Hamiltonians, with operator selection by
gradient or by the local curvature H_kk (two-level model).

The wave function is grown one spin-adapted fermionic generator at a time,

    |psi> = exp(t_m A_m) ... exp(t_1 A_1) |Phi_0>,

(the newest operator acts last) and all amplitudes are re-optimised (BFGS)
after each addition.  Growth stops when the norm of the pool gradient
g_k = <psi|[H, A_k]|psi> falls below ``conv_tol``.

Selection rules (``select``):

    'grad'   standard ADAPT, largest |g_k|
    'exact'  largest energy lowering of the two-level model
                 dE_k = 1/2 (D - sqrt(D^2 + 4 V^2)),  D = H_kk / 2N,  V = g / 2 sqrt(N)
             with the exact curvature H_kk = <psi|[[H, A_k], A_k]|psi> and
             N = <psi|A_k^+ A_k|psi>  (statevector; reference/oracle)
    'fock'   the same model with H_kk ~ 2 N (sum eps_created - sum eps_annihilated)
             from orbital energies; no extra measurement (occ->vir pool only)
    'proj1'  legacy heuristic score g^2 / max(|d_eps|, 1e-3) with d_eps taken from
             the first term of the generator

Gradient screening (``screen``, with select='grad') reduces the number of
gradients measured per step without changing the selected sequence in practice:

    'symmetry'  measure only generators whose gradient can be non-zero in the
                symmetry sector of the reference (generic Krylov state test)
    'obdf'      measure only the top ``screen_frac`` of those, ranked by the
                classical OBMP2 estimate |<t|[H, A_k]|t>|, t = exp(T2)|Phi_0>,
                plus the generators already in the ansatz; the whole allowed set is
                measured when the best screened gradient drops below
                ``screen_fallback`` times the previous one, and before declaring
                convergence; with ``screen_sweep = n`` the whole allowed set is
                also measured every n-th step and generators with
                |g| >= ``screen_grow`` max|g| join the candidate set

The orbital energies of 'fock'/'proj1' are by default the diagonal of the
Fock matrix of the active Hamiltonian that is actually solved,
f = h1eff + sum_j [2 (pq|jj) - (pj|jq)], j occupied in the reference.

Spin orbitals follow OpenFermion: qubit 2p is orbital p alpha, 2p+1 is
orbital p beta.  All matrices are restricted to the (n_alpha, n_beta) sector,
which the spin-adapted generators conserve.

Usage::

    >>> mp = pycmf.OBMP2(mf).run()
    >>> ham = pycmf.OBDF(mp, ncas=6, nelecas=6)
    >>> from pycmf.qcsolver import ADAPTVQE
    >>> av = ADAPTVQE(ham, pool='SD', select='fock')
    >>> e_tot = av.kernel()

Reference:
    H. R. Grimsley, S. E. Economou, E. Barnes and N. J. Mayhall,
    Nat. Commun. 10, 3007 (2019)
'''

import sys

import numpy
import scipy.sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import expm_multiply
from pyscf import fci, lib
from pyscf.lib import logger

try:
    from openfermion import (FermionOperator, InteractionOperator, get_sparse_operator,
                             hermitian_conjugated, normal_ordered, s_squared_operator)
    from openfermion.chem.molecular_data import spinorb_from_spatial
except ImportError as _err:
    raise ImportError(
        'qcsolver requires openfermion.  Install it with:\n'
        '  pip install openfermion') from _err

from pycmf.qcsolver.mapping import _as_nelec, obdf_integrals

SELECT_MODES = ('grad', 'exact', 'fock', 'proj1')


# ---------------------------------------------------------------------------
# operator pools (spin-adapted singlet generators, anti-Hermitian, normalised)
# ---------------------------------------------------------------------------

def _finalise(op):
    '''A - A^+, normal ordered and normalised; None if it vanishes.'''
    op = normal_ordered(op - hermitian_conjugated(op))
    if op.many_body_order() == 0:
        return None
    norm = numpy.sqrt(sum(c * c for c in op.terms.values()))
    return op / norm


def _doubles(ra, pa, sa, qa, rb, pb, sb, qb, creators_first):
    '''Singlet (A) and triplet-coupled (B) spin-adapted doubles.'''
    def term(c1, c2, a1, a2, coef):
        if creators_first:
            return FermionOperator(((c1, 1), (c2, 1), (a1, 0), (a2, 0)), coef)
        return FermionOperator(((c1, 1), (a1, 0), (c2, 1), (a2, 0)), coef)
    s12 = 1. / numpy.sqrt(12.)
    opa = (term(ra, sa, pa, qa, 2 * s12) + term(rb, sb, pb, qb, 2 * s12)
           + term(ra, sb, pa, qb, s12) + term(rb, sa, pb, qa, s12)
           + term(ra, sb, pb, qa, s12) + term(rb, sa, pa, qb, s12))
    opb = (term(ra, sb, pa, qb, .5) + term(rb, sa, pb, qa, .5)
           - term(ra, sb, pb, qa, .5) - term(rb, sa, pa, qb, .5))
    return opa, opb


def singlet_gsd_pool(norb):
    '''Generalised singles and doubles, singlet spin-adapted (spatial index
    pairs p <= q, r <= s with pq <= rs).'''
    ops = []
    for p in range(norb):
        for q in range(p, norb):
            op = _finalise(FermionOperator(((2 * p, 1), (2 * q, 0)))
                           + FermionOperator(((2 * p + 1, 1), (2 * q + 1, 0))))
            if op is not None:
                ops.append(op)
    pq = -1
    for p in range(norb):
        for q in range(p, norb):
            pq += 1
            rs = -1
            for r in range(norb):
                for s in range(r, norb):
                    rs += 1
                    if pq > rs:
                        continue
                    for op in _doubles(2 * r, 2 * p, 2 * s, 2 * q,
                                       2 * r + 1, 2 * p + 1, 2 * s + 1, 2 * q + 1,
                                       creators_first=False):
                        op = _finalise(op)
                        if op is not None:
                            ops.append(op)
    return ops


def singlet_sd_pool(norb, nocc):
    '''Occupied -> virtual singles and doubles, singlet spin-adapted, for a
    closed-shell reference with ``nocc`` doubly occupied orbitals.'''
    if not 0 <= nocc <= norb:
        raise ValueError('need 0 <= nocc <= norb')
    ops = []
    for i in range(nocc):
        for a in range(nocc, norb):
            op = _finalise(FermionOperator(((2 * a, 1), (2 * i, 0)), 1 / numpy.sqrt(2))
                           + FermionOperator(((2 * a + 1, 1), (2 * i + 1, 0)), 1 / numpy.sqrt(2)))
            if op is not None:
                ops.append(op)
    for i in range(nocc):
        for j in range(i, nocc):
            for a in range(nocc, norb):
                for b in range(a, norb):
                    for op in _doubles(2 * a, 2 * i, 2 * b, 2 * j,
                                       2 * a + 1, 2 * i + 1, 2 * b + 1, 2 * j + 1,
                                       creators_first=True):
                        op = _finalise(op)
                        if op is not None:
                            ops.append(op)
    return ops


# ---------------------------------------------------------------------------
# sector-restricted sparse matrices
# ---------------------------------------------------------------------------

def sector_basis(norb, nelec):
    '''Indices (OpenFermion/JW order, qubit 0 = most significant bit) of the
    determinants with ``nelec = (n_alpha, n_beta)`` electrons.'''
    na, nb = _as_nelec(nelec)
    nq = 2 * norb
    idx = numpy.arange(1 << nq, dtype=numpy.int64)
    cnt_a = numpy.zeros(idx.size, dtype=numpy.int8)
    cnt_b = numpy.zeros(idx.size, dtype=numpy.int8)
    for q in range(nq):
        bit = ((idx >> (nq - 1 - q)) & 1).astype(numpy.int8)
        if q % 2 == 0:
            cnt_a += bit
        else:
            cnt_b += bit
    return numpy.where((cnt_a == na) & (cnt_b == nb))[0]


def reference_index(norb, nelec):
    '''Full-space index of the aufbau determinant.'''
    na, nb = _as_nelec(nelec)
    nq = 2 * norb
    occ = [2 * i for i in range(na)] + [2 * i + 1 for i in range(nb)]
    return int(sum(1 << (nq - 1 - q) for q in occ))


def _restrict(mat, sec):
    mat = scipy.sparse.csr_matrix(mat)[sec][:, sec]
    if mat.nnz and abs(mat.data.imag).max() > 1e-12:
        raise RuntimeError('complex matrix element in a real operator')
    return scipy.sparse.csr_matrix(mat.real)


def sector_hamiltonian(h1, h2, sec):
    '''Electronic Hamiltonian (no constant) restricted to the sector ``sec``.
    ``h2`` is in chemists' notation (pq|rs).'''
    norb = h1.shape[0]
    two_body = numpy.asarray(h2.transpose(0, 2, 3, 1), order='C')
    h1s, h2s = spinorb_from_spatial(numpy.asarray(h1), two_body)
    op = InteractionOperator(0., h1s, .5 * h2s)
    return _restrict(get_sparse_operator(op, n_qubits=2 * norb), sec)


def sector_operator(fop, norb, sec):
    '''A FermionOperator restricted to the sector ``sec``.'''
    return _restrict(get_sparse_operator(fop, n_qubits=2 * norb), sec)


def active_fock(h1, h2, nocc):
    '''Fock matrix of the active Hamiltonian at the closed-shell reference.'''
    o = slice(0, nocc)
    return (h1 + 2 * lib.einsum('pqjj->pq', h2[:, :, o, o])
            - lib.einsum('pjjq->pq', h2[:, o, o, :]))


# ---------------------------------------------------------------------------
# selection quantities
# ---------------------------------------------------------------------------

def two_level(g, n, hkk):
    '''Energy lowering dE (<= 0) and optimal angle of the two-level model
    E(t) ~ E0 + g t + 1/2 H_kk t^2 for a generator of weight n.'''
    if n <= 0.:
        return 0., 0.
    delta = hkk / (2. * n)
    v = g / (2. * numpy.sqrt(n))
    de = .5 * (delta - numpy.sqrt(delta * delta + 4. * v * v))
    theta = -.5 * numpy.arctan2(2. * v, delta) / numpy.sqrt(n)
    return de, theta


def _term_delta(term, eps):
    return sum(eps[i] if act == 1 else -eps[i] for i, act in term)


def fock_delta(fop, eps):
    '''Common orbital-energy difference of the excitation terms of ``fop``
    (eps per spin orbital); None for generators without a unique direction
    (e.g. generalised excitations).'''
    deltas = numpy.array([_term_delta(t, eps) for t in fop.terms])
    if numpy.any(abs(deltas) < 1e-8):
        return None
    d = deltas[deltas > 0]
    if d.size == 0 or not numpy.allclose(d, d[0], atol=1e-6):
        return None
    return float(d[0])


def operator_quantities(a, psi, sig, hmat):
    '''Exact g, N and H_kk of a generator ``a`` at state ``psi`` (sig = H psi).'''
    sigma = a.dot(psi)
    n = float(sigma.dot(sigma))
    if n < 1e-14:
        return 0., 0., 0.
    g = 2. * float(sig.dot(sigma))
    hkk = 2. * float(sig.dot(a.dot(sigma))) + 2. * float(sigma.dot(hmat.dot(sigma)))
    return g, n, hkk


def prepare_state(gens, theta, ref):
    '''exp(theta[0] G[0]) ... exp(theta[-1] G[-1]) |ref>.'''
    v = ref
    for k in reversed(range(len(theta))):
        v = expm_multiply(theta[k] * gens[k], v)
    return v


def energy_and_gradient(theta, gens, hmat, ref):
    '''Energy (without constant) and its gradient for the product ansatz.'''
    psi = prepare_state(gens, theta, ref)
    hpsi = hmat.dot(psi)
    e = float(psi.dot(hpsi))
    grad = numpy.empty(len(theta))
    bra, ket = hpsi, psi
    for k in range(len(theta)):
        if k:
            bra = expm_multiply(-theta[k - 1] * gens[k - 1], bra)
            ket = expm_multiply(-theta[k - 1] * gens[k - 1], ket)
        grad[k] = 2. * bra.dot(gens[k].dot(ket))
    return e, grad


# ---------------------------------------------------------------------------
# gradient screening (symmetry and OBDF)
# ---------------------------------------------------------------------------

def symmetry_mask(gens, hmat, ref, nkrylov=100, seed=7):
    '''Generators whose gradient does not vanish at a generic state of the
    symmetry sector of ``ref`` (random combination of the Krylov vectors
    H^n |ref>).  The others have g = 0 at every state ADAPT can reach.  The
    Krylov space must be large enough for the state to be generic: 12 vectors
    miss allowed generators of N2/cc-pVDZ (6o, 6e), 40 suffice there.'''
    vs = [ref / numpy.linalg.norm(ref)]
    for _ in range(nkrylov):
        w = hmat.dot(vs[-1])
        for u in vs:
            w = w - u.dot(w) * u
        nw = numpy.linalg.norm(w)
        if nw < 1e-12:
            break
        vs.append(w / nw)
    rng = numpy.random.default_rng(seed)
    psi = sum(rng.normal() * v for v in vs)
    psi /= numpy.linalg.norm(psi)
    hp = hmat.dot(psi)
    g = numpy.array([abs(2. * hp.dot(a.dot(psi))) for a in gens])
    return g > 1e-9 * g.max()


def point_group_mask(fops, orbsym):
    '''Generators all of whose terms are totally symmetric, for active-orbital
    irreps ``orbsym`` given as PySCF irrep ids (id % 10 is the D2h-subgroup irrep;
    the product of irreps is the bitwise XOR).  Needs symmetry-adapted orbitals.'''
    orbsym = numpy.asarray(orbsym, dtype=int) % 10
    return numpy.array([all(numpy.bitwise_xor.reduce([orbsym[q // 2] for q, _ in term]) == 0
                            for term in op.terms) for op in fops])


def obdf_active_orbsym(obdf, tol=1e-6):
    '''PySCF irrep ids of the active orbitals of a restricted OBDF object.  Raises
    ValueError when the orbitals are not symmetry adapted (OBMP2 may mix
    degenerate orbitals, e.g. pi pairs of linear molecules).'''
    from pyscf import gto, symm
    mp = obdf.mp
    _, _, nocc = mp._channels()
    act = numpy.asarray(obdf._active_indices(nocc)[1][0])
    mol = mp.mol
    ms = gto.M(atom=mol.atom, basis=mol.basis, unit=mol.unit, charge=mol.charge,
               spin=mol.spin, symmetry=True, verbose=0)
    if not numpy.allclose(ms.atom_coords(), mol.atom_coords()):
        raise ValueError('the molecule is not in the PySCF symmetry frame')
    c = numpy.asarray(mp.mo_coeff)
    c = (c[0] if c.ndim == 3 else c)[:, act]
    try:
        return numpy.asarray(symm.label_orb_symm(ms, ms.irrep_id, ms.symm_orb, c, tol=tol))
    except ValueError as err:
        raise ValueError(f'active orbitals are not symmetry adapted: {err}') from err


def obmp2_active_t2(obdf):
    '''Opposite-spin OBMP2 amplitudes t[i,a,j,b] restricted to the active
    occupied/virtual orbitals of a restricted OBDF object.'''
    mp = obdf.mp
    _, _, nocc = mp._channels()
    if len(nocc) != 1:
        raise NotImplementedError('OBDF screening: restricted OBMP2 only')
    act = numpy.asarray(obdf._active_indices(nocc)[1][0])
    im = mp.get_intermediates(with_amplitudes=True)
    t2 = [t for _, _, t, same in im.blocks if not same][0]
    o = act[act < nocc[0]]
    v = act[act >= nocc[0]] - nocc[0]
    return numpy.asarray(t2)[numpy.ix_(o, v, o, v)]


def t2_operator(t2, nocc):
    '''Closed-shell T2 = sum t_iajb a+_{a alpha} a+_{b beta} a_{j beta} a_{i alpha}
    + same-spin terms with t_ss = t_iajb - t_ibja (OpenFermion indexing; active
    orbitals, occupied first).'''
    op = FermionOperator()
    no, nv = t2.shape[:2]
    for i in range(no):
        for a in range(nv):
            for j in range(no):
                for b in range(nv):
                    c = t2[i, a, j, b]
                    if abs(c) < 1e-12:
                        continue
                    pa, pb = nocc + a, nocc + b
                    op += FermionOperator(((2 * pa, 1), (2 * pb + 1, 1),
                                           (2 * j + 1, 0), (2 * i, 0)), c)
                    if i != j and a != b:
                        css = .25 * (c - t2[i, b, j, a])
                        for s in (0, 1):
                            op += FermionOperator(((2 * pa + s, 1), (2 * pb + s, 1),
                                                   (2 * j + s, 0), (2 * i + s, 0)), css)
    return op


def obdf_importance(gens, hmat, state):
    '''|<t|[H, A_k]|t>| at a classically known state t (e.g. exp(T2)|HF> from
    OBMP2): the OBDF estimate of the gradients ADAPT will meet.'''
    ht = hmat.dot(state)
    return numpy.array([abs(2. * ht.dot(a.dot(state))) for a in gens])


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

class ADAPTVQE(lib.StreamObject):
    '''ADAPT-VQE on a restricted, closed-shell active-space Hamiltonian.

    Args:
        obdf : OBDF object (or use :meth:`from_integrals`)

    Attributes:
        pool : 'GSD' (generalised) or 'SD' (occupied -> virtual)
        select : one of 'grad', 'exact', 'fock', 'proj1'
        hot_start : start a new amplitude at the two-level optimum
            ('exact', 'fock') or at -g/(2 d_eps) ('proj1'); 0 otherwise
        orbital_energies : 'active_fock', 'obmp2' (OBMP2 energies of the active
            orbitals; needs ``obdf``) or an array of ``norb`` values
        conv_tol : threshold on the pool-gradient norm ('norm') or on the
            energy variance ('var')
        conv_criterion : 'norm' or 'var'
        gtol : BFGS gradient tolerance
        max_cycle : maximum number of operators
        diagnose : record, at every step, the Spearman correlation of |g| and of
            the selection score with the exact two-level lowering
        screen : None, 'symmetry' or 'obdf' (gradient screening, select='grad')
        screen_frac : fraction of the symmetry-allowed pool measured with 'obdf'
        screen_fallback : relative drop of the best screened gradient that
            triggers a measurement of the whole allowed pool
        orbsym : irreps (PySCF ids) of the active orbitals, or 'auto' (from
            ``obdf``): the symmetry screening then uses point-group labels
            instead of the Krylov test
        screen_sweep : with 'obdf', measure the whole allowed pool every
            ``screen_sweep`` steps (None: only on fallback)
        screen_grow : generators with |g| >= screen_grow * max|g| in a full
            measurement join the 'obdf' candidate set (with ``screen_sweep``)
        screen_state : state t of the 'obdf' screening (sector vector) or the
            active OBMP2 amplitudes t[i,a,j,b]; default from ``obdf.mp``

    Saved results:
        e_tot, e_cas : total and active-space energies
        e_fci : exact (FCI) total energy of the same Hamiltonian
        converged : whether the growth criterion was met
        op_indices : pool indices in the order they were added
        theta : amplitudes, aligned with ``op_indices``
        grad_norm : pool-gradient norm at the final state
        s2 : <S^2> of the final state
        history : one dict per added operator (nops, e_tot, grad_norm measured
            before the addition, index, nit, n_grad)
        n_grad : total number of generator gradients measured
    '''

    _keys = {'obdf', 'pool', 'select', 'hot_start', 'orbital_energies', 'conv_tol',
             'conv_criterion', 'gtol', 'max_cycle', 'diagnose', 'e_tot', 'e_cas',
             'e_fci', 'converged', 'op_indices', 'theta', 'grad_norm', 's2',
             'history', 'diag', 'pool_ops', 'screen', 'screen_frac',
             'screen_fallback', 'screen_sweep', 'orbsym', 'screen_grow', 'screen_state',
             'n_grad'}

    def __init__(self, obdf=None, pool='GSD', select='grad', hot_start=True,
                 orbital_energies='active_fock', conv_tol=1e-4, conv_criterion='norm',
                 gtol=1e-5, max_cycle=200, diagnose=False, screen=None,
                 screen_frac=0.3, screen_fallback=0.1, screen_sweep=None,
                 screen_grow=0.5, screen_state=None, orbsym=None):
        self.obdf = obdf
        if obdf is not None:
            self.verbose = obdf.verbose
            self.stdout = obdf.stdout
        else:
            self.verbose = logger.NOTE
            self.stdout = sys.stdout
        self.pool = pool
        self.select = select
        self.hot_start = hot_start
        self.orbital_energies = orbital_energies
        self.conv_tol = conv_tol
        self.conv_criterion = conv_criterion
        self.gtol = gtol
        self.max_cycle = max_cycle
        self.diagnose = diagnose
        self.screen = screen
        self.screen_frac = screen_frac
        self.screen_fallback = screen_fallback
        self.screen_sweep = screen_sweep
        self.screen_grow = screen_grow
        self.screen_state = screen_state
        self.orbsym = orbsym

        self._ints = None
        self.pool_ops = None
        self.e_tot = None
        self.e_cas = None
        self.e_fci = None
        self.converged = False
        self.op_indices = None
        self.theta = None
        self.grad_norm = None
        self.s2 = None
        self.history = None
        self.diag = None
        self.n_grad = None

    @classmethod
    def from_integrals(cls, h1, h2, e_core, nelec, **kwargs):
        '''Solver for raw integrals (h2 in chemists' notation, 4-index or packed).
        ``verbose`` may be given among the keyword arguments.'''
        verbose = kwargs.pop('verbose', None)
        obj = cls(**kwargs)
        if verbose is not None:
            obj.verbose = verbose
        h1 = numpy.asarray(h1, dtype=float)
        h2 = numpy.asarray(h2, dtype=float)
        if h2.ndim != 4:
            from pyscf import ao2mo
            h2 = ao2mo.restore(1, h2, h1.shape[0])
        obj._ints = (h1, h2, float(e_core), _as_nelec(nelec))
        return obj

    def _integrals(self):
        if self._ints is not None:
            return self._ints
        if self.obdf is None:
            raise RuntimeError('No OBDF object or integrals provided.')
        return obdf_integrals(self.obdf)

    def _spin_orbital_energies(self, h1, h2, nocc):
        src = self.orbital_energies
        norb = h1.shape[0]
        if isinstance(src, str):
            if src == 'active_fock':
                eps = numpy.diag(active_fock(h1, h2, nocc))
            elif src == 'obmp2':
                if self.obdf is None:
                    raise ValueError("orbital_energies='obmp2' needs an OBDF object")
                mp = self.obdf.mp
                mo_energy, _, nocc_mp = mp._channels()
                act = self.obdf._active_indices(nocc_mp)[1][0]
                eps = numpy.asarray(mo_energy[0])[act]
            else:
                raise ValueError(f'Unknown orbital_energies: {src}')
        else:
            eps = numpy.asarray(src, dtype=float)
        if eps.shape != (norb,):
            raise ValueError(f'orbital energies must have {norb} entries')
        return numpy.repeat(eps, 2)

    def check_sanity(self):
        if self.select not in SELECT_MODES:
            raise ValueError(f'Unknown select mode: {self.select}')
        if self.pool not in ('GSD', 'SD'):
            raise ValueError(f'Unknown pool: {self.pool}')
        if self.conv_criterion not in ('norm', 'var'):
            raise ValueError(f'Unknown conv_criterion: {self.conv_criterion}')
        if self.select == 'fock' and self.pool != 'SD':
            raise ValueError("select='fock' needs the occupied->virtual pool (pool='SD')")
        if self.screen not in (None, 'symmetry', 'obdf'):
            raise ValueError(f'Unknown screen: {self.screen}')
        if self.screen is not None and self.select != 'grad':
            raise ValueError("gradient screening needs select='grad'")
        if not 0. < self.screen_frac <= 1.:
            raise ValueError('screen_frac must be in (0, 1]')
        if self.screen_sweep is not None and int(self.screen_sweep) < 1:
            raise ValueError('screen_sweep must be a positive integer or None')
        return self

    def _screening(self, gens, hmat, ref, norb, nocc, sec, log):
        '''(allowed indices, screened candidate set or None).'''
        if self.screen is None:
            return numpy.arange(len(gens)), None
        if self.orbsym is None:
            allowed = numpy.flatnonzero(symmetry_mask(gens, hmat, ref))
        else:
            orbsym = self.orbsym
            if isinstance(orbsym, str):
                if orbsym != 'auto' or self.obdf is None:
                    raise ValueError("orbsym='auto' needs an OBDF object")
                orbsym = obdf_active_orbsym(self.obdf)
            if len(orbsym) != norb:
                raise ValueError(f'orbsym must have {norb} entries')
            allowed = numpy.flatnonzero(point_group_mask(self.pool_ops, orbsym))
        log.info('screen: %d of %d generators allowed by symmetry', allowed.size, len(gens))
        if self.screen == 'symmetry':
            return allowed, None
        st = self.screen_state
        if st is None:
            if self.obdf is None:
                raise ValueError("screen='obdf' needs an OBDF object or screen_state")
            st = obmp2_active_t2(self.obdf)
        st = numpy.asarray(st, dtype=float)
        if st.ndim == 4:
            t2 = sector_operator(t2_operator(st, nocc), norb, sec)
            st = expm_multiply(t2, ref)
        if st.shape != ref.shape:
            raise ValueError('screen_state does not match the sector dimension')
        st = st / numpy.linalg.norm(st)
        imp = obdf_importance([gens[k] for k in allowed], hmat, st)
        ntop = max(1, int(round(self.screen_frac * allowed.size)))
        top = allowed[numpy.argsort(-imp, kind='stable')[:ntop]]
        log.info('screen: OBDF candidate set of %d generators (<t|HF> = %.4f)',
                 top.size, abs(st.dot(ref)))
        return allowed, set(top.tolist())

    def kernel(self):
        '''Grow and optimise the ansatz.  Returns the total energy.'''
        self.check_sanity()
        log = logger.new_logger(self)
        cput0 = (logger.process_clock(), logger.perf_counter())
        h1, h2, e_core, nelec = self._integrals()
        norb = h1.shape[0]
        if nelec[0] != nelec[1]:
            raise NotImplementedError('ADAPTVQE uses singlet pools: closed shell only')
        nocc = nelec[0]

        fops = singlet_gsd_pool(norb) if self.pool == 'GSD' else singlet_sd_pool(norb, nocc)
        self.pool_ops = fops
        sec = sector_basis(norb, nelec)
        hmat = sector_hamiltonian(h1, h2, sec)
        gens = [sector_operator(op, norb, sec) for op in fops]
        ref = numpy.zeros(sec.size)
        ref[numpy.searchsorted(sec, reference_index(norb, nelec))] = 1.
        log.info('ADAPT-VQE: %d orbitals, nelec = %s, sector dim = %d, pool %s with '
                 '%d operators, select = %s', norb, nelec, sec.size, self.pool,
                 len(fops), self.select)

        self.e_fci = float(fci.direct_spin1.kernel(h1, h2, norb, nelec)[0]) + e_core

        deltas = None
        if self.select in ('fock', 'proj1'):
            eps = self._spin_orbital_energies(h1, h2, nocc)
            log.debug('orbital energies %s', eps[::2])
            if self.select == 'fock':
                deltas = [fock_delta(op, eps) for op in fops]
                if any(d is None for d in deltas):
                    raise ValueError('fock selection needs generators with a unique '
                                     'occupied->virtual direction')
            else:
                deltas = [max(abs(_term_delta(next(iter(op.terms)), eps)), 1e-3)
                          for op in fops]

        allowed, top = self._screening(gens, hmat, ref, norb, nocc, sec, log)
        n_grad = 0
        prev_best = None

        psi = ref
        theta = []          # newest operator first, as in the ansatz product
        chosen = []
        history = []
        diag = [] if self.diagnose else None
        e_cas = float(ref.dot(hmat.dot(ref)))
        self.converged = False
        norm = None
        for it in range(self.max_cycle + 1):
            sig = hmat.dot(psi)
            gs = numpy.zeros(len(gens))
            if top is not None:
                # measure the screened candidates; the whole allowed set when they
                # look exhausted or the run would stop
                cand = numpy.array(sorted(top | set(chosen)))
                gs[cand] = [2. * sig.dot(gens[k].dot(psi)) for k in cand]
                n_step = cand.size
                best = abs(gs[cand]).max()
                sweep = (self.screen_sweep is not None
                         and (it + 1) % int(self.screen_sweep) == 0)
                if (sweep or (prev_best is not None and best < self.screen_fallback * prev_best)
                        or numpy.sqrt(gs.dot(gs)) < self.conv_tol):
                    rest = numpy.setdiff1d(allowed, cand)
                    gs[rest] = [2. * sig.dot(gens[k].dot(psi)) for k in rest]
                    n_step += rest.size
                    if self.screen_sweep is not None:
                        ga = abs(gs[allowed])
                        top.update(allowed[ga >= self.screen_grow * ga.max()].tolist())
            else:
                gs[allowed] = [2. * sig.dot(gens[k].dot(psi)) for k in allowed]
                n_step = allowed.size
            n_grad += n_step
            prev_best = abs(gs).max()
            norm = float(numpy.sqrt(gs.dot(gs)))
            var = float(sig.dot(sig)) - e_cas ** 2
            crit = norm if self.conv_criterion == 'norm' else abs(var)
            if crit < self.conv_tol:
                self.converged = True
                break
            if it == self.max_cycle:
                break

            k, theta0, scores = self._select(gens, psi, sig, hmat, gs, deltas)
            if diag is not None:
                diag.append(self._rank_diagnostic(gens, psi, sig, hmat, gs, scores, k))
            if not self.hot_start or self.select == 'grad':
                theta0 = 0.
            theta.insert(0, theta0)
            chosen.append(k)
            ansatz = [gens[i] for i in reversed(chosen)]

            res = minimize(energy_and_gradient, numpy.array(theta), jac=True,
                           args=(ansatz, hmat, ref), method='BFGS',
                           options={'gtol': self.gtol})
            theta = list(res.x)
            psi = prepare_state(ansatz, theta, ref)
            e_cas = float(res.fun)
            history.append(dict(nops=len(chosen), e_tot=e_cas + e_core, grad_norm=norm,
                                index=k, nit=int(res.nit), n_grad=n_step))
            log.info('ADAPT %3d  op %4d  |g| = %.3e  E = %.12f  (BFGS nit %d)',
                     len(chosen), k, norm, e_cas + e_core, res.nit)

        if not self.converged:
            log.warn('ADAPT-VQE not converged after %d operators (|g| = %.3e)',
                     len(chosen), norm)
        self.e_cas = e_cas
        self.e_tot = e_cas + e_core
        self.op_indices = chosen
        self.theta = numpy.array(theta[::-1])
        self.grad_norm = norm
        self.history = history
        self.diag = diag
        self.n_grad = n_grad
        s2 = sector_operator(s_squared_operator(norb), norb, sec)
        self.s2 = float(psi.dot(s2.dot(psi)))
        log.note('ADAPT-VQE (%s, %s pool): %d operators, E = %.12f, '
                 'E - E_FCI = %.3e, <S^2> = %.6f', self.select, self.pool, len(chosen),
                 self.e_tot, self.e_tot - self.e_fci, self.s2)
        log.timer('ADAPT-VQE', *cput0)
        return self.e_tot

    def _select(self, gens, psi, sig, hmat, gs, deltas):
        '''(index, starting amplitude, scores) of the next operator.'''
        mode = self.select
        nops = len(gens)
        if mode == 'grad':
            scores = abs(gs)
            return int(numpy.argmax(scores)), 0., scores
        scores = numpy.zeros(nops)
        thetas = numpy.zeros(nops)
        if mode == 'proj1':
            scores = gs ** 2 / numpy.asarray(deltas)
            k = int(numpy.argmax(scores))
            return k, -gs[k] / (2. * deltas[k]), scores
        for k, a in enumerate(gens):
            if mode == 'exact':
                g, n, hkk = operator_quantities(a, psi, sig, hmat)
            else:
                sigma = a.dot(psi)
                n = float(sigma.dot(sigma))
                g = gs[k]
                hkk = 2. * n * deltas[k]
            de, th = two_level(g, n, hkk)
            scores[k], thetas[k] = -de, th
        k = int(numpy.argmax(scores))
        return k, thetas[k], scores

    def _rank_diagnostic(self, gens, psi, sig, hmat, gs, scores, k):
        from scipy.stats import spearmanr
        exact = numpy.array([-two_level(*operator_quantities(a, psi, sig, hmat))[0]
                             for a in gens])
        return dict(chosen=k, best_exact=int(numpy.argmax(exact)),
                    rho_grad=float(spearmanr(abs(gs), exact).correlation),
                    rho_select=float(spearmanr(scores, exact).correlation))
