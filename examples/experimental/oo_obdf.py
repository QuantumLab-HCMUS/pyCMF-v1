'''
Orbital-optimised OBDF (OO-OBDF) with an exact active-space solver: helpers
for the derivation checks.  The VQE solver is replaced here by FCI in the
active space; a converged UCCSD-VQE gives the same state for these tests.

Energy functional (closed shell, restricted):

    E(kappa, psi) = E_CAS[h + v_ext](kappa, psi) + dc0(kappa)

    E_CAS[h'] = E_nuc + sum_pq h'_pq D_pq + 1/2 sum_pqrs (pq|rs) G_pqrs
    D, G : 1-, 2-RDM of |core> x |psi_act> x |ext vac>   (pyscf convention
           G[p,q,r,s] = <p+ r+ s q>)
    v_ext = v[T] - v[T_act],  dc0 = c0[T] - c0[T_act]   (OBMP2 BCH potential)

Orbital gradient for C = C0 exp(kappa), kappa antisymmetric,
independent parameters kappa_xy with x > y:

    dE/dkappa_xy = 2 (F_xy - F_yx),
    F_xy = sum_r h'_xr D_yr + sum_qrs (xq|rs) G_yqrs     (generalised Fock)

"Frozen dressing" keeps v_ext as a fixed AO operator, so it only enters
through h' = h + v_ext; the change of v_ext and dc0 with the orbitals
(amplitude, integral and denominator response) is left out.
'''

import numpy
import scipy.linalg
import scipy.optimize
from pyscf import ao2mo, fci, mcscf

import pycmf
from pycmf.core import amplitudes
from pycmf.mol import bch


def hf_orbital_energies(mf, C, nocc):
    '''Diagonal of the HF Fock matrix of the determinant built from C.'''
    dm = 2 * C[:, :nocc].dot(C[:, :nocc].T)
    f = mf.get_fock(dm=dm)
    return numpy.einsum('pi,pq,qi->i', C, f, C)


def dressing(mf, C, eps, ncore, ncas, bch_order=2):
    '''v_ext (MO basis of C) and dc0, built as in pycmf.OBDF.build.'''
    nocc = int(numpy.count_nonzero(mf.mo_occ > 0))
    mp = pycmf.OBMP2(mf)
    mp.bch_order = bch_order
    mp.verbose = 0
    im = mp.build([numpy.asarray(eps)], [numpy.asarray(C)], [nocc])
    act = numpy.arange(ncore, ncore + ncas)
    mask = numpy.zeros(C.shape[1], dtype=bool)
    mask[act] = True
    blocks_act = amplitudes.restrict_to_active(im.blocks, [mask[:nocc]], [mask[nocc:]])
    v_act, c0_act, _ = bch.correlation_potential(mp.ao2mo(), blocks_act, im.fock_hf,
                                                 [nocc], bch_order, weight=mp._occ)
    return im.v[0] - v_act[0], im.c0 - c0_act


def mo_integrals(mf, C):
    n = C.shape[1]
    eri = mf._eri if getattr(mf, '_eri', None) is not None else mf.mol
    return C.T.dot(mf.get_hcore()).dot(C), ao2mo.restore(1, ao2mo.general(eri, (C,) * 4), n)


def full_rdms(dm1_act, dm2_act, ncore, ncas, nmo):
    '''1- and 2-RDM of |core> x |act> in the full MO space (pyscf convention).'''
    D = numpy.zeros((nmo, nmo))
    G = numpy.zeros((nmo,) * 4)
    c = slice(0, ncore)
    a = slice(ncore, ncore + ncas)
    D[c, c] = 2 * numpy.eye(ncore)
    D[a, a] = dm1_act
    G[a, a, a, a] = dm2_act
    I = numpy.eye(ncore)
    # core-core
    G[c, c, c, c] += 4 * numpy.einsum('pq,rs->pqrs', I, I) - 2 * numpy.einsum('ps,rq->pqrs', I, I)
    # core-active (Coulomb and exchange, both orderings)
    G[c, c, a, a] += 2 * numpy.einsum('pq,rs->pqrs', I, dm1_act)
    G[a, a, c, c] += 2 * numpy.einsum('pq,rs->pqrs', dm1_act, I)
    G[c, a, a, c] -= numpy.einsum('ps,rq->pqrs', I, dm1_act)
    G[a, c, c, a] -= numpy.einsum('ps,rq->pqrs', dm1_act, I)
    return D, G


def energy_fixed_state(h, eri, D, G, e_nuc):
    return e_nuc + numpy.einsum('pq,pq', h, D) + .5 * numpy.einsum('pqrs,pqrs', eri, G)


def generalized_fock(h, eri, D, G):
    return h.dot(D.T) + numpy.einsum('xqrs,yqrs->xy', eri, G)


def orbital_gradient(h, eri, D, G):
    F = generalized_fock(h, eri, D, G)
    return 2 * (F - F.T)          # entry [x, y], x > y, is dE/dkappa_xy


def solve_active(h1, h2, ecore, ncas, nelecas):
    cis = fci.direct_spin1.FCI()
    e, civec = cis.kernel(h1, h2, ncas, nelecas)
    dm1, dm2 = cis.make_rdm12(civec, ncas, nelecas)
    return e + ecore, dm1, dm2


def obdf_energy(mf, C, ncore, ncas, nelecas, bch_order=2, eps=None, return_all=False):
    '''Total OO-OBDF energy at orbitals C with the exact active solution.'''
    nocc = int(numpy.count_nonzero(mf.mo_occ > 0))
    eps = hf_orbital_energies(mf, C, nocc) if eps is None else eps
    v_ext, dc0 = dressing(mf, C, eps, ncore, ncas, bch_order)
    h, eri = mo_integrals(mf, C)
    hd = h + v_ext
    nmo = C.shape[1]
    c, a = slice(0, ncore), slice(ncore, ncore + ncas)
    # dressed CASCI pieces
    J = numpy.einsum('pqii->pq', eri[:, :, c, c])
    K = numpy.einsum('piiq->pq', eri[:, c, c, :])
    fcore = hd + 2 * J - K
    ecore = mf.energy_nuc() + numpy.trace(hd[c, c] + fcore[c, c]) + dc0
    e, dm1, dm2 = solve_active(fcore[a, a], eri[a, a, a, a], ecore, ncas, nelecas)
    if not return_all:
        return e
    D, G = full_rdms(dm1, dm2, ncore, ncas, nmo)
    return e, dict(v_ext=v_ext, dc0=dc0, h=h, eri=eri, D=D, G=G, eps=eps)


def rotate(C, kappa):
    return C.dot(scipy.linalg.expm(kappa))


def nonredundant(ncore, ncas, nmo):
    '''(x, y) pairs with x > y between different spaces: act-core, ext-core, ext-act.'''
    space = numpy.array([0] * ncore + [1] * ncas + [2] * (nmo - ncore - ncas))
    return [(x, y) for x in range(nmo) for y in range(x) if space[x] != space[y]]


def oo_frozen(mf, C0, ncore, ncas, nelecas, bch_order=2, max_cycle=60, conv_tol=1e-9, verbose=False):
    '''Frozen-dressing OO-OBDF: at each macro step, v_ext is built at the current
    orbitals and held fixed as an AO operator while CASSCF (exact active
    solver) optimises the orbitals; repeat until v_ext is self-consistent.'''
    s1e = mf.get_ovlp()
    nocc = int(numpy.count_nonzero(mf.mo_occ > 0))
    C = C0.copy()
    e_old = None
    hist = []
    for it in range(max_cycle):
        eps = hf_orbital_energies(mf, C, nocc)
        v_ext, dc0 = dressing(mf, C, eps, ncore, ncas, bch_order)
        SC = s1e.dot(C)
        hcore_d = mf.get_hcore() + SC.dot(v_ext).dot(SC.T)
        mc = mcscf.CASSCF(mf, ncas, nelecas)
        mc.verbose = 0
        mc.get_hcore = lambda *args, _h=hcore_d: _h
        mc.conv_tol = 1e-11
        mc.kernel(C)
        C = mc.mo_coeff
        e_tot = obdf_energy(mf, C, ncore, ncas, nelecas, bch_order)
        hist.append(e_tot)
        if verbose:
            print(it, e_tot)
        if e_old is not None and abs(e_tot - e_old) < conv_tol:
            return e_tot, C, hist, True
        e_old = e_tot
    return e_tot, C, hist, False


def oo_full(mf, C0, ncore, ncas, nelecas, bch_order=2, gtol=1e-7):
    '''Fully variational OO-OBDF: minimise E(kappa) over the non-redundant
    rotations by BFGS with finite-difference gradients (small systems only).'''
    nmo = C0.shape[1]
    pairs = nonredundant(ncore, ncas, nmo)

    def kappa_of(x):
        k = numpy.zeros((nmo, nmo))
        for val, (p, q) in zip(x, pairs):
            k[p, q] = val
            k[q, p] = -val
        return k

    f = lambda x: obdf_energy(mf, rotate(C0, kappa_of(x)), ncore, ncas, nelecas, bch_order)
    res = scipy.optimize.minimize(f, numpy.zeros(len(pairs)), method='BFGS',
                                  options={'gtol': gtol, 'eps': 1e-6})
    return res.fun, rotate(C0, kappa_of(res.x)), res
