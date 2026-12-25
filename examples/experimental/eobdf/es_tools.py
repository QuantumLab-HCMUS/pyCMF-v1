'''Tools for eOBDF excited states (prereg_es.md).
- solve_heff: spin-free H_eff (two-body part without (pq)<->(qp) pair symmetry) solved with pyscf
  direct_nosym, projected onto one irrep in every Davidson step, with a fix_spin shift. This is
  the solver for active spaces beyond the dense ActiveSpace limit (C2 (8,8)).
- casci_roots: bare active Hamiltonian in the same orbitals and determinant basis (direct_spin1_symm),
  for root following by overlap.
- follow / assign: root selection by maximum overlap with CASCI states (Hungarian for SA sets).
- average_gamma: equal-weight average of spin-summed 1-RDMs (degenerate manifolds, SA sets).
- symmetry_error: largest element of H_eff between different irreps.'''
import numpy
import scipy.optimize
from pyscf import fci, lib
from pyscf.fci import cistring, direct_nosym, direct_spin1, spin_op


def irrep_mask(norb, nelec, orbsym, wfnsym):
    '''boolean (na, nb) mask of the determinants of irrep wfnsym (pyscf XOR labels)'''
    def irreps(n):
        out = []
        for s in cistring.make_strings(range(norb), n):
            x = 0
            for p in range(norb):
                if (int(s) >> p) & 1:
                    x ^= int(orbsym[p])
            out.append(x)
        return numpy.array(out)
    ia, ib = irreps(nelec[0]), irreps(nelec[1])
    return (ia[:, None] ^ ib[None, :]) == wfnsym


def symmetry_error(h1, g2, orbsym):
    o = numpy.asarray(orbsym)
    m1 = (o[:, None] ^ o[None, :]) != 0
    m2 = (o[:, None, None, None] ^ o[None, :, None, None]
          ^ o[None, None, :, None] ^ o[None, None, None, :]) != 0
    return max(abs(h1[m1]).max(initial=0.), abs(g2[m2]).max(initial=0.))


def solve_heff(h1, g2, ecore, norb, nelec, orbsym, wfnsym, S, nroots=4, shift=.5, tol=1e-10,
               max_cycle=200, strict=False):
    '''Lowest nroots states of spin S in irrep wfnsym of H = ecore + sum h E + 1/2 sum g (E E - d E)
    (g in chemists' notation, no pair symmetry needed).  Returns energies, CI vectors (na, nb),
    spin-summed 1-RDMs.'''
    nelec = tuple(nelec)
    mask = irrep_mask(norb, nelec, orbsym, wfnsym)
    ss = S * (S + 1.)
    h2 = direct_nosym.absorb_h1e(h1, g2, norb, nelec, .5)
    hdiag = direct_spin1.make_hdiag(h1, g2, norb, nelec)
    hdiag = numpy.where(mask.ravel(), hdiag, 1e9)
    na, nb = mask.shape

    def project(x):
        return (x.reshape(na, nb) * mask).ravel()

    def aop(xs):
        out = []
        for x in xs:
            x = project(x)
            hx = direct_nosym.contract_2e(h2, x.reshape(na, nb), norb, nelec).ravel()
            sx = spin_op.contract_ss(x.reshape(na, nb), norb, nelec).ravel()
            out.append(project(hx + shift * (sx - ss * x)))
        return out

    def precond(r, e, *args):
        d = hdiag - e
        d[abs(d) < 1e-8] = 1e-8
        return r / d

    nguess = min(int(mask.sum()), max(4 * nroots, 12))
    idx = numpy.argsort(hdiag)[:nguess]
    x0 = []
    for i in idx:
        x = numpy.zeros(na * nb)
        x[i] = 1.
        x0.append(x)
    conv, e, xs = lib.davidson1(aop, x0, precond, nroots=nguess, tol=tol, max_cycle=max_cycle,
                                max_space=max(40, 3 * nguess), lindep=1e-14, verbose=0)
    out = []
    for ek, x in zip(e, xs):
        c = project(x).reshape(na, nb)
        c /= numpy.linalg.norm(c)
        s2 = spin_op.spin_square0(c, norb, nelec)[0]
        if abs(s2 - ss) < 1e-5:
            dm = direct_spin1.make_rdm1(c, norb, nelec)
            e_true = numpy.einsum('ij,ij', c, direct_nosym.contract_2e(h2, c, norb, nelec)) + ecore
            out.append((float(e_true), c, dm))
    out.sort(key=lambda t: t[0])
    if not all(conv):
        assert not strict, 'solve_heff: Davidson not converged %s' % list(conv)
        print('solve_heff: Davidson not converged for some roots', flush=True)
    return out[:nroots]


def casci_roots(h1, g2, ecore, norb, nelec, orbsym, wfnsym, S, nroots=4):
    '''bare active Hamiltonian (8-fold integrals) in the same orbitals and string basis'''
    solver = fci.addons.fix_spin_(fci.direct_spin1_symm.FCI(), shift=.5, ss=S * (S + 1.))
    solver.orbsym, solver.wfnsym, solver.conv_tol, solver.nroots = orbsym, wfnsym, 1e-12, nroots
    e, c = solver.kernel(h1, g2, norb, nelec, ecore=ecore)
    e, c = numpy.atleast_1d(e), (c if isinstance(c, list) else [c])
    return [(float(ek), numpy.asarray(ck), direct_spin1.make_rdm1(ck, norb, nelec)) for ek, ck in zip(e, c)]


def follow(states, ref):
    '''index of the state with maximum |<state|ref>| (same orbitals and string basis)'''
    ov = [abs(numpy.vdot(s[1], ref)) for s in states]
    k = int(numpy.argmax(ov))
    return k, ov[k]


def assign(states, refs):
    '''Hungarian assignment of states to reference vectors by |overlap|; returns {ref index: state index}'''
    ov = numpy.array([[abs(numpy.vdot(s[1], r)) for s in states] for r in refs])
    rows, cols = scipy.optimize.linear_sum_assignment(-ov)
    return {int(r): (int(c), float(ov[r, c])) for r, c in zip(rows, cols)}


def average_gamma(dms, weights=None):
    dms = numpy.asarray(dms)
    if weights is None:
        weights = numpy.ones(len(dms))
    w = numpy.asarray(weights, float) / numpy.sum(weights)
    return numpy.einsum('k,kij->ij', w, dms)
