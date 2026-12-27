'''Linear, equally spaced H_N chains (model: spacing R in Angstrom) for the multi-active-space tests.

Valence space = span of the IAOs (one per H; = whole space in STO-3G).  Three orbital choices for the
units (u consecutive atoms, m = u/2 occupied + m virtual orbitals per unit):
  canon : canonical occupied (HOMO first) and valence-virtual (LUMO first) orbitals paired by energy
  split : occupied and valence-virtual spaces localised separately (seeds = bonding / antibonding
          eigenvectors of the unit's Fock block in the site basis, projected, Lowdin-orthonormalised);
          keeps the RHF determinant and Brillouin (no occupied-virtual mixing)
  site  : orthonormalised IAOs (atom-centred, occupied and virtual mixed)
External orbitals (cc-pVDZ) = canonical virtuals orthogonal to the valence space, Fock-diagonalised.'''
import numpy
from pyscf import gto, scf
from pyscf.lo import iao, orth


def chain(N, R, basis, symmetry=False):
    atom = '; '.join('H 0 0 %.17g' % (i * R) for i in range(N))
    mol = gto.M(atom=atom, basis=basis, verbose=0, symmetry=symmetry)
    hf = scf.RHF(mol).run(conv_tol=1e-11)
    assert hf.converged
    return mol, hf


def _orthonormal(X, S, rank):
    w, u = numpy.linalg.eigh(X.T.dot(S).dot(X))
    keep = numpy.argsort(w)[::-1][:rank]
    assert w[keep].min() > 1e-8, w[keep].min()
    return X.dot(u[:, keep] / numpy.sqrt(w[keep]))


def _fock_diag(C, F):
    e, u = numpy.linalg.eigh(C.T.dot(F).dot(C))
    return C.dot(u), e


def _lowdin_within(Cspace, seeds, S):
    '''Orthonormal orbitals of span(Cspace) closest to the projected seeds (symmetric orthogonalisation).'''
    B = Cspace.T.dot(S).dot(seeds)
    w, u = numpy.linalg.eigh(B.T.dot(B))
    assert w.min() > 1e-8, w.min()
    return Cspace.dot(B).dot(u.dot(numpy.diag(w ** -.5)).dot(u.T))


def spaces(mol, hf):
    S, F = hf.get_ovlp(), hf.get_fock()
    N = mol.natm
    nocc = mol.nelectron // 2
    Co = hf.mo_coeff[:, :nocc]
    sites = orth.vec_lowdin(iao.iao(mol, Co), S)
    assert sites.shape[1] == N
    X = sites - Co.dot(Co.T.dot(S).dot(sites))
    Cv, _ = _fock_diag(_orthonormal(X, S, N - nocc), F)
    Cvall = hf.mo_coeff[:, nocc:]
    next_ = mol.nao - N
    Cext = numpy.zeros((mol.nao, 0))
    if next_:
        Y = Cvall - Cv.dot(Cv.T.dot(S).dot(Cvall))
        Cext, _ = _fock_diag(_orthonormal(Y, S, next_), F)
    return dict(S=S, F=F, Co=Co, Cv=Cv, sites=sites, Cext=Cext, nocc=nocc, N=N)


def units(sp, u, scheme):
    '''Orbital matrix [unit_0 | unit_1 | ... | external], the fragment index lists and the occupation
    guesses; per unit: occupied first, then virtual (canon, split), or the sites (site).'''
    N, S, F = sp['N'], sp['S'], sp['F']
    K, m = N // u, u // 2
    assert K * u == N
    cols, frags, occ0, kinds = [], [], [], []
    if scheme == 'site':
        for k in range(K):
            cols += [sp['sites'][:, k * u + i] for i in range(u)]
            occ0.append([1.] * u)
            kinds.append(['s'] * u)
    else:
        if scheme == 'canon':
            Co, _ = _fock_diag(sp['Co'], F)
            Co = Co[:, ::-1]                       # HOMO first
            Cv = sp['Cv']                          # LUMO first
        else:
            Fs = sp['sites'].T.dot(F).dot(sp['sites'])
            bond, anti = [], []
            for k in range(K):
                idx = numpy.arange(k * u, (k + 1) * u)
                _, v = numpy.linalg.eigh(Fs[numpy.ix_(idx, idx)])
                seeds = sp['sites'][:, idx].dot(v)
                bond.append(seeds[:, :m])
                anti.append(seeds[:, m:])
            Co = _lowdin_within(sp['Co'], numpy.hstack(bond), S)
            Cv = _lowdin_within(sp['Cv'], numpy.hstack(anti), S)
        for k in range(K):
            cols += [Co[:, k * m + i] for i in range(m)] + [Cv[:, k * m + i] for i in range(m)]
            occ0.append([2.] * m + [0.] * m)
            kinds.append(['o'] * m + ['v'] * m)
    C = numpy.hstack([numpy.array(cols).T, sp['Cext']])
    err = abs(C.T.dot(S).dot(C) - numpy.eye(C.shape[1])).max()
    assert err < 1e-8, err
    frags = [list(range(k * u, (k + 1) * u)) for k in range(K)]
    return C, frags, occ0, kinds
