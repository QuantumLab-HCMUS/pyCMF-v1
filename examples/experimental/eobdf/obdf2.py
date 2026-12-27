'''
Prototype: two-body, ensemble-normal-ordered OBDF (spin orbitals, dense).

  Hbar = H + [H, A] + 1/2 [[F0, A], A]        (second-order CT, as in OBMP2)
  A    = T - T+,  T = first-order singles + doubles (regularised)

Normal ordering is with respect to the quasi-free ensemble whose occupations
are the active natural occupations (core 1, virtual 0 per spin orbital), so
only the active 1-RDM enters.  Hbar is truncated to two-body operators; its
all-active part (0-, 1- and 2-body) is the active Hamiltonian, de-normal-
ordered to bare operators for the solver.

mode='sr'  : hole = occupied, particle = virtual of an integer reference
mode='ens' : hole = core + active, particle = active + virtual
'''
import numpy
from pyscf import ao2mo, lib

from ncomm import add, bare, comm, einsum, normal_order


def so_integrals(mol, C):
    '''Spin-orbital h and antisymmetrised <pq||rs>; order [alpha | beta].'''
    nmo = C.shape[1]
    h = C.T.dot(mol.intor('int1e_kin') + mol.intor('int1e_nuc')).dot(C)
    eri = ao2mo.restore(1, ao2mo.full(mol, C), nmo)
    M = 2 * nmo
    hso = numpy.zeros((M, M))
    hso[:nmo, :nmo] = hso[nmo:, nmo:] = h
    g = numpy.zeros((M,) * 4)
    phys = eri.transpose(0, 2, 1, 3)            # <pq|rs> = (pr|qs)
    for s1 in (0, nmo):
        for s2 in (0, nmo):
            g[s1:s1 + nmo, s2:s2 + nmo, s1:s1 + nmo, s2:s2 + nmo] = phys
    return hso, g - g.transpose(0, 1, 3, 2)


def so_index(idx, nmo):
    idx = numpy.asarray(idx, dtype=int)
    return numpy.concatenate([idx, idx + nmo])


def amplitudes(f, v, eps, hole, part, act, s=None, singles=True, semi=True):
    '''First-order T1, T2 (as the anti-Hermitian A) in a basis where the
    blocks of f used as denominators are diagonal (eps).  Excitations with all
    indices active are excluded.'''
    M = f.shape[0]
    ish = numpy.zeros(M, bool)
    ish[hole] = True
    isp = numpy.zeros(M, bool)
    isp[part] = True
    isa = numpy.zeros(M, bool)
    isa[act] = True

    def reg(d):
        return numpy.ones_like(d) if s is None else -numpy.expm1(-s * d * d)

    # doubles  X2[a,b,i,j] = t, a,b particle, i,j hole
    D = (eps[None, None, :, None] + eps[None, None, None, :]
         - eps[:, None, None, None] - eps[None, :, None, None])
    mask = (isp[:, None, None, None] & isp[None, :, None, None]
            & ish[None, None, :, None] & ish[None, None, None, :])
    allact = (isa[:, None, None, None] & isa[None, :, None, None]
              & isa[None, None, :, None] & isa[None, None, None, :])
    mask &= ~allact
    if not semi:
        cnt = (isa[:, None, None, None].astype(int) + isa[None, :, None, None]
               + isa[None, None, :, None] + isa[None, None, None, :])
        mask &= cnt != 3
    with numpy.errstate(divide='ignore', invalid='ignore'):
        t2 = numpy.where(mask & (abs(D) > 1e-12), v * reg(D) / D, 0.)
    x2 = t2 - t2.transpose(2, 3, 0, 1)
    x1 = numpy.zeros((M, M))
    if singles:
        d1 = eps[None, :] - eps[:, None]               # [a,i] = e_i - e_a
        m1 = isp[:, None] & ish[None, :] & ~(isa[:, None] & isa[None, :])
        with numpy.errstate(divide='ignore', invalid='ignore'):
            t1 = numpy.where(m1 & (abs(d1) > 1e-12), f * reg(d1) / d1, 0.)
        x1 = t1 - t1.T
    return 0., x1, x2


def hbar(H, A, F0, n, order2=True):
    '''H + [H, A] + 1/2 [[F0, A], A], two-body truncated.'''
    c1 = comm(H, A, n)
    out = add(H, c1)
    if order2:
        fa = comm(F0, A, n)
        out = add(out, comm(fa, A, n), coef=[1., .5])
    return out


def rotate(op, U):
    c, x1, x2 = op
    x1 = U.dot(x1).dot(U.T)
    if x2 is not None and not numpy.isscalar(x2):
        x2 = einsum('pqrs,Pp,Qq,Rr,Ss->PQRS', x2, U, U, U, U)
    return c, x1, x2


def block_diag_part(f, blocks):
    out = numpy.zeros_like(f)
    for b in blocks:
        out[numpy.ix_(b, b)] = f[numpy.ix_(b, b)]
    return out


def semicanonical(f, blocks):
    '''U (columns: semicanonical orbitals in the current basis), energies.'''
    M = f.shape[0]
    U = numpy.zeros((M, M))
    eps = numpy.zeros(M)
    for b in blocks:
        e, u = numpy.linalg.eigh(f[numpy.ix_(b, b)])
        U[numpy.ix_(b, b)] = u
        eps[b] = e
    return U, eps


def active_hamiltonian(Hb, act, n, keep2b, v_bare):
    '''All-active part of the normal-ordered Hbar, de-normal-ordered.'''
    e0, f1, v2 = Hb
    ix = numpy.ix_(act, act)
    fa = f1[ix]
    va = v2[numpy.ix_(act, act, act, act)] if keep2b else v_bare[numpy.ix_(act, act, act, act)]
    return bare(e0, fa, va, n[act])


def exact_singlet(h1, eri, norb, nel, nroots=1):
    '''Exact diagonalisation in the S = S_z subspace (small active spaces);
    the two-electron integrals need only (pq|rs) = (rs|pq) = (qp|sr).'''
    from pyscf.fci import cistring, direct_nosym, spin_op
    na = cistring.num_strings(norb, nel[0])
    nb = cistring.num_strings(norb, nel[1])
    nd = na * nb
    h2 = direct_nosym.absorb_h1e(h1, eri, norb, nel, .5)
    H = numpy.empty((nd, nd))
    S2 = numpy.empty((nd, nd))
    for k in range(nd):
        x = numpy.zeros(nd)
        x[k] = 1
        H[:, k] = direct_nosym.contract_2e(h2, x.reshape(na, nb), norb, nel).ravel()
        S2[:, k] = spin_op.contract_ss(x.reshape(na, nb), norb, nel).ravel()
    sz = .5 * (nel[0] - nel[1])
    w, u = numpy.linalg.eigh(.5 * (S2 + S2.T))
    P = u[:, abs(w - sz * (sz + 1)) < 1e-6]
    e, c = numpy.linalg.eigh(P.T.dot(.5 * (H + H.T)).dot(P))
    ci = P.dot(c[:, :nroots]).T.reshape(nroots, na, nb)
    from pyscf.fci import direct_spin1
    dm1 = direct_spin1.make_rdm1(ci[0], norb, nel)
    ss = spin_op.spin_square0(ci[0], norb, nel)[0]
    return (e[0] if nroots == 1 else e[:nroots]), (ci[0] if nroots == 1 else ci), dm1, ss


def solve_active(c, h, v, ncas, nelec, nroots=1, ci0=None):
    '''FCI with a spin-free active Hamiltonian given in spin orbitals
    (order [alpha | beta]).  Returns energy, ci, spin-free 1-RDM.'''
    h1 = h[:ncas, :ncas]
    vab = v[:ncas, ncas:, :ncas, ncas:]               # <t u|v w>, t,v alpha; u,w beta
    eri = vab.transpose(0, 2, 1, 3).copy()            # (tv|uw)
    # spin-free consistency check
    vaa = v[:ncas, :ncas, :ncas, :ncas]
    chk = abs(vaa - (vab - vab.transpose(0, 1, 3, 2))).max()
    hb = abs(h[ncas:, ncas:] - h1).max()
    if chk > 1e-8 or hb > 1e-8:
        raise RuntimeError('active Hamiltonian is not spin free (%.1e %.1e)' % (chk, hb))
    nel = (nelec // 2, nelec - nelec // 2) if isinstance(nelec, int) else nelec
    e, ci, dm1, ss = exact_singlet(h1, eri, ncas, nel, nroots)
    e = e + c
    return e, ci, dm1, ss


class Downfold:
    '''Two-body ensemble downfolding on a fixed set of spatial orbitals C
    ordered [core | active | virtual].'''

    def __init__(self, mol, C, ncore, ncas, nelecas):
        self.mol, self.C = mol, C
        self.nmo = C.shape[1]
        self.ncore, self.ncas, self.nelecas = ncore, ncas, nelecas
        self.h, self.v = so_integrals(mol, C)
        nmo = self.nmo
        self.core = so_index(range(ncore), nmo)
        self.act = so_index(range(ncore, ncore + ncas), nmo)
        self.vir = so_index(range(ncore + ncas, nmo), nmo)
        # active indices per spin for the spin-free solver: [alpha | beta]
        self.enuc = mol.energy_nuc()

    def occupations(self, nact):
        n = numpy.zeros(2 * self.nmo)
        n[self.core] = 1.
        n[self.act] = numpy.concatenate([nact, nact]) / 2.
        return n

    def build(self, nact, mode='ens', s=0.5, singles=True, keep2b=True, order2=True,
              f0='block', semi=True):
        '''Active Hamiltonian for spatial active occupations nact (the active
        orbitals of C must be natural orbitals, i.e. gamma diagonal).'''
        n = self.occupations(nact)
        H = normal_order(self.enuc, self.h, self.v, n)
        if mode == 'sr':
            occ = numpy.where(n > .5)[0]
            vir = numpy.where(n < .5)[0]
            if numpy.any((n > 1e-12) & (n < 1 - 1e-12)):
                raise ValueError('mode sr needs integer occupations')
            ao = numpy.intersect1d(self.act, occ)
            av = numpy.intersect1d(self.act, vir)
            blocks = [b for b in (self.core, ao, av, self.vir) if len(b)]
            hole, part = occ, vir
        else:
            blocks = [self.core, self.act, self.vir]
            hole = numpy.concatenate([self.core, self.act])
            part = numpy.concatenate([self.act, self.vir])
        f = H[1]
        nmo = self.nmo
        blocks = [b[b < nmo] for b in blocks] + [b[b >= nmo] for b in blocks]
        blocks = [b for b in blocks if len(b)]
        U, eps = semicanonical(f, blocks)
        fs = U.T.dot(f).dot(U)
        vs = einsum('pqrs,pP,qQ,rR,sS->PQRS', self.v, U, U, U, U)
        A = amplitudes(fs, vs, eps, hole, part, self.act, s=s, singles=singles, semi=semi)
        A = rotate(A, U)
        F0 = (0., block_diag_part(f, blocks) if f0 == 'block' else f, None)
        Hb = hbar(H, A, F0, n, order2=order2)
        self.Hbar, self.A, self.n = Hb, A, n
        return active_hamiltonian(Hb, self.act, n, keep2b, self.v)

    def kernel(self, nact0, mode='ens', maxiter=30, tol=1e-7, verbose=True, **kw):
        '''Self-consistent in the active 1-RDM (mode='ens'); one shot for 'sr'.'''
        nact = numpy.asarray(nact0, float)
        e_old = None
        Cact = numpy.eye(self.ncas)
        for it in range(maxiter if mode == 'ens' else 1):
            c, h, v = self.build(nact, mode=mode, **kw)
            e, ci, dm1, ss = solve_active(c, h, v, self.ncas, self.nelecas)
            occ, no = numpy.linalg.eigh(dm1)
            occ, no = occ[::-1], no[:, ::-1]
            if verbose:
                print('  it %2d  E = %.10f  n = %s  S2 = %.2e' % (
                    it, e, numpy.round(occ, 4), ss), flush=True)
            if mode != 'ens':
                break
            # rotate active orbitals to natural orbitals, update integrals
            self._rotate_active(no)
            Cact = Cact.dot(no)
            nact = occ
            if e_old is not None and abs(e - e_old) < tol:
                break
            e_old = e
        self.e_tot, self.nact, self.ci = e, nact, ci
        return e

    def _rotate_active(self, no):
        nmo, nc, na = self.nmo, self.ncore, self.ncas
        R = numpy.eye(nmo)
        R[nc:nc + na, nc:nc + na] = no
        self.C = self.C.dot(R)
        Rso = numpy.zeros((2 * nmo, 2 * nmo))
        Rso[:nmo, :nmo] = Rso[nmo:, nmo:] = R
        self.h = Rso.T.dot(self.h).dot(Rso)
        self.v = einsum('pqrs,pP,qQ,rR,sS->PQRS', self.v, Rso, Rso, Rso, Rso)


def obmp2_check(mp):
    '''Single-reference limit: with the OBMP2 amplitudes, the 0- and 1-body
    parts of Hbar must be E_OBMP2 and F_HF + v of pycmf (restricted).'''
    mol = mp.mol
    mo_energy, mo_coeff, nocc = mp._channels()
    C = mo_coeff[0]
    nmo = C.shape[1]
    no = nocc[0]
    im = mp.build(mo_energy, mo_coeff, nocc)
    h, v = so_integrals(mol, C)
    n = numpy.zeros(2 * nmo)
    n[:no] = n[nmo:nmo + no] = 1.
    H = normal_order(mol.energy_nuc(), h, v, n)
    eps = numpy.concatenate([mo_energy[0], mo_energy[0]])
    occ = numpy.where(n > .5)[0]
    vir = numpy.where(n < .5)[0]
    A = amplitudes(H[1], v, eps, occ, vir, numpy.array([], int), s=None, singles=False)
    Hb = hbar(H, A, (0., H[1], None), n)
    ref1 = numpy.zeros((2 * nmo, 2 * nmo))
    ref1[:nmo, :nmo] = ref1[nmo:, nmo:] = im.fock_mo[0]
    return Hb[0] - im.e_tot, abs(Hb[1] - ref1).max()


if __name__ == '__main__':
    import warnings
    from pyscf import gto, scf

    import pycmf
    warnings.simplefilter('ignore')
    # experimental equilibrium structure (CCCBDB: r_e(OH) 0.958 A, HOH 104.4776 deg; Hoy and Bunker,
    # J. Mol. Spectrosc. 74, 1 (1979)); coordinates written at full precision (21/12, provenance rule)
    r, th = 0.958, numpy.radians(104.4776 / 2)
    y, z = r * numpy.sin(th), r * numpy.cos(th)
    mol = gto.M(atom='O 0 0 0; H 0 %r %r; H 0 %r %r' % (float(y), float(-z), float(-y), float(-z)),
                basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run()
    mp = pycmf.OBMP2(mf).run()
    print('OBMP2 limit: dE = %.2e  max|dF| = %.2e' % obmp2_check(mp))
    lib.num_threads(8)
