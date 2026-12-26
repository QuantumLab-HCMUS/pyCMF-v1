'''sadf.build3 (spin-adapted, block-sparse, DF) against oodf.build3 (spin orbitals, dense).
Exact integrals: the active Hamiltonians must agree to round-off; DF: the DF error only.
Structures: H2O experimental (Hoy and Bunker 1979, as in obdf2.py), N2 at 2.118 bohr (Larsen
grid), H6 chain model (2.0 A).
    python check_sadf.py [big]'''
import sys
import time
import warnings

import numpy
from pyscf import fci, gto, lib, mcscf, scf

import sadf
from dmrg_eff import spinfree
from obdf2 import Downfold
from obdf3 import ActiveSpace
from oodf import build3

warnings.simplefilter('ignore')
lib.num_threads(int(__import__('os').environ.get('OMP_NUM_THREADS', 1)))
r, th = 0.958, numpy.radians(104.4776 / 2)
Y, Z = r * numpy.sin(th), r * numpy.cos(th)
H2O = 'O 0 0 0; H 0 %r %r; H 0 %r %r' % (float(Y), float(-Z), float(-Y), float(-Z))
N2 = 'N 0 0 0; N 0 0 %r' % (2.118 * lib.param.BOHR)


def hchain(R, N=6):
    return '; '.join('H 0 0 %r' % (i * R) for i in range(N))


def setup(atom, basis, ncore, ncas, nel):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    hf = scf.RHF(mol).run(conv_tol=1e-11)
    cas = mcscf.CASCI(hf, ncas, nel)
    cas.fcisolver = fci.direct_spin0.FCISolver(mol)
    cas.fcisolver.conv_tol, cas.fcisolver.max_cycle = 1e-12, 500
    cas.kernel()
    w, u = numpy.linalg.eigh(cas.fcisolver.make_rdm1(cas.ci, ncas, nel))
    C = cas.mo_coeff.copy()
    C[:, ncore:ncore + ncas] = C[:, ncore:ncore + ncas].dot(u[:, ::-1])
    return mol, C, w[::-1]


def check_comm(dims=(2, 3, 3), seed=7):
    '''sadf.comm vs ncomm.comm on random spin-free X (Hermitian) and Y (anti-Hermitian).'''
    from ncomm import comm as so_comm
    rng = numpy.random.default_rng(seed)
    nc, na, nv = dims
    nmo = nc + na + nv
    nsp = numpy.concatenate([numpy.ones(nc), rng.uniform(.05, .95, na), numpy.zeros(nv)])
    sl = {'c': slice(0, nc), 'a': slice(nc, nc + na), 'v': slice(nc + na, nmo)}

    def rand_op(sign):
        x = rng.standard_normal((nmo, nmo))
        g = rng.standard_normal((nmo,) * 4)
        g = g + g.transpose(1, 0, 3, 2)
        return x + sign * x.T, g + sign * g.transpose(2, 3, 0, 1)

    def to_so(x, g):
        x1 = numpy.kron(numpy.eye(2), x)
        x2 = numpy.zeros((2 * nmo,) * 4)
        a, b = slice(0, nmo), slice(nmo, 2 * nmo)
        for s1, s2 in ((a, b), (b, a)):
            x2[s1, s2, s1, s2] = g
            x2[s1, s2, s2, s1] = -g.transpose(0, 1, 3, 2)
        for s1 in (a, b):
            x2[s1, s1, s1, s1] = g - g.transpose(0, 1, 3, 2)
        return x1, x2

    def blocks(x, g):
        L = sadf.LABELS
        return ({p + q: x[sl[p], sl[q]] for p in L for q in L},
                {p + q + r + t: g[sl[p], sl[q], sl[r], sl[t]] for p in L for q in L for r in L
                 for t in L})
    x, g = rand_op(1.)
    y, h = rand_op(-1.)
    ref = so_comm((0.,) + to_so(x, g), (0.,) + to_so(y, h), numpy.concatenate([nsp, nsp]))
    E = sadf.Engine(dict(zip('cav', dims)), {k: nsp[sl[k]] for k in 'cav'})
    L = sadf.LABELS
    o1 = [p + q for p in L for q in L]
    o2 = [p + q + r + t for p in L for q in L for r in L for t in L]
    z = sadf.comm(E, sadf.Op(0., *blocks(x, g)), sadf.Op(0., *blocks(y, h)), o1, o2)
    z1, z2 = numpy.zeros((nmo,) * 2), numpy.zeros((nmo,) * 4)
    for k, b in z.o1.items():
        z1[sl[k[0]], sl[k[1]]] = b
    for k, b in z.o2.items():
        z2[sl[k[0]], sl[k[1]], sl[k[2]], sl[k[3]]] = b
    a, b = slice(0, nmo), slice(nmo, 2 * nmo)
    print('comm check: |dz0| %.1e |dz1| %.1e |dz2(ab)| %.1e |dz2(aa)| %.1e |z2| %.1e' % (
        abs(z.c - ref[0]), abs(z1 - ref[1][a, a]).max(), abs(z2 - ref[2][a, b, a, b]).max(),
        abs(z2 - z2.transpose(0, 1, 3, 2) - ref[2][a, a, a, a]).max(), abs(ref[2]).max()),
        flush=True)


def compare(name, atom, basis, ncore, ncas, nel, frozen=(), auxbasis=None, singles1=True,
            singles2=True, df_jk=False):
    kw = dict(singles1=singles1, singles2=singles2)     # oodf defaults are False, sadf True
    mol, C, w = setup(atom, basis, ncore, ncas, nel)
    t0 = time.time()
    df = Downfold(mol, C, ncore, ncas, nel)
    if len(frozen):
        df.frozen_idx = numpy.asarray(frozen)
    c, h, v, _ = build3(df, w, 1., **kw)
    t_old = time.time() - t0
    c0, h1o, g2o, err = spinfree(c, h, v, ncas)
    e_old = ActiveSpace(ncas, (nel // 2, nel // 2)).solve(c, h, v)[0]
    t0 = time.time()
    c1, h1n, g2n = sadf.build3(mol, C, ncore, ncas, w, 1., frozen=frozen, auxbasis=auxbasis,
                               df_jk=df_jk, **kw)
    t_new = time.time() - t0
    e_new = sadf.fci_singlet(c1, h1n, g2n, ncas, nel)[0]
    print('%-28s nmo %3d  |dc| %.1e |dh| %.1e |dg| %.1e  E_old %.10f E_new %.10f  dE %+.1e'
          '  asym(g) %.1e  spin err %.0e  t_old %.1fs t_new %.1fs' % (
              name, C.shape[1], abs(c1 - c0), abs(h1n - h1o).max(), abs(g2n - g2o).max(), e_old,
              e_new, e_new - e_old, abs(g2n - g2n.transpose(1, 0, 2, 3)).max(), err, t_old, t_new),
          flush=True)


def check_lazy(name, atom, basis, ncore, ncas, nel, frozen=(), auxbasis=None):
    '''(vv|vv)-type blocks contracted in slices (block_mb tiny: every block lazy) vs stored.'''
    mol, C, w = setup(atom, basis, ncore, ncas, nel)
    t0 = time.time()
    ref = sadf.build3(mol, C, ncore, ncas, w, frozen=frozen, auxbasis=auxbasis)
    t1 = time.time()
    new = sadf.build3(mol, C, ncore, ncas, w, frozen=frozen, auxbasis=auxbasis, block_mb=1e-4)
    t2 = time.time()
    print('%-28s sliced vs stored: |dc| %.1e |dh| %.1e |dg| %.1e  t %.1fs / %.1fs' % (
        name, abs(new[0] - ref[0]), abs(new[1] - ref[1]).max(), abs(new[2] - ref[2]).max(),
        t1 - t0, t2 - t1), flush=True)


def check_triplet(name, atom, basis, ncore, ncas, nel, frozen=()):
    '''Lowest triplet of the spin-free sadf H_eff (fci_state, Ms = 1) vs the spin-orbital oodf
    H_eff (ActiveSpace, Ms = 0 sector, S = 1).'''
    kw = dict(singles1=True, singles2=True)
    mol, C, w = setup(atom, basis, ncore, ncas, nel)
    df = Downfold(mol, C, ncore, ncas, nel)
    if len(frozen):
        df.frozen_idx = numpy.asarray(frozen)
    c, h, v, _ = build3(df, w, 1., **kw)
    e_old = ActiveSpace(ncas, (nel // 2, nel // 2)).solve(c, h, v, target_s=1)[0]
    e_new = sadf.fci_state(*sadf.build3(mol, C, ncore, ncas, w, 1., frozen=frozen, **kw), ncas,
                           nel, spin=2)[0]
    print('%-28s triplet E_old %.10f E_new %.10f dE %+.1e' % (name, e_old, e_new, e_new - e_old),
          flush=True)


if __name__ == '__main__':
    check_comm()
    check_triplet('H2O/6-31G (4,4) fz1', H2O, '6-31g', 3, 4, 4, frozen=[0])
    check_triplet('H6/6-31G (6,6) R=2.0', hchain(2.0), '6-31g', 0, 6, 6)
    check_lazy('N2/6-31G (6,6) fz2', N2, '6-31g', 4, 6, 6, frozen=[0, 1])
    check_lazy('N2/6-31G (6,6) fz2 DF', N2, '6-31g', 4, 6, 6, frozen=[0, 1], auxbasis='cc-pvdz-ri')
    compare('H2O/6-31G (4,4) fz1', H2O, '6-31g', 3, 4, 4, frozen=[0])
    compare('H2O/6-31G (4,4) fz1 no S', H2O, '6-31g', 3, 4, 4, frozen=[0],
            singles1=False, singles2=False)
    compare('H2O/6-31G (4,4) fz1 S1 only', H2O, '6-31g', 3, 4, 4, frozen=[0], singles2=False)
    compare('H2O/6-31G (4,4) no fz', H2O, '6-31g', 3, 4, 4)
    compare('N2/6-31G (6,6) fz2', N2, '6-31g', 4, 6, 6, frozen=[0, 1])
    compare('H6/6-31G (6,6) R=2.0', hchain(2.0), '6-31g', 0, 6, 6)
    compare('H6/6-31G (6,6) R=2.0 DF', hchain(2.0), '6-31g', 0, 6, 6, auxbasis='cc-pvdz-ri')
    if len(sys.argv) > 1 and sys.argv[1] == 'big':
        compare('H6/cc-pVDZ (6,6) R=2.0', hchain(2.0), 'cc-pvdz', 0, 6, 6)
        compare('H6/cc-pVDZ (6,6) R=2.0 DF', hchain(2.0), 'cc-pvdz', 0, 6, 6,
                auxbasis='cc-pvdz-ri')
        compare('H6/cc-pVDZ (6,6) R=2.0 DF+JK', hchain(2.0), 'cc-pvdz', 0, 6, 6,
                auxbasis='cc-pvdz-ri', df_jk=True)
        compare('N2/cc-pVDZ (6,6) fz2', N2, 'cc-pvdz', 4, 6, 6, frozen=[0, 1])
        compare('N2/cc-pVDZ (6,6) fz2 DF', N2, 'cc-pvdz', 4, 6, 6, frozen=[0, 1],
                auxbasis='cc-pvdz-ri')
