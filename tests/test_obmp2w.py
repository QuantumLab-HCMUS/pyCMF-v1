'''OBMP2+W: the term 1/2 [[W, A], A]_1 (pycmf.mol.bch_w).

The working equations are compared with the operators themselves, built as
matrices in the Fock space of a few spin orbitals from random integrals and
amplitudes.  At least two occupied and two virtual orbitals of one spin are
needed: several index errors are invisible in smaller systems such as H2.
'''
import itertools
import types

import numpy
import pytest
import scipy.sparse as sp

import pycmf
from pycmf.mol import bch_w
from pycmf.mol.obmp2 import OBLCCD, OBMP2W
from pycmf.mol.obdh import ROOBDH
from pycmf.mol.roobmp2 import ROOBLCCD


def _annihilators(n):
    one, z = sp.identity(2, format='csr'), sp.csr_matrix(numpy.diag([1., -1.]))
    a = sp.csr_matrix([[0., 1.], [0., 0.]])
    out = []
    for k in range(n):
        m = sp.identity(1, format='csr')
        for j in range(n):
            m = sp.kron(m, z if j < k else a if j == k else one, format='csr')
        out.append(m)
    return out


def _exact(g, t, nocc, nmo):
    '''One-body part (per spin) and expectation value of 1/2 [[W,A],A].

    g[x, y] = (pq|rs); t[x, y] = tbar[i,a,j,b]; spin orbitals are ordered as
    (p, alpha), (p, beta) -> 2p + spin.
    '''
    nso = 2 * nmo
    ann = _annihilators(nso)
    cre = [x.T.tocsr() for x in ann]
    spins = (0, 1)
    eye = sp.identity(2**nso, format='csr')
    phi = numpy.zeros(2**nso)
    phi[0] = 1
    for x in spins:
        for i in range(nocc[x]):
            phi = cre[2 * i + x] @ phi
    occ = {2 * i + x for x in spins for i in range(nocc[x])}

    w = sp.csr_matrix(eye.shape)
    pairs = list(itertools.product(range(nmo), repeat=2))
    for x, y in itertools.product(spins, repeat=2):
        for p, q in pairs:
            inner = sp.csr_matrix(eye.shape)
            for r, s in pairs:
                inner = inner + g[x, y][p, q, r, s] * (cre[2 * r + y] @ ann[2 * s + y])
            w = w + .5 * cre[2 * p + x] @ inner @ ann[2 * q + x]
    for x in spins:      # normal order with respect to phi
        veff = -numpy.einsum('piiq->pq', g[x, x][:, :nocc[x], :nocc[x], :])
        for y in spins:
            veff += numpy.einsum('pqii->pq', g[x, y][:, :, :nocc[y], :nocc[y]])
        for p, q in pairs:
            w = w - veff[p, q] * cre[2 * p + x] @ ann[2 * q + x]
    w = w - (phi @ (w @ phi)) * eye

    t2 = sp.csr_matrix(eye.shape)
    for x, y in itertools.product(spins, repeat=2):
        fac = .25 if x == y else .5
        for i, a, j, b in itertools.product(range(nocc[x]), range(nmo - nocc[x]),
                                            range(nocc[y]), range(nmo - nocc[y])):
            t2 = t2 + fac * t[x, y][i, a, j, b] * (
                cre[2 * (nocc[x] + a) + x] @ ann[2 * i + x] @
                cre[2 * (nocc[y] + b) + y] @ ann[2 * j + y])
    a2 = t2 - t2.T
    op = w @ a2 - a2 @ w
    op = .5 * (op @ a2 - a2 @ op)
    e = phi @ (op @ phi)
    v = []
    for x in spins:
        f = numpy.zeros((nmo, nmo))
        for p, q in pairs:
            i, j = 2 * p + x, 2 * q + x
            if i in occ and j in occ:
                f[p, q] = (p == q) * e - (ann[j] @ phi) @ (op @ (ann[i] @ phi))
            elif i not in occ and j not in occ:
                f[p, q] = (cre[i] @ phi) @ (op @ (cre[j] @ phi)) - (p == q) * e
            elif j in occ:
                f[p, q] = (cre[i] @ (ann[j] @ phi)) @ (op @ phi)
            else:
                f[p, q] = phi @ (op @ (cre[j] @ (ann[i] @ phi)))
        v.append(f)
    return e, v


def _random(nocc, nmo, restricted, seed):
    rng = numpy.random.default_rng(seed)
    b = [rng.normal(size=(5, nmo, nmo)) for _ in range(2)]
    b = [x + x.transpose(0, 2, 1) for x in b]
    if restricted:
        b[1] = b[0]
    sign = numpy.array([1, -1, 1, 1, -1])
    g = {(x, y): .1 * numpy.einsum('l,lpq,lrs->pqrs', sign, b[x], b[y])
         for x in (0, 1) for y in (0, 1)}
    nv = [nmo - n for n in nocc]
    t_ss = []
    for x in (0, 1):
        t = rng.normal(size=(nocc[x], nv[x], nocc[x], nv[x]))
        t_ss.append(t + t.transpose(2, 3, 0, 1))
    t_os = rng.normal(size=(nocc[0], nv[0], nocc[1], nv[1]))
    if restricted:
        t_os = t_os + t_os.transpose(2, 3, 0, 1)
        blocks = [(0, 0, t_ss[0], True), (0, 0, t_os, False)]
        t_ss[1] = t_ss[0]
    else:
        blocks = [(0, 0, t_ss[0], True), (1, 1, t_ss[1], True), (0, 1, t_os, False),
                  (1, 0, t_os.transpose(2, 3, 0, 1), False)]
    tbar = {(x, x): t_ss[x] - t_ss[x].transpose(0, 3, 2, 1) for x in (0, 1)}
    tbar[0, 1], tbar[1, 0] = t_os, t_os.transpose(2, 3, 0, 1)
    return g, tbar, blocks


@pytest.mark.parametrize('nocc,nmo,restricted', [
    ((1, 1), 2, True), ((2, 2), 4, True), ((1, 1), 4, True), ((3, 3), 4, True),
    ((2, 2), 4, False), ((2, 1), 4, False), ((1, 2), 4, False), ((3, 1), 4, False)])
def test_matches_fock_space_operators(nocc, nmo, restricted):
    g, tbar, blocks = _random(nocc, nmo, restricted, 7)
    e, f = _exact(g, tbar, nocc, nmo)
    nchan = 1 if restricted else 2
    ints = types.SimpleNamespace(nmo=[nmo] * nchan, full=lambda x, y: g[x, y])
    occ = list(nocc[:nchan])
    v, c0, e_w = bch_w.second_order_w(ints, blocks, occ, weight=3 - nchan)
    scale = max(abs(x).max() for x in f)
    assert scale > 1e-2
    assert abs(e_w - e) < 1e-11 * scale
    for x in range(nchan):
        assert abs(v[x] - f[x]).max() < 1e-11 * scale
    trace = sum(numpy.trace(v[x][:n, :n]) for x, n in enumerate(occ))
    assert abs(c0 + (3 - nchan) * trace - e) < 1e-11 * scale


def _mp3_correction(mf):
    '''Spin-orbital E(3) of a UHF reference.'''
    from pyscf import ao2mo
    nmo = mf.mo_coeff[0].shape[1]
    g = numpy.zeros((2 * nmo,) * 4)
    for x in (0, 1):
        for y in (0, 1):
            cx, cy = mf.mo_coeff[x], mf.mo_coeff[y]
            g[x::2, x::2, y::2, y::2] = ao2mo.general(
                mf._eri, (cx, cx, cy, cy), compact=False).reshape((nmo,) * 4)
    g = g.transpose(0, 2, 1, 3)
    g = g - g.transpose(0, 1, 3, 2)
    e, occ = numpy.zeros(2 * nmo), numpy.zeros(2 * nmo, dtype=bool)
    for x in (0, 1):
        e[x::2], occ[x::2] = mf.mo_energy[x], mf.mo_occ[x] > 0
    o, u = numpy.where(occ)[0], numpy.where(~occ)[0]
    eo, ev = e[o], e[u]
    d = (eo[:, None, None, None] + eo[None, :, None, None]
         - ev[None, None, :, None] - ev[None, None, None, :])
    t = g[numpy.ix_(o, o, u, u)] / d

    def ein(*a):
        return numpy.einsum(*a, optimize=True)
    return (ein('ijab,abcd,ijcd', t, g[numpy.ix_(u, u, u, u)], t) / 8
            + ein('ijab,klij,klab', t, g[numpy.ix_(o, o, o, o)], t) / 8
            + ein('ijab,kbcj,ikac', t, g[numpy.ix_(o, u, u, o)], t))


@pytest.mark.parametrize('name', ['lih', 'h2o', 'oh', 'ch2'])
def test_first_cycle_is_mp3(mf_cache, name):
    mf = mf_cache(name)
    e2 = pycmf.OBMP2(mf, max_cycle=1).run().e_tot
    e3 = _mp3_correction(mf)
    assert abs(OBMP2W(mf, max_cycle=1).run().e_tot - e2 - e3) < 1e-9
    assert abs(OBMP2W(mf, c_w=.5, max_cycle=1).run().e_tot - e2 - .5 * e3) < 1e-9


# correlation energies of the closed-shell 40-term code (OBMP2_W.py) after the
# correction of its terms 18 and 29, plain iteration
REF_40 = {'h2': -0.0553440, 'lih': -0.0165330}


def test_corrected_closed_shell_code():
    from pyscf import gto, scf
    for name, atom, basis in (('h2', 'H 0 0 0; H 0 0 1.8', 'cc-pvdz'),
                              ('lih', 'Li 0 0 0; H 0 0 1.6', '6-31g')):
        mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1e-12)
        assert abs(OBMP2W(mf).run().e_corr - REF_40[name]) < 1e-6


def test_restricted_equals_unrestricted(mf_cache):
    r = OBMP2W(mf_cache('h2o', 'rhf'), conv_tol=1e-10).run()
    u = OBMP2W(mf_cache('h2o', 'uhf'), conv_tol=1e-10).run()
    assert r.converged and u.converged
    assert abs(r.e_tot - u.e_tot) < 1e-8
    f = r.get_fock()
    assert abs(f - numpy.diag(r.mo_energy)).max() < 1e-4


def test_zero_weight_is_obmp2(mf_cache):
    mf = mf_cache('oh')
    assert abs(OBMP2W(mf, c_w=0.).run().e_tot - pycmf.OBMP2(mf).run().e_tot) < 1e-11


def test_density_fitting(mf_cache):
    mf = mf_cache('h2o', 'rhf')
    assert abs(OBMP2W(mf).density_fit().run().e_tot - OBMP2W(mf).run().e_tot) < 5e-4


def test_opposite_spin_only(mf_cache):
    r = OBMP2W(mf_cache('h2o', 'rhf'), c_os=1.2, c_ss=0., conv_tol=1e-10).run()
    u = OBMP2W(mf_cache('h2o', 'uhf'), c_os=1.2, c_ss=0., conv_tol=1e-10).run()
    assert abs(r.e_tot - u.e_tot) < 1e-8


def test_one_electron_channel_without_amplitudes():
    '''Triplet H2: no beta electron.'''
    from pyscf import gto, scf
    mf = scf.UHF(gto.M(atom='H 0 0 0; H 0 0 1', basis='6-31g', spin=2, verbose=0)).run()
    m = OBMP2W(mf).run()
    assert m.converged


def test_unsupported_combinations(mf_cache):
    mf = mf_cache('oh')
    with pytest.raises(NotImplementedError):
        OBMP2W(mf, bch_order=1).run()
    with pytest.raises(NotImplementedError):
        ROOBDH(mf_cache('oh', 'rohf'), xc='B2PLYP').set(c_w=1.).run()
    with pytest.raises(NotImplementedError):
        pycmf.OBDH(mf, xc='B2PLYP', c_w=1.).run()
    with pytest.raises(NotImplementedError):
        pycmf.OODH(mf, xc='B2PLYP').set(c_w=1.).run()
    m = OBMP2W(mf_cache('h2o', 'rhf')).run()
    with pytest.raises(NotImplementedError):
        pycmf.OBDF(m, 4, 4).build()
    with pytest.raises(NotImplementedError):
        OBLCCD(mf, c_os=1.2, c_ss=0.).run()
    with pytest.raises(RuntimeError):
        OBMP2W(mf).set(max_memory=.1).run()


# ---- stationary amplitudes (OBLCCD), O(N^5) algorithm and ionization potentials

def test_lccd_amplitudes_are_stationary(mf_cache):
    '''The energy of a fixed determinant is stationary in the amplitudes and
    equals the linear coupled-cluster form 1/4 <ij||ab> t.'''
    from pycmf.mol import bch
    for kind, name in (('rhf', 'h2o'), ('uhf', 'oh')):
        m = OBLCCD(mf_cache(name, kind), conv_tol=1e-10).run()
        im = m.get_intermediates(with_amplitudes=True)
        _, c, nocc = m._channels()
        ints = m.ao2mo().update(c, nocc)

        def energy(blocks):
            v, c0, _ = bch.correlation_potential(ints, blocks, im.fock_hf, nocc, 2, m._occ)
            w = bch_w.second_order_w(ints, blocks, nocc, m._occ)[2]
            return c0 + m._occ * sum(numpy.trace(a[:n, :n]) for a, n in zip(v, nocc)) + w
        e0 = energy(im.blocks)
        assert abs(e0 - im.e_corr) < 1e-9
        for h in (1e-2, -1e-2):     # quadratic functional: e(1+h) - e(1) = O(h^2)
            e = energy([(x, y, (1 + h) * t, s) for x, y, t, s in im.blocks])
            assert abs((e - e0) + h**2 * e0) < 1e-8


def test_lccd_is_close_to_ccsd_t(mf_cache):
    from pyscf import cc
    for kind, name in (('rhf', 'h2o'), ('rhf', 'lih'), ('uhf', 'oh'), ('uhf', 'ch2')):
        mf = mf_cache(name, kind)
        mycc = cc.CCSD(mf).run()
        ref = mycc.e_corr + mycc.ccsd_t()
        assert abs(OBLCCD(mf).run().e_corr - ref) < 1.5e-3
        assert abs(pycmf.OBMP2(mf).run().e_corr - ref) > 5e-3


@pytest.mark.parametrize('factory', [OBMP2W, OBLCCD])
@pytest.mark.parametrize('name,kind', [('h2o', 'rhf'), ('oh', 'uhf')])
def test_thc_algorithm(mf_cache, name, kind, factory):
    mf = mf_cache(name, kind)
    a = factory(mf).density_fit().run()
    b = factory(mf, w_alg='exact').density_fit().run()
    assert a._thc is not None and b._thc is None
    assert abs(a.e_tot - b.e_tot) < 1e-6


def test_lccd_restricted_equals_unrestricted(mf_cache):
    r = OBLCCD(mf_cache('h2o', 'rhf'), conv_tol=1e-10).run()
    u = OBLCCD(mf_cache('h2o', 'uhf'), conv_tol=1e-10).run()
    assert abs(r.e_tot - u.e_tot) < 1e-8
    assert abs(r.ip_2h1p()[0][0] - u.ip_2h1p()[0][0][0]) < 1e-6


def test_lccd_frozen_core(mf_cache):
    mf = mf_cache('h2o', 'rhf')
    m = OBLCCD(mf, frozen=1).run()
    assert 0 < m.e_tot - OBLCCD(mf).run().e_tot < 2e-2
    for _, _, t, _ in m.get_intermediates(with_amplitudes=True).blocks:
        assert abs(t[0]).max() == 0 and abs(t[:, :, 0]).max() == 0


def test_lccd_restricted_open_shell(mf_cache):
    '''RO-OBLCCD keeps a spin eigenfunction; for a closed shell it is OBLCCD.'''
    r = ROOBLCCD(mf_cache('h2o', 'rohf'), conv_tol=1e-10).run()
    assert abs(r.e_tot - OBLCCD(mf_cache('h2o', 'rhf'), conv_tol=1e-10).run().e_tot) < 1e-8
    m = ROOBLCCD(mf_cache('oh', 'rohf'), conv_tol=1e-10).run()
    assert m.converged and abs(m.spin_square()[0] - .75) < 1e-8
    u = OBLCCD(mf_cache('oh'), conv_tol=1e-10).run()
    assert 0 < m.e_tot - u.e_tot < 5e-3


@pytest.mark.parametrize('name,kind', [('h2o', 'rhf'), ('nh2', 'uhf')])
def test_ip_2h1p(mf_cache, name, kind):
    from pyscf import cc
    mf = mf_cache(name, kind)
    m = OBLCCD(mf).run()
    e, w = m.ip_2h1p(nroots=2)
    if kind == 'rhf':
        e, w = [e], [w]
    assert w[numpy.argmin([x[0] for x in e])][0] > .9
    c = cc.CCSD(mf).run()
    ref = c.ipccsd(nroots=1)[0]
    ref = min(numpy.ravel(ref))
    assert abs(min(x[0] for x in e) - ref) < .02
    assert abs(numpy.min(m.ip_koopmans()) - ref) > .05


def test_ip_matrix_is_symmetric(mf_cache):
    from pycmf.mol import ip
    m = OBLCCD(mf_cache('oh')).run()
    im = m.get_intermediates(with_amplitudes=True)
    _, c, nocc = m._channels()
    rng = numpy.random.default_rng(0)
    for x in (0, 1):
        a = ip._Matrix(ip._Eris(m, c, nocc), bch_w.spin_tensors(im.blocks, 2), im.fock_mo,
                       im.fock_hf, nocc, [q.shape[1] for q in c], x, 1.)
        u, v = rng.normal(size=(2, a.size))
        assert abs(u.dot(a.matvec(v)) - v.dot(a.matvec(u))) < 1e-9


def test_lccd_orbitals_are_not_stationary(mf_cache):
    '''OBLCCD imposes fbar_ia = 0 (Brillouin condition of the transformed
    Hamiltonian with A fixed), OLCCD dE/dkappa = 0 with A rotating with the
    orbitals.  The two differ by <[H, [A, kappa]]> + ..., whose part linear in
    the amplitudes is 2 sum_kc f_kc t_ikac.  Checked along a random rotation,
    the co-rotating gradient taken by finite differences with fixed amplitudes.'''
    from pycmf.mol import lccd
    from scipy.linalg import expm
    m = OBLCCD(mf_cache('nh2', 'uhf'), conv_tol=1e-10).run()
    mo_energy, c, nocc = m._channels()
    t = m._t_last[0]
    rng = numpy.random.default_rng(1)
    # fix the direction in AO space: MO signs from the eigensolver are arbitrary
    sgn = [numpy.sign(x[abs(x).argmax(0), numpy.arange(x.shape[1])]) for x in c]
    k = [sx[n:, None] * rng.normal(size=(x.shape[1] - n, n)) * sx[None, :n]
         for x, n, sx in zip(c, nocc, sgn)]

    def rotated(h):
        out = []
        for x, n, kx in zip(c, nocc, k):
            big = numpy.zeros((x.shape[1],) * 2)
            big[n:, :n] = h * kx
            big[:n, n:] = -h * kx.T
            out.append(x @ expm(big))
        return out

    def build(lam, h=0.):
        scaled = lccd.Tensors(t.nchan, {key: lam * val for key, val in t.items()})
        m._solve_lccd = lambda *args, **kwargs: scaled
        return m.build(mo_energy, rotated(h), nocc)

    def exact(lam, h=1e-4):     # dE/dh, amplitudes rotating with the orbitals
        return (build(lam, h).e_tot - build(lam, -h).e_tot) / (2 * h)

    def ob(lam):                # the same derivative from fbar_ai
        f = build(lam).fock_mo
        return sum(2 * numpy.vdot(kx, fx[n:, :n]) for kx, fx, n in zip(k, f, nocc))

    fock = build(0.).fock_mo
    lin = sum(2 * numpy.einsum('ai,kc,iakc->', k[x], fock[y][:nocc[y], nocc[y]:], t(x, y))
              for x in (0, 1) for y in (0, 1))
    assert abs(ob(1.)) < 1e-5                        # converged: fbar_ia = 0
    assert abs(exact(1.)) > 1e-4                     # but not stationary
    assert abs(ob(0.) - exact(0.)) < 1e-6            # zeroth order agrees
    diff = (ob(1.) - ob(-1.) - exact(1.) + exact(-1.)) / 2
    assert abs(lin) > 1e-4
    assert abs(diff - lin) < 1e-4 * abs(lin)
