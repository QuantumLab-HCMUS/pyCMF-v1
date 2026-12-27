'''Laplace-DF opposite-spin energy against PySCF DF-MP2.'''

import numpy
import pytest
from pyscf.mp import dfmp2, dfump2

import pycmf
from pycmf.mol import laplace


@pytest.mark.parametrize('xmin,xmax', [(0.5, 5.), (0.3, 30.), (1.4, 90.)])
def test_quadrature(xmin, xmax):
    t, w, err = laplace.laplace_quadrature(xmin, xmax, 8)
    x = numpy.exp(numpy.linspace(numpy.log(xmin), numpy.log(xmax), 1000))
    rel = abs(numpy.exp(-numpy.outer(x, t)) @ w * x - 1).max()
    assert rel < 2e-4 and abs(rel - err) < 1e-4


@pytest.mark.parametrize('n,tol', [(6, 1.5e-4), (8, 4e-6), (10, 1e-7)])
def test_quadrature_minimax(n, tol):
    '''Minimax quality on [1, 42]: the former least-squares fit gave 2e-4, 3e-5, 8e-6.'''
    t, w, err = laplace.laplace_quadrature(1.2, 50.4, n)
    x = numpy.exp(numpy.linspace(numpy.log(1.2), numpy.log(50.4), 20000))
    rel = numpy.exp(-numpy.outer(x, t)) @ w * x - 1
    assert abs(rel).max() < tol and abs(abs(rel).max() - err) < .1 * err
    assert (w > 0).all() and (numpy.diff(t) > 0).all()
    # the error equioscillates: 2n+1 alternating extrema of about equal size
    pts, _ = laplace._quad_extrema(t * 1.2, w * 1.2, 42., n)
    assert len(pts) == 2 * n + 1


@pytest.mark.parametrize('name,kind', [('h2o', 'rhf'), ('oh', 'uhf')])
def test_os_energy_matches_dfmp2(mf_cache, name, kind):
    mf = mf_cache(name, kind, df=True)
    ref = (dfmp2.DFMP2 if kind == 'rhf' else dfump2.DFUMP2)(mf)
    ref.with_df = mf.with_df
    ref.verbose = 0
    ref.kernel()
    m = pycmf.O2BMP2(mf, c_os=1.2, max_cycle=1)
    m.verbose = 0
    m.kernel()
    # the fitted quadrature depends slightly on the SciPy version:
    # 6e-10 to 2e-8 Ha with 10 points for these molecules (SciPy 1.13-1.18)
    e_os = laplace.sos_mp2_energy(m, c_os=1.)
    assert abs(e_os - ref.e_corr_os) < 1e-7
    assert abs(laplace.sos_mp2_energy(m, c_os=1., nquad=8) - ref.e_corr_os) < 2e-7
    # first O2BMP2 cycle with amplitudes scaled by c: (2c - c^2) E_os
    assert abs(m.e_corr - (2 * 1.2 - 1.2**2) * e_os) < 1e-7
    # before kernel(): starting orbitals
    m0 = pycmf.O2BMP2(mf, c_os=1.2)
    assert abs(laplace.sos_mp2_energy(m0) - 1.2 * ref.e_corr_os) < 2e-7


def test_needs_density_fitting(mf_cache):
    with pytest.raises(RuntimeError):
        laplace.sos_mp2_energy(pycmf.O2BMP2(mf_cache('h2o', 'rhf'), c_os=1.2))


@pytest.mark.parametrize('name,kind,kw', [
    ('h2o', 'rhf', {}),
    ('h2o', 'rhf', {'frozen': 1, 'level_shift': .2}),
    ('h2o', 'rhf', {'bch_order': 1}),
    ('oh', 'uhf', {}),
])
def test_scf_loop_matches_amplitudes(mf_cache, name, kind, kw):
    '''O2BMP2 with laplace=True against the amplitude-based loop.'''
    mf = mf_cache(name, kind, df=True)
    out = []
    for lap in (False, True):
        m = pycmf.O2BMP2(mf, c_os=1.2, laplace=lap, **kw)
        m.verbose = 0
        m.kernel()
        assert m.converged
        out.append((m.e_tot, numpy.asarray(m.mo_energy),
                    numpy.asarray(m.make_rdm1(correlated=True))))
    assert abs(out[1][0] - out[0][0]) < 1e-7
    assert abs(out[1][1] - out[0][1]).max() < 1e-6
    assert abs(out[1][2] - out[0][2]).max() < 1e-6


def test_scf_loop_checks(mf_cache):
    with pytest.raises(RuntimeError):
        pycmf.O2BMP2(mf_cache('h2o', 'rhf'), c_os=1.2, laplace=True).kernel()
    with pytest.raises(NotImplementedError):
        pycmf.OBMP2(mf_cache('h2o', 'rhf', df=True), laplace=True).kernel()


def test_scf_loop_fallback_without_stored_factors(mf_cache):
    '''With little memory the factors are rebuilt for every batch of points.'''
    mf = mf_cache('oh', 'uhf', df=True)
    e = []
    for mem in (4000, 1):
        m = pycmf.O2BMP2(mf, c_os=1.2, laplace=True, max_memory=mem, conv_tol=1e-11)
        m.verbose = 0
        e.append(m.kernel())
    assert abs(e[1] - e[0]) < 1e-10
    assert all(numpy.isfinite(e))


@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
def test_natural_aux(mf_cache, kind):
    '''laplace_naf: truncated auxiliary basis in the Laplace factors.'''
    mf = mf_cache('h2o' if kind == 'rhf' else 'oh', kind, df=True)
    m = pycmf.O2BMP2(mf, c_os=1.2, laplace=True)
    ch = m._init_orbitals()
    ref = m.build(*ch)
    for naf, tol in ((1e-12, 1e-12), (1e-6, 1e-7)):
        m.laplace_naf = naf
        im = m.build(*ch)
        assert abs(im.e_tot - ref.e_tot) < tol
        assert max(abs(a - b).max() for a, b in zip(im.v, ref.v)) < 10 * tol
    m.laplace_naf = 1e-6
    m.verbose = 0
    assert m.kernel() and m.converged


@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
def test_o2bdh(mf_cache, kind):
    '''O2BDH (restricted and unrestricted) with laplace=True.'''
    mf = mf_cache('h2o' if kind == 'rhf' else 'oh', kind, df=True)
    out = []
    for lap in (False, True):
        m = pycmf.O2BDH(mf, c_os=1.2, laplace=lap, conv_tol=1e-10)
        m.verbose = 0
        m.kernel()
        assert m.converged
        out.append((m.e_tot, numpy.asarray(m.make_rdm1(correlated=True))))
    assert abs(out[1][0] - out[0][0]) < 1e-7
    assert abs(out[1][1] - out[0][1]).max() < 1e-6
    with pytest.raises(NotImplementedError):
        pycmf.OBDH(mf, laplace=True).kernel()


def test_obdf_after_laplace_loop(mf_cache):
    '''Downfolding builds the amplitudes once on the converged orbitals.'''
    from pycmf.downfold.obdf import OBDF
    mf = mf_cache('h2o', 'rhf', df=True)
    h = []
    for lap in (False, True):
        m = pycmf.O2BMP2(mf, c_os=1.2, laplace=lap, conv_tol=1e-10)
        m.verbose = 0
        m.kernel()
        ham = OBDF(m, 4, 4)
        ham.verbose = 0
        h.append((ham.get_h1eff()[1], ham.kernel()))
        assert m.laplace == lap
    # the phases of the active orbitals are arbitrary: compare invariants
    assert abs(h[1][0] - h[0][0]) < 1e-6
    assert abs(h[1][1] - h[0][1]) < 1e-6


@pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')
def test_oodh_lagrangian_matches_amplitudes(mf_cache):
    '''Energy, gamma (as derivative of the Laplace energy) and w of OO-DH.'''
    from pycmf.mol import oodh
    mf = mf_cache('oh', 'uhf', df=True)
    m = pycmf.OODH(mf, c_os=1.3, c_ss=0.)
    mo_e, mo_c, nocc = m._init_orbitals()
    fock = m.ks_terms(mo_c, nocc)[1]
    e_sc, c_sc = [], []
    for c, f, n in zip(mo_c, fock, nocc):
        e, u = oodh._semicanonical(c.T.dot(f).dot(c), n)
        e_sc.append(e)
        c_sc.append(c.dot(u))
    ints = oodh._Blocks(m, [(c[:, :n], c[:, n:]) for c, n in zip(c_sc, nocc)])
    ref = oodh.mp2_lagrangian(ints, e_sc, nocc, 1.3, 0.)
    for nquad, tol in ((10, 1e-6), (14, 1e-7)):
        e_ss, e_os, gamma, w = laplace.os_lagrangian(ints._b, e_sc, nocc, 1.3, nquad, 0)
        assert e_ss == 0 and abs(e_os - ref[1]) < tol
        for s in range(2):
            assert abs(gamma[s][0] - ref[2][s][0]).max() < tol
            assert abs(gamma[s][1] - ref[2][s][1]).max() < tol
            assert abs(w[s] - ref[3][s]).max() < tol


@pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')
def test_oodh_gradient_is_exact(mf_cache):
    '''2 fbar_ai is the derivative of the Laplace OO-DH energy.'''
    import scipy.linalg
    mf = mf_cache('oh', 'uhf', df=True)
    m = pycmf.OODH(mf, c_os=1.3, c_ss=0., laplace=True)
    m.verbose = 0
    mo_e, mo_c, nocc = m._init_orbitals()

    def rotate(c, x, n):
        k = numpy.zeros((c.shape[1],) * 2)
        k[n:, :n] = x
        k[:n, n:] = -x.T
        return c.dot(scipy.linalg.expm(k))

    rng = numpy.random.default_rng(1)
    mo_c = [rotate(c, .05 * rng.standard_normal((c.shape[1] - n, n)), n)
            for c, n in zip(mo_c, nocc)]
    im = m.build(mo_e, mo_c, nocc)
    h = 1e-4
    for s, n in enumerate(nocc):
        nvir = mo_c[s].shape[1] - n
        for a, i in [(0, 0), (1, n - 1), (nvir - 1, 1)]:
            e = []
            for d in (h, -h):
                x = numpy.zeros((nvir, n))
                x[a, i] = d
                c = list(mo_c)
                c[s] = rotate(mo_c[s], x, n)
                e.append(m.build(mo_e, c, nocc).e_tot)
            fd = (e[0] - e[1]) / (2 * h)
            assert abs(2 * im.fock_mo[s][n + a, i] - fd) < 1e-7


@pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')
def test_oodh_loop_matches_amplitudes(mf_cache):
    mf = mf_cache('oh', 'uhf', df=True)
    out = []
    for lap in (False, True):
        m = pycmf.OODH(mf, c_os=1.3, c_ss=0., laplace=lap, conv_tol=1e-10)
        m.verbose = 0
        m.kernel()
        assert m.converged
        out.append((m.e_tot, m.e_dh, numpy.asarray(m.make_rdm1(correlated=True))))
    assert abs(out[1][0] - out[0][0]) < 1e-7
    assert abs(out[1][1] - out[0][1]) < 1e-7
    assert abs(out[1][2] - out[0][2]).max() < 1e-6
    with pytest.raises(NotImplementedError):
        pycmf.OODH(mf, laplace=True).kernel()
    with pytest.raises(RuntimeError):
        pycmf.OODH(mf_cache('oh'), c_ss=0., laplace=True).kernel()


@pytest.mark.parametrize('hole,particle', [(0, 5), (4, 5)])
@pytest.mark.parametrize('kw', [{}, {'laplace_split': True}, {'laplace_split': True, 'bch_order': 1},
                                {'laplace_split': True, 'frozen': 1}])
def test_split_non_aufbau(mf_cache, hole, particle, kw):
    '''Non-Aufbau determinants of H2O: the O1s hole has positive
    denominators, which the split treats explicitly; the HOMO->LUMO state
    is checked with the split forced.'''
    from pycmf.mol import excited
    if hole == 0 and 'frozen' in kw:
        pytest.skip('the frozen orbital would be the core hole')
    mfx = excited.mom_excitation(mf_cache('h2o', 'rhf', df=True), hole, particle, spin=0)
    out = []
    for lap in (False, True):
        m = pycmf.O2BMP2(mfx, c_os=1.2, occupation='imom').density_fit()
        m.verbose = 0
        m.conv_tol = 1e-11
        m.laplace = lap
        m.laplace_nquad = 10
        for k, v in kw.items():
            if lap or k != 'laplace_split':
                setattr(m, k, v)
        m.kernel()
        assert m.converged
        out.append(m.e_tot)
    assert abs(out[1] - out[0]) < 1e-8


def test_special_pairs():
    e = [numpy.array([-20.6, -1.3, -0.7, -0.6, 0.1, -20.5, 0.3, 0.5])]
    m = laplace.special_pairs(e, [5], [0])[0]
    # core hole: one special virtual (5 pairs) rather than five occupied
    assert m[:, 0].all() and not m[:, 1:].any()
    e = [numpy.array([-1.0, 0.5, 0.2, 0.3, 0.4, 0.9])]
    m = laplace.special_pairs(e, [2], [0])[0]
    # high particle: one special occupied (4 pairs) rather than three virtuals
    assert m[1].all() and not m[0].any()
    # frozen core orbitals are never special; Aufbau: nothing is special
    m = laplace.special_pairs(e, [2], [1])[0]
    assert not m[0].any()
    assert not laplace.special_pairs([numpy.array([-1., -.5, .2, .4])], [2])[0].any()
