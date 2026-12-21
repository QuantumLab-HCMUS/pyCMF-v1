'''OO-DH with a frozen core (core fixed by F_cj = 0, z-vector gradient) and
with frozen natural virtuals.'''

import numpy
import pytest
import scipy.linalg

import pycmf

pytestmark = pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')


def _canonical_occ(m, mo_c, nocc):
    '''Occupied orbitals that diagonalize the occupied block of the KS Fock
    matrix (the core is then the lowest ones: F_cj = 0).'''
    fock = m.ks_terms(mo_c, nocc)[1]
    out = []
    for c, f, n in zip(mo_c, fock, nocc):
        _, u = scipy.linalg.eigh(c[:, :n].T.dot(f).dot(c[:, :n]))
        c = c.copy()
        c[:, :n] = c[:, :n].dot(u)
        out.append(c)
    return out


def _rotate(c, x, n):
    k = numpy.zeros((c.shape[1],) * 2)
    k[n:, :n] = x
    k[:n, n:] = -x.T
    return c.dot(scipy.linalg.expm(k))


@pytest.mark.parametrize('laplace,c_ss,df', [(False, 1., True), (False, 1., False),
                                             (False, 0., True), (True, 0., True)])
def test_frozen_core_gradient_is_exact(mf_cache, laplace, c_ss, df):
    '''2 fbar_ai is the derivative of the frozen-core energy, whose core is
    the lowest eigenvectors of the occupied Fock block.'''
    mf = mf_cache('oh', 'uhf', df=df)
    m = pycmf.OODH(mf, c_os=1.3, c_ss=c_ss, laplace=laplace, frozen=1)
    m.verbose = 0
    mo_e, mo_c, nocc = m._init_orbitals()
    rng = numpy.random.default_rng(1)
    mo_c = [_rotate(c, .05 * rng.standard_normal((c.shape[1] - n, n)), n)
            for c, n in zip(mo_c, nocc)]
    mo_c = _canonical_occ(m, mo_c, nocc)
    im = m.build(mo_e, mo_c, nocc)

    def energy(c):
        return m.build(mo_e, _canonical_occ(m, c, nocc), nocc).e_tot

    h = 1e-4
    for s, n in enumerate(nocc):
        nvir = mo_c[s].shape[1] - n
        # (a, i) with i the core, an active orbital and the highest occupied
        for a, i in [(0, 0), (1, 1), (nvir - 1, n - 1), (3, 0)]:
            e = []
            for d in (h, -h):
                x = numpy.zeros((nvir, n))
                x[a, i] = d
                c = list(mo_c)
                c[s] = _rotate(mo_c[s], x, n)
                e.append(energy(c))
            fd = (e[0] - e[1]) / (2 * h)
            assert abs(2 * im.fock_mo[s][n + a, i] - fd) < 2e-7, (s, a, i)


def test_frozen_core_converges(mf_cache):
    mf = mf_cache('oh', 'uhf', df=True)
    kw = dict(c_os=1.3, c_ss=0., conv_tol=1e-10, verbose=0)
    e_all = pycmf.OODH(mf, **kw).kernel()
    m = pycmf.OODH(mf, frozen=1, **kw)
    e_fc = m.kernel()
    assert m.converged
    # the core carries no correlation: higher energy, by a core-size amount
    assert 0 < e_fc - e_all < 5e-3
    ml = pycmf.OODH(mf, frozen=1, laplace=True, laplace_nquad=14, **kw)
    assert abs(ml.kernel() - e_fc) < 1e-6
    # at convergence the core-active Fock block vanishes
    mo_e, mo_c, nocc = m._channels()
    fock = m.ks_terms(mo_c, nocc)[1]
    for c, f in zip(mo_c, fock):
        assert abs(c[:, :1].T.dot(f).dot(c[:, 1:nocc[0]])).max() < 1e-5


def test_fno_keeping_every_virtual_is_exact(mf_cache):
    mf = mf_cache('oh', 'uhf', df=True)
    kw = dict(c_os=1.3, c_ss=1., frozen=1, conv_tol=1e-10, verbose=0)
    e_ref = pycmf.OODH(mf, **kw).kernel()
    assert abs(pycmf.OODH(mf, fno_nvir=10**6, **kw).kernel() - e_ref) < 1e-8


@pytest.mark.parametrize('c_ss', [0., 1.])
def test_fno_error_decreases(c_ss):
    from pyscf import gto, scf
    mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
                basis='cc-pvdz', verbose=0)
    mf = scf.UHF(mol).density_fit().run(conv_tol=1e-11)
    kw = dict(c_os=1.3, c_ss=c_ss, frozen=1, conv_tol=1e-9, verbose=0)
    e_ref = pycmf.OODH(mf, **kw).kernel()
    errs, errs_nc = [], []
    for thr in (1e-3, 3e-4):
        m = pycmf.OODH(mf, fno_thresh=thr, **kw)
        errs.append(abs(m.kernel() - e_ref))
        assert m.converged
        errs_nc.append(abs(pycmf.OODH(mf, fno_thresh=thr, fno_correct=False, **kw).kernel()
                           - e_ref))
    # 19 virtuals; 9 and about 16 kept.  The dE2 correction removes most of
    # the truncation error (5e-6 Ha against 7e-3 Ha with 9 virtuals)
    assert errs_nc[0] > errs_nc[1]
    assert all(a < .01 * b for a, b in zip(errs, errs_nc))
    assert errs[0] < 2e-5


def test_unsupported(mf_cache):
    mf = mf_cache('oh', 'uhf', df=True)
    with pytest.raises(NotImplementedError):
        pycmf.OODH(mf, c_ss=0., laplace=True, fno_nvir=5, verbose=0).kernel()
    with pytest.raises(NotImplementedError):
        pycmf.OODH(mf, frozen=1, solver='gdm', verbose=0).kernel()
