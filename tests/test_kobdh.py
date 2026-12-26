'''k-point one-body double hybrids (experimental).

Limits: the Kohn-Sham part is PySCF's KRKS on the same grid and density;
a_c = 0 is the self-consistent hybrid KRKS; the functional 'HF' with a_c = 1
is KOBMP2.
'''

import io

import numpy
import pytest
from pyscf.pbc import dft, gto, scf

from pycmf.pbc import KO2BDH, KOBDH, KOBMP2

pytestmark = pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')

A0 = 3.5668


def diamond():
    return gto.M(atom='C 0 0 0; C %.10f %.10f %.10f' % (A0 / 4, A0 / 4, A0 / 4),
                 a=[[0, A0 / 2, A0 / 2], [A0 / 2, 0, A0 / 2], [A0 / 2, A0 / 2, 0]],
                 basis='gth-szv', pseudo='gth-pade', verbose=0)


@pytest.fixture(scope='module', params=[None, 'ewald'])
def kmf(request):
    cell = diamond()
    mf = scf.KRHF(cell, cell.make_kpts([2, 2, 2]), exxdiv=request.param).density_fit()
    mf.conv_tol = 1e-12
    mf.kernel()
    return mf


def _krks(mf, xc, grids):
    ks = dft.KRKS(mf.cell, mf.kpts, exxdiv=mf.exxdiv).density_fit()
    ks.with_df = mf.with_df
    ks.xc = xc
    ks.grids = grids
    ks.conv_tol = 1e-12
    return ks


def test_functional_string():
    mf = scf.KRHF(diamond(), numpy.zeros((1, 3)))
    mp = KOBDH(mf, xc='B2GP-PLYP')
    assert (mp.ax, mp.ac) == (0.65, 0.36)
    assert mp.get_xc() == '0.65*HF + 0.35*B88, 0.64*LYP'
    with pytest.raises(ValueError):
        KO2BDH(mf)


@pytest.mark.parametrize('xc', ['B2PLYP', 'PBE0-DH'])
def test_reference_is_krks(kmf, xc):
    mp = KOBDH(kmf, xc=xc)
    ks = _krks(kmf, mp.get_xc(), mp.grids)
    dm = numpy.asarray(kmf.make_rdm1())
    h1e = numpy.asarray(kmf.get_hcore())
    vks = ks.get_veff(kmf.cell, dm)
    e_ks = ks.energy_tot(dm, h1e, vks)
    vj, vk = kmf.get_jk(kmf.cell, dm)
    f, e, ac = mp.get_reference(dm, h1e, numpy.asarray(vj), numpy.asarray(vk), None, None)
    assert abs(e - e_ks) < 1e-10
    assert abs(f - (h1e + vks)).max() < 1e-10
    assert ac == mp.ac


def test_zero_ac_is_hybrid_krks(kmf):
    mp = KOBDH(kmf, xc='B2PLYP', ac=0.)
    mp.conv_tol = 1e-11
    mp.kernel()
    ks = _krks(kmf, mp.get_xc(), mp.grids)
    ks.kernel()
    assert mp.converged
    assert abs(mp.e_tot - ks.e_tot) < 1e-9
    assert abs(mp.e_corr) < 1e-14
    gap_ks = min(e[4:].min() for e in ks.mo_energy) - max(e[:4].max() for e in ks.mo_energy)
    assert abs(mp.band_gap() - gap_ks) < 1e-7


def test_hf_functional_is_kobmp2(kmf):
    ref = KOBMP2(kmf)
    ref.conv_tol = 1e-10
    ref.kernel()
    mp = KOBDH(kmf, xc='HF', ac=1.)
    mp.conv_tol = 1e-10
    mp.kernel()
    assert abs(mp.e_tot - ref.e_tot) < 1e-10
    assert abs(mp.band_gap() - ref.band_gap()) < 1e-9


def test_symmetry_and_krks_start(kmf):
    '''k-point symmetry on/off; a KRKS object as the starting point gives the
    same self-consistent solution.'''
    res = []
    for sym in (True, False):
        mp = KOBDH(kmf, xc='PBE0-DH', kpt_symmetry=sym)
        mp.conv_tol = 1e-11
        res.append((mp.kernel(), mp.band_gap()))
    ks = _krks(kmf, 'PBE0', KOBDH(kmf).grids)
    ks.kernel()
    mp = KOBDH(ks, xc='PBE0-DH')
    mp.conv_tol = 1e-11
    mp.verbose = 4
    mp.stdout = io.StringIO()
    res.append((mp.kernel(), mp.band_gap()))
    assert 'E(KROBDH)' in mp.stdout.getvalue()
    assert mp.converged
    for e, g in res[1:]:
        assert abs(e - res[0][0]) < 1e-8
        assert abs(g - res[0][1]) < 1e-6
    # a_c E_c of the double hybrid
    assert mp.e_corr < 0 and abs(mp.e_tot - mp.e_ref - mp.e_corr) < 1e-12


def test_ko2bdh_and_self_energy(kmf):
    from pycmf.pbc import kqp
    mp = KO2BDH(kmf, c_os=1.2, xc='B2PLYP')
    mp.conv_tol = 1e-9
    mp.kernel()
    assert (mp.c_os, mp.c_ss) == (1.2, 0.)
    se = mp.self_energy(nocc=1, nvir=1)
    raw = KOBMP2.self_energy(mp, nocc=1, nvir=1)
    for s, r in zip(se, raw):
        if s is not None:
            for x in ('A0', 'B0', 'dA', 'dB'):
                assert abs(s[x] - mp.ac * r[x]).max() < 1e-14
    e_qp, _ = kqp.quasiparticle(se, 'static')
    gap = kqp.gaps(se, e_qp)[1]
    assert gap < mp.band_gap()


def test_ao_cache(kmf):
    '''The AO values kept on the grid between cycles change nothing; a cache
    too small for them falls back to PySCF's integrator.'''
    res = []
    for cache, mb in ((False, None), (True, None), (True, 1e-3)):
        mp = KOBDH(kmf, xc='PBE0-DH')
        mp.cache_ao, mp.cache_ao_mb = cache, mb
        mp.conv_tol = 1e-10
        mp.kernel()
        ni = mp._cache.get('numint')
        res.append((mp.e_tot, numpy.hstack(mp.mo_energy), ni))
    assert res[0][2] is None
    assert len(res[1][2]._ao_cache) == 1
    assert not res[2][2].__dict__.get('_ao_cache')
    for e, eps, _ in res[1:]:
        assert abs(e - res[0][0]) < 1e-12
        assert abs(eps - res[0][1]).max() < 1e-12


RSH_XC = '0.5*SR_HF(0.3) + 0.2*LR_HF(0.3) + 0.8*PBE + -0.3*HJS_PBE, 0.875*PBE'


def test_range_separated_ks_part(kmf):
    '''Range-separated exchange in the Kohn-Sham part: a_c = 0 is PySCF's
    KRKS with the same functional.'''
    mp = KOBDH(kmf, xc=RSH_XC, ac=0.)
    mp.conv_tol = 1e-11
    mp.kernel()
    ks = _krks(kmf, mp.get_xc(), mp.grids)
    ks.kernel()
    assert mp.converged
    assert abs(mp.e_tot - ks.e_tot) < 1e-9
    gap_ks = min(e[4:].min() for e in ks.mo_energy) - max(e[:4].max() for e in ks.mo_energy)
    assert abs(mp.band_gap() - gap_ks) < 1e-7


def test_short_range_correlation(kmf):
    '''omega_c: the correlation part uses erfc(omega r)/r integrals.  A very
    short range removes it (KS limit); the result does not depend on how
    the short-range integrals are supplied.'''
    from pyscf.pbc import df
    mp = KOBDH(kmf, xc='PBE0-DH')
    mp.omega_c = 50.
    mp.conv_tol = 1e-10
    mp.kernel()
    ks = _krks(kmf, mp.get_xc(), mp.grids)
    ks.kernel()
    gap_ks = min(e[4:].min() for e in ks.mo_energy) - max(e[:4].max() for e in ks.mo_energy)
    assert abs(mp.e_corr) < 1e-6
    assert abs(mp.e_tot - ks.e_tot) < 1e-6
    assert abs(mp.band_gap() - gap_ks) < 1e-6
    mp1 = KOBDH(kmf, xc='PBE0-DH')
    mp1.omega_c = 0.3
    mp1.conv_tol = 1e-10
    mp1.kernel()
    full = KOBDH(kmf, xc='PBE0-DH')
    full.conv_tol = 1e-10
    full.kernel()
    assert full.e_corr < mp1.e_corr < 0
    cell = kmf.cell.copy(deep=True)
    cell.omega = -0.3
    mp2 = KOBDH(kmf, xc='PBE0-DH')
    mp2.with_df = df.GDF(cell, kmf.kpts)
    mp2.conv_tol = 1e-10
    mp2.kernel()
    assert abs(mp2.e_tot - mp1.e_tot) < 1e-10
    se = mp1.self_energy(nvir=1, nocc=1)
    assert se is not None
    assert kmf.cell.omega == 0


def test_sr_exchange(kmf):
    '''With omega_c equal to the omega of the Kohn-Sham part, the exchange
    assembled as K_SR (rows of the short-range integrals) + K_LR (PySCF) gives
    the same calculation as PySCF's full-range exchange, for both exxdiv.'''
    res = []
    for flag in (False, True):
        mp = KOBDH(kmf, xc=RSH_XC)
        mp.omega_c = 0.3
        mp.sr_exchange = flag
        mp.conv_tol = 1e-11
        mp.kernel()
        assert mp._sr_exchange_ok() is flag
        res.append((mp.e_tot, mp.band_gap()))
    # same operators through different density-fitting routes (GDF full range
    # vs short-range GDF + long-range AFT): differences of order 1e-9
    assert abs(res[0][0] - res[1][0]) < 1e-8
    assert abs(res[0][1] - res[1][1]) < 1e-7


def test_virtual_window(kmf):
    '''Virtual window of the correlation part.  A window that holds all
    virtual orbitals is the full calculation; in the first cycle the frozen
    environment is exact; with a narrow window, the frozen environment is
    closer to the full calculation than the plain cut.'''
    def run(**kw):
        mp = KOBDH(kmf, xc='PBE0-DH')
        mp.conv_tol = 1e-10
        for k, v in kw.items():
            setattr(mp, k, v)
        mp.kernel()
        return mp
    full = run()
    for env in ('cut', 'frozen'):
        mp = run(vir_window=100., window_env=env)
        assert abs(mp.e_tot - full.e_tot) < 1e-10
    one_full = run(max_cycle=1)
    one_env = run(max_cycle=1, vir_window=.3, window_env='frozen')
    assert abs(one_env.e_tot - one_full.e_tot) < 1e-10
    assert abs(one_env.band_gap() - one_full.band_gap()) < 1e-10
    cut = run(vir_window=.3, window_env='cut')
    env = run(vir_window=.3, window_env='frozen')
    assert len(env._cache['window_sets'][1][0]) < 4
    assert abs(env.band_gap() - full.band_gap()) < abs(cut.band_gap() - full.band_gap())
    se_env = env.self_energy(nvir=1, nocc=1)
    se_cut = cut.self_energy(nvir=1, nocc=1)
    assert se_env[0]['A'].shape == se_cut[0]['A'].shape
