'''Laplace-DF opposite-spin energy against PySCF DF-MP2.'''

import pytest
from pyscf.mp import dfmp2, dfump2

import pycmf
from pycmf.mol import laplace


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
    e_os = laplace.sos_mp2_energy(m, c_os=1., nquad=32)
    assert abs(e_os - ref.e_corr_os) < 1e-6
    # first O2BMP2 cycle with amplitudes scaled by c: (2c - c^2) E_os
    assert abs(m.e_corr - (2 * 1.2 - 1.2**2) * e_os) < 1e-6
    # before kernel(): starting orbitals
    m0 = pycmf.O2BMP2(mf, c_os=1.2)
    assert abs(laplace.sos_mp2_energy(m0, nquad=32) - 1.2 * ref.e_corr_os) < 2e-6


def test_needs_density_fitting(mf_cache):
    with pytest.raises(RuntimeError):
        laplace.sos_mp2_energy(pycmf.O2BMP2(mf_cache('h2o', 'rhf'), c_os=1.2))
