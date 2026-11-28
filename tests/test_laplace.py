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
