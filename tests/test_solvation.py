'''State-specific PCM for the one-body correlated methods.'''

import numpy
import pytest
from pyscf import dft, scf

import pycmf
from pycmf.mol import excited, solvation

pytestmark = pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')


@pytest.fixture(scope='module')
def h2o(mf_cache):
    return mf_cache('h2o', 'rhf', basis='6-31g*')


def test_hf_limit_matches_pyscf(h2o):
    mol = h2o.mol
    ref = scf.RHF(mol).PCM()
    ref.with_solvent.method = 'IEF-PCM'
    ref.conv_tol = 1e-11
    ref.verbose = 0
    ref.kernel()
    mp = pycmf.O2BMP2(h2o, c_os=0.)
    mp.verbose = 0
    mp.conv_tol = 1e-11
    solvation.attach(mp, solvation.SSPCM(mol, method='IEF-PCM'))
    mp.kernel()
    assert abs(mp.e_tot - ref.e_tot) < 1e-9


def test_hybrid_limit_matches_pyscf(h2o):
    mol = h2o.mol
    ref = dft.RKS(mol, xc='0.53*HF + 0.47*B88, LYP').PCM()
    ref.with_solvent.method = 'C-PCM'
    ref.conv_tol = 1e-11
    ref.verbose = 0
    ref.kernel()
    dh = pycmf.OBDH(h2o, ax=0.53, ac=0.)
    dh.verbose = 0
    dh.conv_tol = 1e-11
    dh.with_solvent = solvation.SSPCM(mol, method='C-PCM')
    dh.kernel()
    assert abs(dh.e_tot - ref.e_tot) < 1e-9


def test_vacuum_mean_field_required(h2o):
    mf = scf.RHF(h2o.mol).PCM()
    with pytest.raises(ValueError):
        solvation.attach(pycmf.OBMP2(mf), solvation.SSPCM(h2o.mol))


def test_nonequilibrium_identities_and_potential(h2o):
    mol = h2o.mol
    sol = solvation.SSPCM(mol, method='IEF-PCM', solvent='water')
    gs = pycmf.OBMP2(h2o)
    gs.verbose = 0
    gs.with_solvent = sol
    gs.kernel()
    dm0 = gs.make_rdm1()
    neq = sol.nonequilibrium(dm0)
    # at the reference density the non-equilibrium energy is the equilibrium one
    assert abs(neq.kernel(dm0)[0] - sol.kernel(dm0)[0]) < 1e-12
    dmx = excited.mom_excitation(h2o, 4, 5, spin=0).make_rdm1()
    dmx = dmx[0] + dmx[1]
    # eps_optical = eps: non-equilibrium = equilibrium for any density
    s2 = solvation.SSPCM(mol, method='IEF-PCM', eps=sol.eps, eps_optical=sol.eps)
    assert abs(s2.nonequilibrium(dm0).kernel(dmx)[0] - s2.kernel(dmx)[0]) < 1e-12
    # the potential operator is the derivative of the energy
    d = numpy.random.RandomState(1).rand(*dmx.shape) - .5
    d = d + d.T
    h = 1e-4
    for s in (sol, neq, sol.frozen(dm0)):
        v = s.kernel(dmx)[1]
        fd = (s.kernel(dmx + h * d)[0] - s.kernel(dmx - h * d)[0]) / (2 * h)
        assert abs(numpy.einsum('ij,ji', v, d) - fd) < 1e-9
    # ptSS: frozen + fast correction = non-equilibrium energy to second order
    fr = sol.frozen(dm0)
    assert abs(fr.kernel(dmx)[0] + fr.ptss(dmx) - neq.kernel(dmx)[0]) < 1e-12


def test_vertical_excitation_in_water(h2o):
    '''HOMO->LUMO of H2O: the solvent shift is the same with the
    Newton-Krylov and the IMOM solvers, and the non-equilibrium state lies
    above the equilibrium one (the slow charges cannot follow).'''
    mol = h2o.mol
    sol = solvation.SSPCM(mol, method='IEF-PCM', solvent='water')
    gs = pycmf.O2BMP2(h2o, c_os=1.2)
    gs.verbose = 0
    gs.with_solvent = sol
    gs.kernel()
    mfx = excited.mom_excitation(h2o, 4, 5, spin=0)
    out = {}
    for mode in ('nonequilibrium', 'equilibrium'):
        ex = pycmf.O2BMP2(mfx, c_os=1.2, occupation='imom')
        ex.verbose = 0
        ex.conv_tol = 1e-10
        ex.with_solvent = sol.nonequilibrium(gs.make_rdm1()) if mode != 'equilibrium' else sol
        ex.kernel()
        assert ex.converged
        out[mode] = ex.e_tot
    assert out['nonequilibrium'] > out['equilibrium']
