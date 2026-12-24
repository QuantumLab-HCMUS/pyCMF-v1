'''Square-gradient (Newton-Krylov) solver of the correlated Fock equations.'''

import numpy
import pytest

import pycmf
from pycmf.core import occupation, sgm
from pycmf.mol import excited


def _run(mp, solver, **kw):
    mp.verbose = 0
    mp.conv_tol = 1e-10
    mp.solver = solver
    for k, v in kw.items():
        setattr(mp, k, v)
    mp.kernel()
    assert mp.converged
    return mp.e_tot


@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
def test_ground_state_matches_diis(mf_cache, kind):
    mf = mf_cache('h2o', kind)
    assert abs(_run(pycmf.OBMP2(mf), 'sgm') - _run(pycmf.OBMP2(mf), 'diis')) < 1e-9


def test_obdh_ground_state(mf_cache):
    mf = mf_cache('h2o', 'rhf')
    assert abs(_run(pycmf.OBDH(mf), 'sgm') - _run(pycmf.OBDH(mf), 'diis')) < 1e-9


@pytest.mark.parametrize('hole,particle', [(4, 5), (3, 5), (0, 5)])
def test_excited_states_match_imom(mf_cache, hole, particle):
    '''HOMO->LUMO, HOMO-1->LUMO and O1s->LUMO determinants of H2O/6-31G.'''
    mfx = excited.mom_excitation(mf_cache('h2o', 'rhf'), hole, particle, spin=0)
    e_diis = _run(pycmf.O2BMP2(mfx, c_os=1.2, occupation='imom'), 'diis')
    mp = pycmf.O2BMP2(mfx, c_os=1.2)
    e_sgm = _run(mp, 'sgm')
    assert abs(e_sgm - e_diis) < 5e-9
    # the occupied space of the start is kept (no occupied-virtual swap)
    s = mfx.get_ovlp()
    for c_ref, o_ref, c, o in zip(mfx.mo_coeff, mfx.mo_occ, mp.mo_coeff, mp.mo_occ):
        ref = numpy.asarray(c_ref)[:, numpy.asarray(o_ref) > 0]
        n = ref.shape[1]
        assert occupation.lost_overlap(numpy.asarray(c)[:, numpy.asarray(o) > 0], n, ref, s) < .05


def test_residual_zero_at_solution(mf_cache):
    mp = pycmf.OBMP2(mf_cache('h2o', 'uhf'))
    _run(mp, 'diis', conv_tol_grad=1e-8)
    e, c, n = mp._channels()
    im = mp.build(e, c, n)
    assert abs(sgm.residual(im, e)).max() < 1e-7


def test_gmres_solves_dense_system():
    rng = numpy.random.RandomState(3)
    a = rng.rand(40, 40) + 4 * numpy.eye(40)
    b = rng.rand(40)
    x, rel, k = sgm.gmres(a.dot, b, lambda v: v / 4., 1e-10, 40)
    assert rel < 1e-10 and numpy.linalg.norm(a @ x - b) < 1e-8 * numpy.linalg.norm(b)
