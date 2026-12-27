'''THC-Laplace O2BMP2 potential (pycmf.mol.thc_laplace).'''

import types

import numpy
import pytest
from pyscf import scf

import pycmf
from pycmf.mol import excited, laplace, thc, thc_laplace


def _thc_df_pair(mf, c_thc=4., select='atomic'):
    '''THC factors of mf and a copy of mf whose DF tensor is the THC tensor.'''
    th = thc.THC(mf.mol, mf.with_df, c_thc=c_thc, select=select)
    mf2 = (scf.UHF if isinstance(mf, scf.uhf.UHF) else scf.RHF)(mf.mol).density_fit()
    mf2.with_df.build()
    mf2.with_df._cderi = th.cderi()
    mf2.__dict__.update(mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, mo_energy=mf.mo_energy,
                        e_tot=mf.e_tot, converged=True)
    return th, mf2


def _inputs(mf, rng):
    '''Orbitals, energies, occupations and a Fock matrix with off-diagonal
    oo and vv blocks (every Fock term enters).'''
    if mf.mo_coeff[0].ndim == 1:
        cs, es, occs = [mf.mo_coeff], [mf.mo_energy], [mf.mo_occ]
    else:
        cs, es, occs = list(mf.mo_coeff), list(mf.mo_energy), list(mf.mo_occ)
    nocc = [int((o > 0).sum()) for o in occs]
    fock = []
    for e in es:
        n = len(e)
        p = rng.standard_normal((n, n)) * 1e-2
        fock.append(numpy.diag(e) + p + p.T)
    return cs, es, nocc, fock


@pytest.mark.parametrize('kind,bch,ncore,shift', [
    ('uhf', 2, 0, 0.), ('uhf', 1, 0, 0.), ('uhf', 2, 1, .1), ('rhf', 2, 0, 0.),
    ('rhf', 1, 1, 0.)])
def test_matches_df_laplace_on_thc_tensor(mf_cache, kind, bch, ncore, shift):
    '''Same potential, energy and density as DF-Laplace with the THC tensor.'''
    mf = mf_cache('oh' if kind == 'uhf' else 'h2o', kind, df=True)
    th, mf2 = _thc_df_pair(mf)
    cs, es, nocc, fock = _inputs(mf, numpy.random.default_rng(3))
    mp = pycmf.O2BMP2(mf2, c_os=1.2, laplace=True)
    ints = mp.ao2mo().update(cs, nocc)
    nc = [ncore] * len(cs)
    ref = laplace.correlation_potential(ints, es, nocc, fock, 1.2, shift, bch, 1., nc, 8)
    out = thc_laplace.correlation_potential(th, cs, es, nocc, fock, 1.2, shift, bch, 1., nc, 8)
    assert abs(out[1] - ref[1]) < 1e-12
    for a, b in zip(out[0], ref[0]):
        assert abs(a - b).max() < 1e-12
    if bch == 2:
        for a, b in zip(out[2][0] + out[2][1], ref[2][0] + ref[2][1]):
            assert abs(a - b).max() < 1e-12


def test_factored_z_products():
    '''Z A Z through d (small N_aux) and through Z agree.'''
    rng = numpy.random.default_rng(1)
    for naux in (5, 30):
        d = rng.standard_normal((40, naux))
        th = types.SimpleNamespace(d=d, z=d.dot(d.T))
        a = rng.standard_normal((40, 40))
        ref = th.z.dot(a).dot(th.z)
        assert abs(thc_laplace._zsandwich(th)(a) - ref).max() < 1e-12 * abs(ref).max()


@pytest.mark.parametrize('select', ['atomic', 'cholesky'])
def test_thc_tensor_accuracy(mf_cache, select):
    '''The factors reproduce the DF tensor and the SOS-MP2 energy.'''
    mf = mf_cache('h2o', 'rhf', df=True, basis='cc-pvdz')
    th = thc.THC(mf.mol, mf.with_df, c_thc=8., select=select)
    ref = numpy.vstack(list(mf.with_df.loop()))
    assert abs(th.cderi() - ref).max() < 2e-2 * abs(ref).max()
    e_ref = pycmf.O2BMP2(mf, c_os=1.2, laplace=True, max_cycle=1).run(verbose=0).e_corr
    e_thc = pycmf.O2BMP2(mf, c_os=1.2, laplace='thc', laplace_thc_select=select,
                         max_cycle=1).run(verbose=0).e_corr
    assert abs(e_thc - e_ref) < 1e-3


def test_scf_and_special_pairs(mf_cache):
    '''Converged U-O2BMP2 close to DF-Laplace; DF is required; core holes
    (special pairs) are refused.'''
    mf = mf_cache('oh', 'uhf', df=True, basis='cc-pvdz')
    e_ref = pycmf.O2BMP2(mf, c_os=1.2, laplace=True).run(verbose=0).e_tot
    m = pycmf.O2BMP2(mf, c_os=1.2, laplace='thc').run(verbose=0)
    assert m.converged and abs(m.e_tot - e_ref) < 1e-3
    with pytest.raises(RuntimeError):
        pycmf.O2BMP2(scf.UHF(mf.mol), c_os=1.2, laplace='thc').get_laplace_thc()
    mfx = excited.mom_excitation(mf_cache('h2o', 'rhf', df=True), 0, 5, spin=0)
    with pytest.raises(NotImplementedError):
        pycmf.O2BMP2(mfx.density_fit(), c_os=1.2, laplace='thc', max_cycle=1).run(verbose=0)
