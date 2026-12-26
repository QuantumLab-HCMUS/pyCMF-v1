'''Active-space amplitudes: frozen core and frozen natural virtuals (FNO).'''

import numpy
import pytest

import pycmf
from pycmf.core import amplitudes
from pycmf.mol import active, bch, obmp2


def _channels(m, mf):
    m.mo_energy = None
    e, c, n = m._init_orbitals()
    return e, c, n


def _masked_full(ints, e, nocc, ncore, nva, fock, c_os, c_ss, weight):
    blocks = amplitudes.make_blocks(ints, e, nocc, c_os, c_ss, 0.)
    occ_act = [numpy.arange(n) >= c for n, c in zip(nocc, ncore)]
    vir_act = [numpy.arange(len(x) - n) < a for x, n, a in zip(e, nocc, nva)]
    # plain tuples: the bilinear terms do not need the Block bookkeeping
    out = amplitudes.restrict_to_active(blocks, occ_act, vir_act)
    return bch.correlation_potential(ints, out, fock, nocc, 2, weight)


@pytest.mark.parametrize('kind,df,c_ss', [('rhf', True, 1.), ('uhf', True, 1.),
                                          ('uhf', True, 0.), ('uhf', False, 1.),
                                          ('rhf', False, 0.)])
def test_potential_equals_masked_full_space(mf_cache, kind, df, c_ss):
    '''The active-space potential equals the full-space one with the
    amplitudes outside the active space set to zero (core rows, frozen
    virtual rows and columns included).'''
    name = 'h2o' if kind == 'rhf' else 'oh'
    mf = mf_cache(name, kind, df=df)
    m = pycmf.OBMP2(mf, frozen=1)
    e, c, nocc = _channels(m, mf)
    ints = m.ao2mo().update(c, nocc)
    hf = m.get_hf()
    dm = m._pack(m._make_dm(c, nocc))
    f_ao = m._unpack(hf.get_hcore() + hf.get_veff(mf.mol, dm))
    fock = [x.T.dot(f).dot(x) for x, f in zip(c, f_ao)]
    ncore = [1] * len(nocc)
    nva = [len(x) - n - 3 for x, n in zip(e, nocc)]
    blocks, _ = active.make_blocks(ints, e, nocc, ncore, nva, 1.3, c_ss, 0.)
    for b in blocks:
        assert b[2].shape[1] in nva
    v, c0, rdm = active.correlation_potential(ints, blocks, fock, nocc, ncore, nva, 2,
                                              m._occ)
    v_ref, c0_ref, rdm_ref = _masked_full(ints, e, nocc, ncore, nva, fock, 1.3, c_ss,
                                          m._occ)
    assert abs(c0 - c0_ref) < 1e-10
    for a, b in zip(v, v_ref):
        assert abs(a - b).max() < 1e-10
    for a, b in zip(rdm[0], rdm_ref[0]):
        assert abs(a - b).max() < 1e-10
    for a, b in zip(rdm[1], rdm_ref[1]):
        assert abs(a - b).max() < 1e-10


@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
def test_active_blocks_have_active_dimensions(mf_cache, kind):
    mf = mf_cache('h2o', kind, df=True)
    m = pycmf.OBMP2(mf, frozen=1)
    e, c, nocc = _channels(m, mf)
    ints = m.ao2mo().update(c, nocc)
    blocks, _ = active.make_blocks(ints, e, nocc, [1] * len(nocc), [4] * len(nocc),
                                   1., 1., 0.)
    for b in blocks:
        assert b[2].shape == (nocc[0] - 1, 4, nocc[0] - 1, 4)


@pytest.mark.parametrize('kind,df', [('rhf', True), ('uhf', True), ('uhf', False)])
@pytest.mark.parametrize('method', ['obmp2', 'o2bdh'])
def test_frozen_core_path_equals_masked_path(mf_cache, monkeypatch, kind, df, method):
    name = 'h2o' if kind == 'rhf' else 'oh'
    mf = mf_cache(name, kind, df=df)

    def make():
        if method == 'obmp2':
            m = pycmf.OBMP2(mf, frozen=1)
        else:
            m = pycmf.O2BDH(mf, c_os=1.2, frozen=1)
        m.conv_tol = 1e-10
        m.verbose = 0
        return m
    e_new = make().kernel()
    monkeypatch.setattr(obmp2.OBMP2Base, '_active_path', lambda self, nocc: False)
    e_old = make().kernel()
    assert abs(e_new - e_old) < 1e-9


@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
def test_fno_keeping_every_virtual_is_exact(mf_cache, kind):
    mf = mf_cache('h2o', kind, df=True)
    e_ref = pycmf.OBMP2(mf, conv_tol=1e-10, verbose=0).kernel()
    m = pycmf.OBMP2(mf, conv_tol=1e-10, verbose=0, fno_nvir=10**6)
    assert abs(m.kernel() - e_ref) < 1e-8



@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
def test_fno_threshold_keeping_every_virtual_switches_off(mf_cache, kind):
    '''A threshold below every NO occupation freezes nothing: FNO is switched off after
    the first cycle, and the energy is the full-space one.'''
    mf = mf_cache('h2o', kind, df=True)
    e_ref = pycmf.OBMP2(mf, conv_tol=1e-10, verbose=0).kernel()
    m = pycmf.OBMP2(mf, conv_tol=1e-10, verbose=0, fno_thresh=1e-30)
    assert abs(m.kernel() - e_ref) < 1e-8
    assert m._fno_off
    m.fno_thresh = 1e-2
    m.kernel()
    assert not m._fno_off

def test_fno_error_decreases_and_correction_helps(mf_cache):
    mf = mf_cache('h2o', 'uhf', df=True, basis='cc-pvdz')
    e_ref = pycmf.O2BMP2(mf, c_os=1.2, conv_tol=1e-9, verbose=0).kernel()
    errs, errs_nc = [], []
    # 19 virtuals per spin; 1e-5 would keep all of them
    for thr in (1e-3, 3e-4, 1e-4):
        m = pycmf.O2BMP2(mf, c_os=1.2, conv_tol=1e-9, verbose=0, fno_thresh=thr)
        errs.append(abs(m.kernel() - e_ref))
        assert m.converged
        m = pycmf.O2BMP2(mf, c_os=1.2, conv_tol=1e-9, verbose=0, fno_thresh=thr,
                         fno_correct=False)
        errs_nc.append(abs(m.kernel() - e_ref))
    assert errs_nc[0] > errs_nc[1] > errs_nc[2]
    assert errs[2] < 2e-4
    # the second-order correction recovers most of the truncation error
    assert all(a < .3 * b for a, b in zip(errs, errs_nc))


def test_fno_excited_state_mom(mf_cache):
    '''MOM excited state with frozen core and FNO converges close to the
    full-space result.'''
    from pyscf import scf
    mf0 = mf_cache('h2o', 'uhf', df=True)
    occ = numpy.array(mf0.mo_occ, copy=True)
    occ[0][4], occ[0][5] = 0, 1
    mf = scf.addons.mom_occ(scf.UHF(mf0.mol).density_fit(), mf0.mo_coeff, occ)
    mf.verbose = 0
    mf.kernel(mf.make_rdm1(mf0.mo_coeff, occ))
    kw = dict(c_os=1.2, occupation='imom', conv_tol=1e-9, verbose=0, frozen=1)
    e_ref = pycmf.O2BMP2(mf, **kw).kernel()
    m = pycmf.O2BMP2(mf, fno_nvir=7, **kw)
    e = m.kernel()
    assert m.converged
    assert abs(e - e_ref) < 5e-3


def test_fno_rejects_unsupported_paths(mf_cache):
    mf = mf_cache('h2o', 'uhf', df=True)
    m = pycmf.O2BMP2(mf, c_os=1.2, laplace=True, fno_nvir=5, verbose=0)
    with pytest.raises(NotImplementedError):
        m.kernel()
    m = pycmf.OBMP2(mf, fno_nvir=5, verbose=0).run()
    with pytest.raises(NotImplementedError):
        m.make_amplitudes(*m._channels())


# ---- restricted open shell (RO-OB, ES-RO, ROSS)
HCO = 'C 0 0 0; O 0 0 1.18; H 0 0.94 -0.58'
WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'


@pytest.fixture(scope='module')
def hco():
    from pyscf import gto, scf
    mol = gto.M(atom=HCO, spin=1, basis='6-31g*', verbose=0)
    return scf.ROHF(mol).density_fit().run(conv_tol=1e-12)


@pytest.fixture(scope='module')
def water_rhf():
    from pyscf import gto, scf
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-11)


def _ro(rohf, kind, **kw):
    from pycmf.mol.obdh import ROO2BDH
    from pycmf.mol.roobmp2 import ROOBMP2
    if kind == 'roobmp2':
        m = ROOBMP2(rohf)
    else:
        m = ROO2BDH(rohf, c_os=1.3, xc='PBE-QIDH')
    return m.set(conv_tol=1e-10, verbose=0, **kw)


pytestmark = pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')


@pytest.mark.parametrize('kind', ['roobmp2', 'roo2bdh'])
def test_ro_frozen_core_equals_masked(hco, monkeypatch, kind):
    e_new = _ro(hco, kind, frozen=2).kernel()
    monkeypatch.setattr(obmp2.OBMP2Base, '_active_path', lambda self, nocc: False)
    e_old = _ro(hco, kind, frozen=2).kernel()
    assert abs(e_new - e_old) < 1e-9


@pytest.mark.parametrize('kind', ['roobmp2', 'roo2bdh'])
def test_ro_fno_keeping_every_virtual_is_exact(hco, kind):
    e_ref = _ro(hco, kind).kernel()
    assert abs(_ro(hco, kind, fno_nvir=10**6).kernel() - e_ref) < 1e-8


def test_ro_fno_space_is_common_to_both_spins(hco):
    m = _ro(hco, 'roobmp2')
    rng = numpy.random.default_rng(1)
    nopen, nv = 1, 6
    da = rng.normal(size=(nv, nv))
    db = rng.normal(size=(nv + nopen, nv + nopen))
    sp = m._fno_spaces([da + da.T, db + db.T], [5, 4])
    assert list(sp[1][0]) == [0]
    assert len(sp[0][0]) == 0
    assert abs(sp[0][2] - sp[1][2]).max() == 0
    # the beta virtual rotation keeps the open orbital and spans the same
    # orbitals as the alpha one
    e = numpy.arange(nv + nopen, dtype=float)
    ra, _ = active.no_rotation(e[nopen:], sp[0][0], sp[0][2], 3)
    rb, _ = active.no_rotation(e, sp[1][0], sp[1][2], 3)
    assert abs(rb[0, 0] - 1) < 1e-14 and abs(rb[0, 1:]).max() == 0
    pa = ra[:, :3].dot(ra[:, :3].T)
    pb = rb[nopen:, 1:4].dot(rb[nopen:, 1:4].T)
    assert abs(pa - pb).max() < 1e-12


def test_ro_fno_error_decreases(hco):
    e_ref = _ro(hco, 'roobmp2').kernel()
    errs, errs_nc = [], []
    # 22 common virtuals; 1e-4 keeps all of them
    for thr in (3e-3, 1e-3, 3e-4):
        m = _ro(hco, 'roobmp2', fno_thresh=thr)
        errs.append(abs(m.kernel() - e_ref))
        assert m.converged
        assert m._fno_nva[0] == m._fno_nva[1]
        errs_nc.append(abs(_ro(hco, 'roobmp2', fno_thresh=thr, fno_correct=False).kernel()
                           - e_ref))
    assert errs_nc[0] > errs_nc[1] > errs_nc[2]
    assert all(a < .3 * b for a, b in zip(errs, errs_nc))


def test_ross_frozen_core_and_fno(water_rhf, monkeypatch):
    from pycmf.mol.roexcited import ROSSOBMP2
    n = water_rhf.mol.nelectron // 2
    e_fc = ROSSOBMP2(water_rhf, n - 1, n, frozen=1).kernel()
    e_all = ROSSOBMP2(water_rhf, n - 1, n, frozen=1, fno_nvir=10**6).kernel()
    assert abs(e_all - e_fc) < 1e-8
    r = ROSSOBMP2(water_rhf, n - 1, n, frozen=1, fno_nvir=14)
    assert abs(r.kernel() - e_fc) < 5e-3
    assert r.converged
    monkeypatch.setattr(obmp2.OBMP2Base, '_active_path', lambda self, nocc: False)
    assert abs(ROSSOBMP2(water_rhf, n - 1, n, frozen=1).kernel() - e_fc) < 1e-9


def test_es_triplet_frozen_core_and_fno(water_rhf, monkeypatch):
    from pyscf import gto, scf
    from pycmf.mol.roexcited import ESROOBMP2, configuration
    n = water_rhf.mol.nelectron // 2
    mt = scf.ROHF(gto.M(atom=WATER, basis='cc-pvdz', spin=2, verbose=0)).run(conv_tol=1e-9)
    occ = configuration(water_rhf, [n - 1], [n])

    def run(**kw):
        return ESROOBMP2(mt, water_rhf.mo_coeff, occ, frozen=1).set(
            conv_tol=1e-10, verbose=0, **kw).kernel()
    e_fc = run()
    assert abs(run(fno_nvir=10**6) - e_fc) < 1e-8
    monkeypatch.setattr(obmp2.OBMP2Base, '_active_path', lambda self, nocc: False)
    assert abs(run() - e_fc) < 1e-9


@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
def test_o2bdh_fno_keeping_every_virtual_is_exact(mf_cache, kind):
    mf = mf_cache('h2o', kind, df=True)
    kw = dict(c_os=1.2, frozen=1, conv_tol=1e-10, verbose=0)
    e_ref = pycmf.O2BDH(mf, **kw).kernel()
    assert abs(pycmf.O2BDH(mf, fno_nvir=10**6, **kw).kernel() - e_ref) < 1e-8


@pytest.mark.parametrize('kind,c_os,frozen', [('rhf', 1., 0), ('uhf', 1.2, 1), ('uhf', 1.7, 0),
                                              ('rhf', 1.7, 1)])
def test_fno_correction_is_exact_at_fixed_orbitals(mf_cache, kind, c_os, frozen):
    '''At fixed orbitals the frozen-virtual energy equals the correlation
    energy lost by the truncation, also for scaled amplitudes (the O2BMP2
    energy is c (2 - c) E2(MP2) through the second-order BCH term).'''
    mf = mf_cache('h2o', kind, df=True, basis='cc-pvdz')

    def corr(**kw):
        m = pycmf.O2BMP2(mf, c_os=c_os, frozen=frozen, verbose=0, **kw)
        im = m.build(*_channels(m, mf))
        return im.e_corr, im.e_fno
    e_full, _ = corr()
    e_nc, _ = corr(fno_thresh=1e-3, fno_correct=False)
    e_c, e_fno = corr(fno_thresh=1e-3)
    assert abs(e_full - e_nc) > 1e-3
    assert abs(e_fno - (e_full - e_nc)) < 1e-10
    assert abs(e_c - e_full) < 1e-10


@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
def test_fno_rebuild_once(mf_cache, kind):
    '''Natural virtuals built once and projected in later cycles: close to
    the rebuild in every cycle; with every virtual kept, exact.'''
    mf = mf_cache('h2o', kind, df=True, basis='cc-pvdz')
    kw = dict(c_os=1.2, frozen=1, conv_tol=1e-10, verbose=0)
    e_ref = pycmf.O2BMP2(mf, **kw).kernel()
    m = pycmf.O2BMP2(mf, fno_nvir=10**6, fno_rebuild=0, **kw)
    assert abs(m.kernel() - e_ref) < 1e-8
    e1 = pycmf.O2BMP2(mf, fno_thresh=3e-4, **kw).kernel()
    m = pycmf.O2BMP2(mf, fno_thresh=3e-4, fno_rebuild=0, **kw)
    e0 = m.kernel()
    assert m.converged and m._fno_cache['n_build'] > 3
    assert abs(e0 - e1) < 3e-5
    assert abs(e0 - e_ref) < 3e-4
    # a projection tolerance of zero rebuilds in every cycle
    m = pycmf.O2BMP2(mf, fno_thresh=3e-4, fno_rebuild=0, fno_proj_tol=0., **kw)
    assert abs(m.kernel() - e1) < 1e-9


def test_ro_fno_rebuild_once(hco):
    e1 = _ro(hco, 'roobmp2', fno_thresh=1e-3).kernel()
    m = _ro(hco, 'roobmp2', fno_thresh=1e-3, fno_rebuild=0)
    e0 = m.kernel()
    assert m.converged and m._fno_cache['n_build'] > 3
    assert abs(e0 - e1) < 1e-4
    assert abs(_ro(hco, 'roobmp2', fno_nvir=10**6, fno_rebuild=0).kernel()
               - _ro(hco, 'roobmp2').kernel()) < 1e-8


@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
def test_fno_dv_final_full(mf_cache, kind):
    '''Natural virtuals built once, frozen-virtual potential in the Fock
    matrix and the full-space energy at the final orbitals: uEh from the
    full-space result at an aggressive threshold.'''
    mf = mf_cache('h2o', kind, df=True, basis='cc-pvdz')
    kw = dict(c_os=1.2, frozen=1, conv_tol=1e-10, verbose=0)
    e_ref = pycmf.O2BMP2(mf, **kw).kernel()
    fno = dict(fno_rebuild=0, fno_dv=True, fno_final_full=True)
    m = pycmf.O2BMP2(mf, fno_nvir=10**6, **fno, **kw)
    assert abs(m.kernel() - e_ref) < 1e-8
    e_plain = pycmf.O2BMP2(mf, fno_thresh=1e-3, fno_rebuild=0, **kw).kernel()
    m = pycmf.O2BMP2(mf, fno_thresh=1e-3, **fno, **kw)
    e = m.kernel()
    assert m.converged and m._fno_nva[0] < 15
    assert abs(e - e_ref) < 2e-5
    assert abs(e - e_ref) < .1 * abs(e_plain - e_ref)
