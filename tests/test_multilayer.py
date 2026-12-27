'''Multilayer embedding DFT > OBMP2 > OBDF/FCI: exact limits.'''
import numpy
import pytest
from pyscf import ao2mo, fci, gto, scf

import pycmf
from pycmf.embed import EmbeddedOBDF, Multilayer, atom_aos, select_active

pytestmark = pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'


@pytest.fixture(scope='module')
def h2_water():
    mol = gto.M(atom=WATER + '; H 0 0 2.6; H 0 0 3.34', basis='6-31g', verbose=0)
    return scf.UHF(mol).run(conv_tol=1e-12)


def test_whole_system_is_obdf():
    # L1: no environment, v_emb = 0 and the multilayer energy is OBDF
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    ref = pycmf.OBDF(pycmf.OBMP2(mf, conv_tol=1e-10).run(), 4, (2, 2)).kernel()
    ml = Multilayer(mf, active_atoms=[0, 1, 2], ncas=4, nelecas=4, xc_env='pbe',
                    conv_tol=1e-10)
    assert abs(ml.kernel() - ref) < 1e-7
    assert abs(ml.e_nad) < 1e-10 and abs(ml.e_emb_a) < 1e-10
    assert ml.emb.nelec_sub == (5, 5)


def test_empty_active_space_is_obmp2_in_dft(h2_water):
    # L2 and the core energy: with no active orbital the downfolded constant is
    # the OBMP2 energy of A in B, which needs the full tr(v_emb gamma)
    ml = Multilayer(h2_water, active_atoms=[0, 1, 2], ncas=2, nelecas=2, xc_env='pbe',
                    conv_tol=1e-10)
    ml.kernel()
    emb = ml.emb
    h0 = EmbeddedOBDF(emb, 0, 0).build()
    assert abs(h0.e_core - ml.e_obmp2_sub) < 1e-8
    # plain OBDF counts the embedding potential of the core with weight 1/2
    plain = pycmf.OBDF(emb, 0, 0).build()
    dm = numpy.asarray(emb._last.dm_chan)
    half = .5 * numpy.einsum('sij,sji->', emb._v_emb, dm)
    assert abs(h0.e_core - plain.e_core - half) < 1e-8
    # the linearised and the subtractive OBMP2-in-DFT agree to second order
    assert abs(ml.e_obmp2_in_dft - ml.e_obmp2_in_dft_subtractive) < 1e-4
    assert abs(ml.e_fci_corr - (ml.e_tot - ml.e_obmp2_in_dft)) < 1e-12


def _fci_in_space(emb, mo, nelec):
    '''FCI of h + v_emb with bare two-electron integrals in the span of mo.'''
    h1e = emb._ks_full.get_hcore()
    h1 = [c.T.dot(h1e + v).dot(c) for c, v in zip(mo, emb._v_emb)]
    ca, cb = mo
    n = ca.shape[1]
    mol = emb._ks_full.mol
    eri = (ao2mo.full(mol, ca, compact=False).reshape([n] * 4),
           ao2mo.general(mol, (ca, ca, cb, cb), compact=False).reshape([n] * 4),
           ao2mo.full(mol, cb, compact=False).reshape([n] * 4))
    e = fci.direct_uhf.FCI().kernel(h1, eri, n, nelec, conv_tol=1e-12)[0]
    return e + mol.energy_nuc()


@pytest.mark.parametrize('use_cl', [True, False])
def test_full_active_space_is_fci_in_dft(h2_water, use_cl):
    # L3: the active space spans the orbitals of A; no external correlation is
    # left and the result is FCI in that space, whatever the orbitals in it
    ml = Multilayer(h2_water, active_atoms=[3, 4], ncas=1, nelecas=2, xc_env='pbe',
                    use_cl=use_cl, conv_tol=1e-10)
    emb = ml.run_embedded_obmp2()
    ml.ncas = emb.mo_coeff[0].shape[1]
    ml.kernel()
    mf = emb._scf
    if use_cl:
        _, mo, _ = emb._truncate_virtuals(mf, atom_aos(h2_water.mol, [3, 4]))
    else:
        mo = list(mf.mo_coeff)
    assert ml.ncas == mo[0].shape[1]
    ref = _fci_in_space(emb, mo, emb.nelec_sub)
    assert abs(ml.e_obdf_sub - ref) < 1e-8
    assert abs(ml.e_tot - (ref + ml.e_nad - ml.e_emb_a)) < 1e-8


def test_select_active(h2_water):
    ml = Multilayer(h2_water, active_atoms=[3, 4], ncas=2, nelecas=2, xc_env='pbe',
                    use_cl=True, cas_target=['3 H 1s', '4 H 1s'], conv_tol=1e-10)
    ml.kernel()
    cas, w = select_active(ml.emb, [3, 4], 1, 1)
    # the H2 bonding orbital and the lowest antibonding orbital
    assert cas == [[0, 1], [0, 1]] == ml.obdf.cas_list
    assert min(w[0]) > 0.5
    # a separate target for the virtual orbitals gives the same choice here
    assert select_active(ml.emb, ['3 H 1s'], 1, 1, vir_target=[3, 4])[0] == cas
    # the same active space chosen by index
    e = Multilayer(ml.emb, ncas=2, nelecas=2, cas_list=[0, 1]).kernel()
    assert abs(e - ml.e_tot) < 1e-10


def test_needs_converged_embedding(h2_water):
    from pycmf.embed import EmbeddedOBMP2
    with pytest.raises(RuntimeError):
        EmbeddedOBDF(EmbeddedOBMP2(h2_water, active_atoms=[3, 4]), 2, 2)
    with pytest.raises(TypeError):
        EmbeddedOBDF(pycmf.OBMP2(h2_water), 2, 2)


@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
def test_obdf_with_fno(kind):
    '''OBDF on FNO-OBMP2: every virtual kept is exact; an empty active space
    gives the FNO-OBMP2 energy (with the frozen-virtual energy); a truncated
    space stays close to the full-space OBDF.'''
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = (scf.RHF if kind == 'rhf' else scf.UHF)(mol).density_fit().run(conv_tol=1e-12)
    kw = dict(c_os=1.2, conv_tol=1e-10, verbose=0)
    ref = pycmf.OBDF(pycmf.O2BMP2(mf, **kw).run(), 4, 4).kernel()
    mp = pycmf.O2BMP2(mf, fno_nvir=10**6, **kw).run()
    assert abs(pycmf.OBDF(mp, 4, 4).kernel() - ref) < 1e-8
    mp = pycmf.O2BMP2(mf, fno_thresh=1e-3, **kw).run()
    assert abs(pycmf.OBDF(mp, 0, 0).build().e_core - mp.e_tot) < 1e-7
    e = pycmf.OBDF(mp, 4, 4).kernel()
    assert abs(e - ref) < 2e-3


def test_multilayer_with_fno(h2_water):
    kw = dict(active_atoms=[3, 4], ncas=2, nelecas=2, xc_env='pbe', conv_tol=1e-10)
    e_ref = Multilayer(h2_water, **kw).kernel()
    assert abs(Multilayer(h2_water, fno_nvir=10**6, **kw).kernel() - e_ref) < 1e-8
    ml = Multilayer(h2_water, fno_thresh=1e-4, fno_rebuild=0, **kw)
    assert abs(ml.kernel() - e_ref) < 1e-3
