'''GEMM form of the OBMP2 correlation potential, J/K sharing in the double
hybrids, and the level-shifted orbital update.'''

import numpy
import pytest
from pyscf import gto, lib, scf

import pycmf
from pycmf.core import amplitudes
from pycmf.mol import bch
from pycmf.mol.obdh import OBDH


def _second_order_einsum(blocks, fock, nocc, weight=1.):
    '''Reference: the einsum form of bch.second_order (pyCMF 1.0).'''
    nchan = len(fock)
    c0 = 0.
    c1 = [numpy.zeros_like(f) for f in fock]
    r_occ = [0] * nchan
    r_vir = [0] * nchan
    y1 = [0] * nchan
    for b in blocks:
        x, y, tb = b[0], b[1], amplitudes.get_tbar(b)
        y1[y] = y1[y] + lib.einsum('ia,iajb->jb', fock[x][:nocc[x], nocc[x]:], tb)
    for b in blocks:
        x, y, tb = b[0], b[1], amplitudes.get_tbar(b)
        c1[x][:nocc[x], nocc[x]:] += lib.einsum('iajb,jb->ia', tb, y1[y])
    for b in blocks:
        x, y, t = b[:3]
        tb = amplitudes.get_tbar(b)
        nx, ny = nocc[x], nocc[y]
        fx = fock[x]
        fv = lib.einsum('ac,icjd->iajd', fx[nx:, nx:], tb)
        c1[y][:ny, :ny] += lib.einsum('iajb,iakb->jk', t, fv)
        c1[x][:nx, :nx] += lib.einsum('iajb,kajb->ik', t, fv)
        c0 -= weight * numpy.dot(t.ravel(), fv.ravel())
        fo = lib.einsum('ik,kajd->iajd', fx[:nx, :nx], tb)
        c1[y][:ny, :ny] -= lib.einsum('iajb,ialb->jl', t, fo)
        c1[x][nx:, nx:] += lib.einsum('iajb,icjb->ac', t, fo)
        c0 += weight * numpy.dot(t.ravel(), fo.ravel())
        c1[y][ny:, ny:] += lib.einsum('iajb,iajd->bd', t, fo - fv)
        r_occ[x] = r_occ[x] + lib.einsum('iajb,kajb->ik', t, tb)
        r_vir[x] = r_vir[x] + lib.einsum('iajb,icjb->ac', t, tb)
    for s in range(nchan):
        if isinstance(r_occ[s], numpy.ndarray):
            ns = nocc[s]
            c1[s][:, :ns] -= fock[s][:, :ns].dot(r_occ[s].T)
            c1[s][:, ns:] -= fock[s][:, ns:].dot(r_vir[s])
    return c0, c1, (r_occ, r_vir)


@pytest.fixture(scope='module')
def oh():
    mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='6-31g*', spin=1, verbose=0)
    return scf.UHF(mol).density_fit().run(conv_tol=1e-11)


@pytest.fixture(scope='module')
def h2o():
    mol = gto.M(atom='O 0 0 0.1; H 0 0.76 -0.5; H 0 -0.7 -0.45', basis='6-31g*',
                verbose=0)
    return scf.RHF(mol).density_fit().run(conv_tol=1e-11)


def _inputs(mp, kick=0.):
    e, c, n = mp._init_orbitals()
    if kick:
        # non-canonical orbitals and a Fock matrix with occupied-virtual block
        rng = numpy.random.default_rng(3)
        c = [x.dot(numpy.linalg.qr(numpy.eye(x.shape[1]) +
                                   kick * rng.standard_normal((x.shape[1],) * 2))[0])
             for x in c]
    hf = mp.get_hf()
    dm = mp._pack(mp._make_dm(c, n))
    fock = [x.T.dot(f).dot(x) for x, f in zip(c, mp._unpack(hf.get_fock(dm=dm)))]
    ints = mp.ao2mo().update(c, n)
    return e, c, n, fock, ints


def _compare(blocks, fock, n, weight):
    c0, c1, rdm = bch.second_order(blocks, fock, n, weight)
    c0r, c1r, rdmr = _second_order_einsum(blocks, fock, n, weight)
    assert abs(c0 - c0r) < 1e-12
    for a, b in zip(c1, c1r):
        assert abs(a - b).max() < 1e-12
    for a, b in zip(rdm[0] + rdm[1], rdmr[0] + rdmr[1]):
        assert abs(a - b).max() < 1e-12


@pytest.mark.parametrize('c_os, c_ss, frozen', [(1., 1., None), (1.3, 0., None),
                                                (1.2, 0.4, None), (1., 1., 1),
                                                (0., 1., None)])
def test_second_order_restricted(h2o, c_os, c_ss, frozen):
    mp = pycmf.OBMP2(h2o, frozen=frozen).set(c_os=c_os, c_ss=c_ss)
    e, c, n, fock, ints = _inputs(mp, kick=0.05)
    blocks = mp.make_amplitudes(e, c, n, ints)
    _compare(blocks, fock, n, 2)
    # plain tuples (no relations recorded) take the generic path
    _compare([tuple(b) for b in blocks], fock, n, 2)


@pytest.mark.parametrize('c_os, c_ss', [(1., 1.), (1.2, 0.), (1.1, 0.5)])
def test_second_order_unrestricted(oh, c_os, c_ss):
    mp = pycmf.OBMP2(oh).set(c_os=c_os, c_ss=c_ss)
    e, c, n, fock, ints = _inputs(mp, kick=0.05)
    blocks = mp.make_amplitudes(e, c, n, ints)
    _compare(blocks, fock, n, 1)
    _compare([tuple(b) for b in blocks], fock, n, 1)
    # active-space restriction returns plain tuples
    occ_act = [numpy.arange(x) >= 1 for x in n]
    vir_act = [numpy.arange(x.shape[1] - k) < 6 for x, k in zip(c, n)]
    _compare(amplitudes.restrict_to_active(blocks, occ_act, vir_act), fock, n, 1)


def test_first_order_df_vs_exact(h2o):
    '''The AO route of the DF first-order term against the MO route.'''
    mp = pycmf.OBMP2(h2o)
    e, c, n, fock, ints = _inputs(mp, kick=0.05)
    blocks = mp.make_amplitudes(e, c, n, ints)
    c0, c1 = bch.first_order(ints, blocks, fock, n, 2)
    tb = {k: v.reshape(blocks[0][2].shape) for k, v in bch._plan(blocks)[1].items()}
    from pycmf.mol.integrals import DFInts
    ms = [lib.dot(ints._bov(0), tb[0, 0].reshape(-1, tb[0, 0].shape[2] * tb[0, 0].shape[3]))]
    c0b, c1b = DFInts.first_order_from_m(ints, ms, 2)
    no = n[0]
    bgv = lib.einsum('Qpq,pi,qa->Qia', lib.unpack_tril(next(ints.with_df.loop(10**6))),
                     c[0], c[0][:, no:])
    ref = 2 * lib.einsum('Qpl,Qkl->pk', bgv, ms[0].reshape(-1, no, bgv.shape[2]))
    assert abs(c1b[0][:, :no] - ref).max() < 1e-10
    assert abs(c0 - c0b) < 1e-12


@pytest.mark.parametrize('kind', ['R', 'U'])
def test_shared_jk(h2o, oh, kind):
    '''J and K shared by the HF and Kohn-Sham parts give the energy and Fock
    matrix of the separate PySCF evaluation.'''
    mf = h2o if kind == 'R' else oh
    mp = OBDH(mf, ax=0.5, ac=0.4)
    e, c, n = mp._init_orbitals()
    im = mp.build(e, c, n)
    hf = mp.get_hf()
    mp2 = OBDH(mf, ax=0.5, ac=0.4)
    hf2 = hf.copy()
    hf2.get_veff = lambda *a, **k: type(hf).get_veff(hf2, *a, **k)  # disables sharing
    mp2._hf = hf2
    im2 = mp2.build(e, c, n)
    assert abs(im.e_tot - im2.e_tot) < 1e-10
    for a, b in zip(im.fock_mo, im2.fock_mo):
        assert abs(a - b).max() < 1e-9


def test_fock_shift_same_solution(oh):
    e0 = OBDH(oh, ax=0.5, ac=0.4).set(conv_tol=1e-10).kernel()
    mp = OBDH(oh, ax=0.5, ac=0.4).set(conv_tol=1e-10, fock_shift=0.3, diis_start_grad=1e-2)
    e1 = mp.kernel()
    assert mp.converged
    assert abs(e1 - e0) < 1e-8
    mp = OBDH(oh, ax=0.5, ac=0.4).set(conv_tol=1e-10, fock_shift=0.5, diis=False,
                                       max_cycle=300)
    e2 = mp.kernel()
    assert mp.converged
    assert abs(e2 - e0) < 1e-7


def test_block_pickle():
    import pickle
    t = numpy.arange(16.).reshape(1, 2, 2, 4)
    b = amplitudes.Block(0, 1, t, False)
    b2 = pickle.loads(pickle.dumps(b))
    assert tuple(b2[:2]) == (0, 1) and abs(b2[2] - t).max() == 0


def test_gdm_oodh(oh):
    '''GDM reaches the OO-DH minimum found by DIIS; the returned orbitals and
    intermediates are consistent (the dipole of the relaxed density agrees).'''
    from pycmf.mol.oodh import OODH
    ref = OODH(oh, ax=0.5, ac=0.4).set(conv_tol=1e-10)
    e0 = ref.kernel()
    mp = OODH(oh, ax=0.5, ac=0.4).set(conv_tol=1e-10, solver='gdm')
    e1 = mp.kernel()
    assert mp.converged
    assert abs(e1 - e0) < 1e-8
    d0 = ref.dip_moment(correlated=True, verbose=0)
    d1 = mp.dip_moment(correlated=True, verbose=0)
    assert abs(numpy.asarray(d0) - numpy.asarray(d1)).max() < 1e-4
    # the converged gradient is small in the returned orbital basis
    f = mp.get_fock()
    n = [int(x.sum()) for x in mp.mo_occ]
    assert max(abs(fm[k:, :k]).max() for fm, k in zip(f, n)) < 1e-4


def test_gdm_refused_for_obdh(oh):
    with pytest.raises(NotImplementedError):
        OBDH(oh).set(solver='gdm').kernel()
