'''kappa-regularized OBMP2 amplitudes (experimental).'''
import numpy
import pytest
from pyscf import gto, scf

import pycmf
from pycmf.core import amplitudes


@pytest.fixture(scope='module')
def h4():
    mol = gto.M(atom=[('H', (0, 0, 1.5 * i)) for i in range(4)], basis='cc-pvdz',
                verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-11)


def _kappa_mp2(mf, kappa):
    from pyscf import ao2mo
    nocc = mf.mol.nelectron // 2
    co, cv = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    ov = ao2mo.general(mf.mol, (co, cv, co, cv), compact=False)
    ov = ov.reshape(nocc, cv.shape[1], nocc, cv.shape[1])
    e = mf.mo_energy
    eia = e[:nocc, None] - e[None, nocc:]
    d = eia[:, :, None, None] + eia[None, None]
    t = ov * (1 - numpy.exp(kappa * d))**2 / d
    return numpy.einsum('iajb,iajb', t, 2 * ov - ov.transpose(0, 3, 2, 1))


def test_blocks_give_kappa_mp2(h4):
    mp = pycmf.OBMP2(h4)
    c, e, n = [h4.mo_coeff], [h4.mo_energy], [2]
    ints = mp.ao2mo().update(c, n)
    plain = amplitudes.make_blocks(ints, e, n)
    big = amplitudes.make_blocks(ints, e, n, kappa=1e8)
    for a, b in zip(plain, big):
        assert abs(a[2] - b[2]).max() < 1e-14
    ss, os_ = amplitudes.make_blocks(ints, e, n, kappa=1.45)
    ov = ints.ovov(0, 0)
    e2 = (numpy.einsum('iajb,iajb', ss[2], ov) - numpy.einsum('iajb,ibja', ss[2], ov)
          + numpy.einsum('iajb,iajb', os_[2], ov))
    assert abs(e2 - _kappa_mp2(h4, 1.45)) < 1e-12
    with pytest.raises(ValueError):
        amplitudes.make_blocks(ints, e, n, kappa=0.)


def test_kappa_obmp2_and_obdf(h4):
    ref = pycmf.OBMP2(h4).run()
    mp = pycmf.OBMP2(h4)
    mp.kappa = 1e8
    mp.run()
    assert abs(mp.e_tot - ref.e_tot) < 1e-8
    mp = pycmf.OBMP2(h4)
    mp.kappa = 1.45
    mp.run()
    assert mp.converged
    # damped amplitudes: less correlation than plain OBMP2 here
    assert mp.e_tot > ref.e_tot
    e = pycmf.OBDF(mp, 4, 4).kernel()
    assert numpy.isfinite(e)


def test_kappa_rejected(h4):
    mp = pycmf.OBMP2(h4)
    mp.kappa = 1.
    mp.occupation = 'mom'
    with pytest.raises(NotImplementedError):
        mp.make_amplitudes([h4.mo_energy], [h4.mo_coeff], [2])
