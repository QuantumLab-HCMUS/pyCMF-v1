'''Restricted open-shell one-body double hybrids (ROOBDH, ROO2BDH), DIIS and
restarts of RO-OBMP2.'''

import pytest
from pyscf import dft, gto, scf

import pycmf
from pycmf.mol.obdh import OBDH, ROO2BDH, ROOBDH
from pycmf.mol.roobmp2 import ROOBMP2

pytestmark = pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')

HCO = 'C 0 0 0; O 0 0 1.18; H 0 0.94 -0.58'


@pytest.fixture(scope='module')
def hco():
    mol = gto.M(atom=HCO, spin=1, basis='6-31g*', verbose=0)
    return mol, scf.ROHF(mol).run(conv_tol=1e-12)


def test_roobmp2_diis(hco):
    '''DIIS changes the path, not the solution.'''
    mol, rohf = hco
    e0 = ROOBMP2(rohf).set(diis=False, conv_tol=1e-11, max_cycle=200).kernel()
    m = ROOBMP2(rohf).set(conv_tol=1e-11)
    assert m.diis
    e1 = m.kernel()
    assert m.converged
    assert abs(e1 - e0) < 1e-8


@pytest.mark.parametrize('kind', ['roobmp2', 'uobmp2'])
def test_restart(hco, kind):
    '''A second kernel() starts from the converged orbitals and orbital
    energies, so it stops after a few cycles with the same energy.'''
    mol, rohf = hco
    m = ROOBMP2(rohf) if kind == 'roobmp2' else pycmf.OBMP2(rohf.to_uhf())
    m.conv_tol = 1e-10
    e0 = m.kernel()
    cycles = []
    m.verbose = 4
    m.stdout = type('S', (), {'write': lambda self, x: cycles.append(x.count('cycle=')),
                              'flush': lambda self: None})()
    e1 = m.kernel()
    assert m.converged
    assert abs(e1 - e0) < 1e-9
    assert sum(cycles) <= 3


def test_closed_shell_limit():
    '''For a closed shell ROOBDH is the restricted OBDH.'''
    mol = gto.M(atom='O 0 0 0; H 0 0 0.97; H 0 0.94 -0.24', basis='6-31g*', verbose=0)
    e_ro = ROOBDH(scf.ROHF(mol).run(conv_tol=1e-12), xc='PBE-QIDH').set(conv_tol=1e-10).kernel()
    e_r = OBDH(scf.RHF(mol).run(conv_tol=1e-12), xc='PBE-QIDH').set(conv_tol=1e-10).kernel()
    assert abs(e_ro - e_r) < 1e-8


def test_one_electron_limit():
    '''One electron: ROOBDH = UOBDH = the hybrid functional of the HF orbital.'''
    mol = gto.M(atom='H 0 0 0; H 0 0 1.0', charge=1, spin=1, basis='6-31g*', verbose=0)
    e_ro = ROOBDH(scf.ROHF(mol).run(conv_tol=1e-12), xc='PBE-QIDH').kernel()
    e_u = OBDH(scf.UHF(mol).run(conv_tol=1e-12), xc='PBE-QIDH').kernel()
    assert abs(e_ro - e_u) < 1e-9


@pytest.mark.parametrize('xc', ['PBE0', 'B3LYP'])
def test_roks_limit(hco, xc):
    '''Without the correlation part ROOBDH is ROKS (nondegenerate radical).'''
    mol, rohf = hco
    ks = dft.ROKS(mol)
    ks.xc = xc
    ks.conv_tol = 1e-12
    e_ks = ks.kernel()
    m = ROOBDH(rohf, xc=xc, ac=0.).set(conv_tol=1e-11)
    assert abs(m.kernel() - e_ks) < 1e-8


def test_hf_limit(hco):
    '''HF exchange only and a_c = 1: ROOBDH is RO-OBMP2.'''
    mol, rohf = hco
    e1 = ROOBDH(rohf, xc='HF', ac=1.).set(conv_tol=1e-10).kernel()
    e2 = ROOBMP2(rohf).set(conv_tol=1e-10).kernel()
    assert abs(e1 - e2) < 1e-9


def test_roo2bdh(hco):
    mol, rohf = hco
    with pytest.raises(ValueError):
        ROO2BDH(rohf)
    m = ROO2BDH(rohf, c_os=1.3, xc='PBE-QIDH')
    assert (m.c_os, m.c_ss) == (1.3, 0.)
    assert abs(m.ax - 3**(-1. / 3)) < 1e-12 and abs(m.ac - 1. / 3) < 1e-12
    m.kernel()
    assert m.converged
    assert abs(m.spin_square()[0] - .75) < 1e-10
    # the unrestricted counterpart is spin contaminated and lower in energy
    mu = pycmf.O2BDH(rohf.to_uhf(), c_os=1.3, xc='PBE-QIDH').run()
    assert mu.spin_square()[0] > .75 + 1e-4
    assert mu.e_tot < m.e_tot


def test_requires_rohf():
    mol = gto.M(atom='H 0 0 0; H 0 0 0.9', spin=2, basis='6-31g', verbose=0)
    with pytest.raises(TypeError):
        ROOBDH(scf.UHF(mol).run())
