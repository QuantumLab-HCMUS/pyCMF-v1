'''Analytic nuclear gradient of OBMP2, O2BMP2, OBDH and O2BDH (density fitting).

Checked against central finite differences of the self-consistent energy (for the
double hybrids on a DFT grid that does not move with the atoms, since the analytic
gradient has no grid response, as PySCF's default) and against the HF and hybrid-DFT
limits of PySCF.
'''

import pytest
from pyscf import dft, gto, scf

import pycmf

H2O = 'O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47'
NH2 = 'N 0 0 0.14; H 0 0.80 -0.50; H 0 -0.80 -0.50'


def _method(mol, kind, grid=None):
    mf = (scf.RHF if mol.spin == 0 else scf.UHF)(mol).run(conv_tol=1e-12)
    if kind == 'OBMP2':
        mp = pycmf.OBMP2(mf)
    elif kind == 'OBMP2-fc':
        mp = pycmf.OBMP2(mf, frozen=1)
    elif kind == 'O2BMP2-fc':
        mp = pycmf.O2BMP2(mf, c_os=1.2, frozen=1)
    elif kind == 'OBDH-fc':
        mp = pycmf.OBDH(mf, frozen=1)
    elif kind == 'O2BMP2':
        mp = pycmf.O2BMP2(mf, c_os=1.2)
    elif kind == 'OBMP2-bch1':
        mp = pycmf.OBMP2(mf, bch_order=1)
    elif kind == 'OBDH':
        mp = pycmf.OBDH(mf)
    else:
        mp = pycmf.O2BDH(mf, c_os=1.2, ax=0.5, ac=0.4)
    mp.density_fit()
    if grid is not None:
        ks = mp.get_ks()
        ks.grids.coords, ks.grids.weights = grid
        ks.grids.non0tab = None
    mp.conv_tol, mp.conv_tol_grad, mp.verbose = 1e-12, 1e-8, 0
    mp.kernel()
    assert mp.converged
    return mp


@pytest.mark.parametrize('atom, spin, kind', [
    (H2O, 0, 'OBMP2'), (H2O, 0, 'O2BMP2'), (H2O, 0, 'OBMP2-bch1'), (NH2, 1, 'OBMP2'),
    (NH2, 1, 'O2BMP2'), (H2O, 0, 'OBDH'), (NH2, 1, 'O2BDH'), (H2O, 0, 'OBMP2-fc'),
    (NH2, 1, 'O2BMP2-fc'), (H2O, 0, 'OBDH-fc')])
def test_finite_difference(atom, spin, kind):
    mol = gto.M(atom=atom, basis='6-31g*', spin=spin, verbose=0)
    mp = _method(mol, kind)
    grid = None
    if 'DH' in kind:
        g = mp.get_ks().grids
        grid = (g.coords.copy(), g.weights.copy())
        mp = _method(mol, kind, grid)
    de = mp.nuc_grad_method().kernel()
    h = 1e-4
    for atm, x in ((0, 2), (1, 1)):
        e = []
        for s in (1, -1):
            c = mol.atom_coords().copy()
            c[atm, x] += s * h
            e.append(_method(mol.set_geom_(c, unit='Bohr', inplace=False), kind, grid).e_tot)
        assert abs(de[atm, x] - (e[0] - e[1]) / (2 * h)) < 1e-7
    if grid is None:
        assert abs(de.sum(0)).max() < 1e-10


@pytest.mark.parametrize('spin', [0, 1])
def test_hf_and_hybrid_limits(spin):
    mol = gto.M(atom=H2O if spin == 0 else NH2, basis='6-31g', spin=spin, verbose=0)
    mf = (scf.RHF if spin == 0 else scf.UHF)(mol).run(conv_tol=1e-12)
    mp = pycmf.OBMP2(mf, c_os=0., c_ss=0.).density_fit()
    mp.conv_tol, mp.conv_tol_grad, mp.verbose = 1e-12, 1e-8, 0
    mp.kernel()
    ref = mf.nuc_grad_method().kernel()
    assert abs(mp.nuc_grad_method().kernel() - ref).max() < 1e-7

    ks = (dft.RKS if spin == 0 else dft.UKS)(mol)
    ks.xc = '0.53*HF + 0.47*B88, 1.0*LYP'
    ks.conv_tol = 1e-12
    ks.kernel()
    mp = pycmf.OBDH(mf, xc=ks.xc, ac=0.).density_fit()
    mp.get_ks().grids = ks.grids
    mp.conv_tol, mp.conv_tol_grad, mp.verbose = 1e-12, 1e-8, 0
    mp.kernel()
    assert abs(mp.e_tot - ks.e_tot) < 1e-8
    assert abs(mp.nuc_grad_method().kernel() - ks.nuc_grad_method().kernel()).max() < 1e-7


def test_not_available():
    mol = gto.M(atom=H2O, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run()
    with pytest.raises(NotImplementedError):
        pycmf.OBMP2(mf).nuc_grad_method()
    mp = pycmf.OBMP2(mf).density_fit()
    mp.fno_thresh = 1e-4
    with pytest.raises(NotImplementedError):
        mp.nuc_grad_method()


def test_geometry_optimization():
    '''geomeTRIC through the gradient scanner; the optimised geometry is a stationary
    point of the energy (finite differences).'''
    pytest.importorskip('geometric')
    from pyscf.geomopt.geometric_solver import optimize
    mol = gto.M(atom=H2O, basis='6-31g', verbose=0)
    mp = _method(mol, 'O2BMP2')
    mol_eq = optimize(mp, maxsteps=30)
    mp = _method(mol_eq, 'O2BMP2')
    assert abs(mp.nuc_grad_method().kernel()).max() < 3e-4
    h = 1e-3
    c = mol_eq.atom_coords().copy()
    c[1, 2] += h
    assert _method(mol_eq.set_geom_(c, unit='Bohr', inplace=False), 'O2BMP2').e_tot > mp.e_tot


@pytest.mark.parametrize('kind', ['OBMP2', 'OBDH'])
def test_aux_blocks(kind):
    '''The three-index integrals read in blocks of auxiliary shells give the same
    gradient as one block.'''
    mol = gto.M(atom=H2O, basis='6-31g*', verbose=0)
    mp = _method(mol, kind)
    ref = mp.nuc_grad_method().kernel()
    g = mp.nuc_grad_method()
    g._blk_mb = lambda: 1e-6                  # one auxiliary shell per block
    assert abs(g.kernel() - ref).max() < 1e-11
