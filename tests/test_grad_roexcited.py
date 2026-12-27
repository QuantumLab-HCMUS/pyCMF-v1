'''Analytic RO / ES-RO / ROSS gradients (pycmf.grad.roexcited) against central finite
differences of the energy, and the p-q condition of ROSS.'''

import numpy
import pytest
from pyscf import gto, scf

from pycmf.grad.roexcited import ROGradients, ROSSGradients
from pycmf.mol.roexcited import ROSSOBMP2, ESROOBMP2, configuration
from pycmf.mol.roobmp2 import ROOBMP2

BASIS, AUX = '6-31g', 'cc-pvdz-ri'
H = 1e-4   # Bohr
O2B = dict(c_os=1.2, c_ss=0.)


def _mol(atoms, spin=0, unit='Bohr'):
    return gto.M(atom=atoms, basis=BASIS, spin=spin, unit=unit, verbose=0)


def _fd(energy, atoms, comps):
    out = []
    for a, x in comps:
        e = []
        for s in (1, -1):
            at = [(sym, list(c)) for sym, c in atoms]
            at[a][1][x] += s * H
            e.append(energy(at))
        out.append((e[0] - e[1]) / (2 * H))
    return numpy.array(out)


CH2 = [('C', [0., 0., 0.2]), ('H', [0., 1.87, -0.95]), ('H', [0.1, -1.85, -0.9])]
H2O = [('O', [0., 0., 0.23]), ('H', [0., 1.43, -0.89]), ('H', [0.1, -1.42, -0.94])]
# HCHO without symmetry: p-q mixing allowed
HCHO = [('C', [-0.06, 0.04, -1.13]), ('O', [0.02, -0.02, 1.36]),
        ('H', [0.66, 1.76, -2.12]), ('H', [0.09, -1.70, -2.31])]


def _ro(atoms, kw):
    mp = ROOBMP2(scf.ROHF(_mol(atoms, spin=2)).run(conv_tol=1e-12)).set(**kw).density_fit(AUX)
    mp.conv_tol, mp.conv_tol_grad = 1e-12, 1e-9
    mp.kernel()
    assert mp.converged
    return mp


def _esro(atoms, kw):
    mol = _mol(atoms)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    n = mol.nelectron // 2
    molt = mol.copy()
    molt.spin = 2
    molt.build()
    mp = ESROOBMP2(scf.ROHF(molt), mf.mo_coeff, configuration(mf, [n - 1], [n]))
    mp = mp.set(**kw).density_fit(AUX)
    mp.conv_tol, mp.conv_tol_grad = 1e-12, 1e-9
    mp.kernel()
    assert mp.converged
    return mp


def _ross(atoms, kw, pq, theta=0.):
    mol = _mol(atoms)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    n = mol.nelectron // 2
    if theta:
        c, s = numpy.cos(theta), numpy.sin(theta)
        C = mf.mo_coeff.copy()
        C[:, n - 1] = c * mf.mo_coeff[:, n - 1] + s * mf.mo_coeff[:, n]
        C[:, n] = -s * mf.mo_coeff[:, n - 1] + c * mf.mo_coeff[:, n]
        mf.mo_coeff = C
    r = ROSSOBMP2(mf, n - 1, n, pq_condition=pq, conv_tol=1e-12, conv_tol_grad=1e-9,
                  max_cycle=500, **kw)
    r.mp.density_fit(AUX)
    r.kernel()
    assert r.converged
    return r


COMPS = [(0, 2), (1, 1), (2, 0)]


@pytest.mark.parametrize('kw', [{}, O2B])
def test_ro_high_spin(kw):
    de = _ro(CH2, kw).nuc_grad_method().kernel()
    assert isinstance(_ro(CH2, kw).nuc_grad_method(), ROGradients)
    fd = _fd(lambda at: _ro(at, kw).e_tot, CH2, COMPS)
    assert abs(numpy.array([de[a, x] for a, x in COMPS]) - fd).max() < 1e-7
    assert abs(de.sum(0)).max() < 1e-10


def test_esro_triplet():
    de = ROGradients(_esro(H2O, O2B)).kernel()
    fd = _fd(lambda at: _esro(at, O2B).e_tot, H2O, COMPS)
    assert abs(numpy.array([de[a, x] for a, x in COMPS]) - fd).max() < 1e-7


def test_ross_frozen_symmetric():
    '''frozen p-q: exact when symmetry forbids the mixing (H2O, b1 -> a1 in Cs)'''
    at = [('O', [0., 0., 0.23]), ('H', [0., 1.43, -0.89]), ('H', [0., -1.42, -0.94])]
    r = _ross(at, O2B, 'frozen')
    de = r.nuc_grad_method().kernel()
    fd = _fd(lambda a: _ross(a, O2B, 'frozen').e_tot, at, [(0, 2), (1, 1), (2, 2)])
    assert abs(numpy.array([de[0, 2], de[1, 1], de[2, 2]]) - fd).max() < 1e-7


def test_ross_fbar_unique():
    '''Fbar_pq = 0: the solution does not depend on the start orbitals (frozen does)'''
    e = [_ross(HCHO, O2B, 'fbar', th).e_tot for th in (0., .05, -.05)]
    assert max(e) - min(e) < 1e-9
    e = [_ross(HCHO, O2B, 'frozen', th).e_tot for th in (0., .05, -.05)]
    assert max(e) - min(e) > 1e-6


def test_ross_fbar_gradient():
    r = _ross(HCHO, O2B, 'fbar')
    g = ROSSGradients(r)
    de = g.kernel()
    comps = [(0, 2), (1, 0), (2, 1), (3, 2)]
    fd = _fd(lambda at: _ross(at, O2B, 'fbar').e_tot, HCHO, comps)
    assert abs(numpy.array([de[a, x] for a, x in comps]) - fd).max() < 1e-7
    X = numpy.array([c for _, c in HCHO])
    assert abs(de.sum(0)).max() < 1e-10
    assert abs(numpy.cross(X, de).sum(0)).max() < 1e-9
