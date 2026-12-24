'''Configurations beyond same-spin singles for NOCI: doubles, Ms = 1 triplets,
core holes and charge transfer (pycmf.mol.excited, pycmf.mol.noci.make_basis).'''

import numpy
import pytest
from pyscf import gto, scf

from pycmf.mol import excited, noci
from fci_reference import FCISpace

pytestmark = pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')


@pytest.fixture(scope='module')
def water():
    '''Distorted water, STO-3G (5 occupied, 2 virtual orbitals): FCI is cheap.'''
    mol = gto.M(atom='O 0 0 0.05; H 0.1 0.78 -0.47; H -0.05 -0.74 -0.45',
                basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    return mol, mf


def test_labels():
    assert excited.configuration_label([(4, 5, 0)]) == 'h4_p5_a'
    assert excited.configuration_label([(4, 'b', 5, 'b')]) == 'h4_p5_b'
    assert excited.configuration_label([(4, 5, 0), (4, 5, 1)]) == 'h4a_h4b_p5a_p5b'
    assert excited.configuration_label([(4, 1, 5, 0)]) == 'h4b_p5a'
    assert (excited.configuration_label([(3, 5, 0), (4, 6, 1)])
            != excited.configuration_label([(3, 5, 1), (4, 6, 0)]))


def test_occupation_checks(water):
    mol, mf = water
    occ, dspin = excited.configuration_occupation(mf, [(4, 5, 0), (4, 5, 1)])
    assert dspin == 0 and occ[0, 4] == occ[1, 4] == 0 and occ[0, 5] == occ[1, 5] == 1
    occ, dspin = excited.configuration_occupation(mf, [(4, 1, 5, 0)])
    assert dspin == 2 and occ[0].sum() == 6 and occ[1].sum() == 4
    with pytest.raises(ValueError):
        excited.configuration_occupation(mf, [(4, 5, 0), (4, 6, 0)])  # hole emptied twice
    with pytest.raises(ValueError):
        excited.configuration_occupation(mf, [(4, 5, 0), (3, 5, 0)])  # particle filled twice
    with pytest.raises(ValueError):
        excited.configuration_occupation(mf, [(4, 5)])


def test_mom_configuration_reduces_to_singles(water):
    '''One move reproduces mom_excitation (same spin) and mom_triplet (spin flip).'''
    mol, mf = water
    e1 = excited.mom_configuration(mf, [(4, 5, 1)]).e_tot
    assert abs(e1 - excited.mom_excitation(mf, 4, 5, 1).e_tot) < 1e-9
    t = excited.mom_configuration(mf, [(4, 1, 5, 0)])
    assert t.mol.spin == 2
    assert abs(t.e_tot - excited.mom_triplet(mf, 4, 5).e_tot) < 1e-9


def test_closed_shell_double(water):
    '''i^2 -> a^2 converges to a closed-shell (S^2 = 0) determinant that keeps
    the double occupation of a.'''
    mol, mf = water
    d = excited.mom_configuration(mf, [(4, 5, 0), (4, 5, 1)])
    assert d.converged
    assert abs(d.spin_square()[0]) < 1e-6
    s1e = mol.intor_symmetric('int1e_ovlp')
    for s in (0, 1):
        occ = d.mo_coeff[s][:, d.mo_occ[s] > .5]
        a = mf.mo_coeff[s][:, 5]
        assert numpy.linalg.norm(occ.T @ s1e @ a) > .9
    assert d.e_tot > excited.mom_excitation(mf, 4, 5, 0).e_tot


def test_double_configurations(water):
    mol, mf = water
    c = excited.double_configurations(mf, [(4, 5), (3, 6)])
    assert [x[0] for x in c] == ['h4a_h4b_p5a_p5b', 'h3a_h3b_p6a_p6b']
    c = excited.double_configurations(mf, [(4, 5), (3, 6)], open_shell=True)
    assert len(c) == 2 + 4
    assert all(excited.configuration_occupation(mf, x[1])[1] == 0 for x in c)
    gaps = [x[2] for x in c]
    assert gaps == sorted(gaps)
    c = excited.double_configurations(mf, [(4, 5), (4, 6)], open_shell=True)
    assert len(c) == 2 + 2          # i^2 -> a b: two determinants


def test_doubles_in_noci_against_fci(water):
    '''OBMP2 singles and doubles: NOCI matrices equal the FCI expectation values;
    the doubles add roots and the roots stay spin-pure (S^2 = 0 or 2).'''
    mol, mf = water
    chans = [(4, 5), (3, 5), (4, 6)]
    conf = excited.double_configurations(mf, chans)
    labels, states = noci.make_basis(mf, chans, configurations=conf)
    assert labels[-3:] == [c[0] for c in conf]
    m = noci.NOCI(states, labels)
    S, H, D, S2 = m.build()
    space = FCISpace(mol, mf.mo_coeff[0], mol.nelec)
    S0, H0, D0, S20 = space.matrices([d.occ_coeff for d in m.determinants])
    assert abs(S - S0).max() < 1e-10
    assert abs(H - H0).max() < 1e-9
    assert abs(D - D0).max() < 1e-9
    m.kernel('bare')
    assert (numpy.minimum(abs(m.spin_square), abs(m.spin_square - 2)) < .05).all()
    n_without = len(noci.NOCI(states[:-3], labels[:-3]).kernel('bare'))
    assert len(m.e) == n_without + 3


def test_triplet_basis(water):
    '''Ms = 1 basis without the ground state; matrices equal FCI at (6, 4) electrons.'''
    mol, mf = water
    conf = excited.triplet_configurations([(4, 5), (3, 5)])
    labels, states = noci.make_basis(mf, [], configurations=conf,
                                     include_gs=False)
    assert labels == ['h4b_p5a', 'h3b_p5a']
    assert all(st.mol.spin == 2 for st in states)
    m = noci.NOCI(states, labels)
    e = m.kernel('bare')
    assert all(d.nelec == (6, 4) for d in m.determinants)
    assert e[0] <= min(numpy.diag(m.h_bare) / numpy.diag(m.s)) + 1e-9
    assert abs(m.spin_square - 2).max() < .1
    space = FCISpace(mol, mf.mo_coeff[0], (6, 4))
    S0, H0, _, _ = space.matrices([d.occ_coeff for d in m.determinants])
    assert abs(m.s - S0).max() < 1e-10 and abs(m.h_bare - H0).max() < 1e-9


def test_core_channels(water):
    mol, mf = water
    ch = excited.select_core_channels(mf, ['O'], nvirt=2)
    assert {h for h, _, _ in ch} == {0}
    assert [p for _, p, _ in ch] == [5, 6]
    with pytest.raises(ValueError):
        excited.select_core_channels(mf, ['H'])  # no core orbital on H
    d = excited.mom_configuration(mf, [(0, 5, 0)])
    assert d.converged
    occ = d.mo_coeff[0][:, d.mo_occ[0] > .5]
    s1e = mol.intor_symmetric('int1e_ovlp')
    assert numpy.linalg.norm(occ.T @ s1e @ mf.mo_coeff[0][:, 0]) < .3  # the hole stays


def test_ct_channels():
    '''He ... H2 at 6 Angstrom: CT channels have the hole on He and the
    particle on H2 (and the reverse with both_directions).'''
    mol = gto.M(atom='He 0 0 0; H 0 0 6; H 0 0 6.74', basis='6-31g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    ch = excited.select_ct_channels(mf, ['He'], ['H'])
    assert ch
    c = mf.mo_coeff[0]
    wd = excited._ao_weights(mol, c, [0])
    wa = excited._ao_weights(mol, c, [1, 2])
    assert all(wd[h] > .8 and wa[p] > .8 for h, p, _ in ch)
    both = excited.select_ct_channels(mf, ['He'], ['H'], both_directions=True)
    assert len(both) > len(ch)
    with pytest.raises(ValueError):
        excited.select_ct_channels(mf, ['He', 1], ['H'])

