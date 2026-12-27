'''Spin-pure RO excited states (pycmf.mol.roexcited): ROSS singlets, high-spin
ES-RO triplets, closed-shell doubles, RO-OBDF, double hybrids and the
spin-polarization corrections.

Reference values: the benchmark scripts these functions were taken from
(water/cc-pVDZ, HOMO -> LUMO), reproduced to 1e-12 Ha.'''

import pytest
from pyscf import gto, scf

import pycmf
from pycmf.mol.obmp2 import OBLCCD
from pycmf.mol.roexcited import (ESROOBDH, ESROOBLCCD, ESROOBMP2, ROSSOBDH, ROSSOBLCCD,
                                 ROSSOBMP2, build_roobdf, build_ross_obdf, configuration,
                                 es_correction, pick_root, ross_correction, solve_cas)
from pycmf.mol.roobmp2 import ROOBMP2

pytestmark = pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
REF = {  # OBMP2 (c_os = c_ss = 1)
    'gs': -76.2312896416401, 'gs_obdf': -76.23354115647103,
    'S': -75.9187233255575, 'sp_S': -0.004101313316305569, 'S_obdf': -75.92414591437446,
    'T': -75.94323260277399, 'sp_T': -0.002624797959277561, 'T_obdf': -75.9466769272041,
    'D': -75.41427927366773,
    'b2gp_S': -76.029156962358, 'b2gp_T': -76.04912557755242,
}
# OBLCCD (regression values of this implementation)
REF_LCCD = {'gs': -76.24310511454505, 'S': -75.93904744132803, 'T': -75.962319455845}


@pytest.fixture(scope='module')
def water():
    mk = lambda s=0: gto.M(atom=WATER, basis='cc-pvdz', spin=s, verbose=0)
    mol = mk()
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    n = mol.nelectron // 2
    return mk, mf, n - 1, n


def test_configuration(water):
    mk, mf, i, a = water
    occ = configuration(mf, [i], [a])
    assert occ[i] == 1 and occ[a] == 1 and occ.sum() == mf.mo_occ.sum()
    occ = configuration(mf, [i, i], [a, a])
    assert occ[i] == 0 and occ[a] == 2
    with pytest.raises(ValueError):
        configuration(mf, [a], [i])


def test_ground_and_obdf(water):
    mk, mf, i, a = water
    g = pycmf.OBMP2(mf).run()
    assert abs(g.e_tot - REF['gs']) < 1e-8
    e = solve_cas(build_roobdf(g, 6, i - 2), 0, nroots=1)[0][0]
    assert abs(e - REF['gs_obdf']) < 1e-8


def test_ross_singlet(water):
    mk, mf, i, a = water
    r = ROSSOBMP2(mf, i, a)
    e = r.kernel()
    assert r.converged
    assert abs(e - REF['S']) < 1e-8
    assert abs(e - (2 * r.e_M - r.e_T)) < 1e-10
    assert abs(ross_correction(r) - REF['sp_S']) < 1e-8
    H = build_ross_obdf(r, 6, i - 2)
    ee, c, occ, _ = solve_cas(H, 0, nroots=4)
    k, dist = pick_root(occ, H.ref_occ)
    assert dist < .1
    assert abs(ee[k] - REF['S_obdf']) < 1e-8
    # restart from the converged orbitals: same solution
    r2 = ROSSOBMP2(mf, i, a)
    assert abs(r2.kernel(C0=r.C) - e) < 1e-8


def test_es_triplet(water):
    mk, mf, i, a = water
    mt = scf.ROHF(mk(2)).run(conv_tol=1e-9)
    es = ESROOBMP2(mt, mf.mo_coeff, configuration(mf, [i], [a])).run()
    assert es.converged
    assert abs(es.e_tot - REF['T']) < 1e-8
    assert abs(es.spin_square()[0] - 2.) < 1e-8
    assert abs(es_correction(es) - REF['sp_T']) < 1e-8
    H = build_roobdf(es, 6, i - 2)
    ee, c, occ, _ = solve_cas(H, 2, nroots=4, ms=1)
    k, _ = pick_root(occ, H.ref_occ)
    assert abs(ee[k] - REF['T_obdf']) < 1e-8
    # triplet below the open-shell singlet of the same configuration
    assert es.e_tot < REF['S']


def test_es_aufbau_is_roobmp2():
    '''With the Aufbau configuration of a high-spin ground state ESROOBMP2
    reproduces ROOBMP2.'''
    mol = gto.M(atom='C 0 0 0; H 0 0.99 0.62; H 0 -0.99 0.62', basis='6-31g*', spin=2, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-11)
    e0 = ROOBMP2(mf).set(conv_tol=1e-10).kernel()
    e1 = ESROOBMP2(mf, mf.mo_coeff, mf.mo_occ).set(conv_tol=1e-10).kernel()
    assert abs(e1 - e0) < 1e-7


def test_double(water):
    mk, mf, i, a = water
    mr = scf.ROHF(mf.mol)
    mr.mo_coeff, mr.mo_occ, mr.e_tot = mf.mo_coeff, mf.mo_occ, mf.e_tot
    d = ESROOBMP2(mr, mf.mo_coeff, configuration(mf, [i, i], [a, a]))
    d.freeze_pairs = [(a, i)]
    d.run()
    assert d.converged
    assert abs(d.e_tot - REF['D']) < 1e-8


def test_spin_mismatch(water):
    mk, mf, i, a = water
    with pytest.raises(ValueError):
        ESROOBMP2(scf.ROHF(mk(0)), mf.mo_coeff, configuration(mf, [i], [a]))


@pytest.mark.slow
def test_double_hybrids(water):
    mk, mf, i, a = water
    r = ROSSOBDH(mf, i, a, ax=.65, ac=.36, c_os=1., c_ss=1., max_cycle=200)
    r.kernel()
    assert abs(r.e_tot - REF['b2gp_S']) < 1e-8
    mt = scf.ROHF(mk(2)).run(conv_tol=1e-9)
    es = ESROOBDH(mt, mf.mo_coeff, configuration(mf, [i], [a]), ax=.65, ac=.36).run()
    assert abs(es.e_tot - REF['b2gp_T']) < 1e-8


def test_unrestricted(water):
    '''U-OBDF, triplet starts and the BS-pair overlap (values of the benchmark
    script run_u.py on the same system).'''
    from pycmf.mol import excited
    from pycmf.mol.roexcited import bs_pair_overlap, triplet_starts, uobdf_state, yamaguchi
    mk, mf, i, a = water
    mbs = excited.mom_excitation(mf, hole=i, particle=a, spin=1, conv_tol=1e-9)

    def uob(m):
        return pycmf.UOBMP2(m).set(occupation='imom', c_os=1., c_ss=1.).run()

    bs = uob(mbs)
    (cs, occ) = triplet_starts(mf, mbs, i, a)['bs']
    mt = scf.addons.mom_occ(scf.UHF(mk(2)), cs, occ)
    mt.conv_tol = 1e-9
    mt.kernel(mt.make_rdm1(cs, occ))
    t = uob(mt)
    assert abs(t.e_tot - -75.94658348510134) < 1e-8
    ov_q, ov_p = bs_pair_overlap(t, mbs, mf, i, a)
    assert ov_q > .99 and ov_p > .99
    s2b, s2t = bs.spin_square()[0], t.spin_square()[0]
    ey = yamaguchi(bs.e_tot, s2b, t.e_tot, s2t)
    assert ey > bs.e_tot > t.e_tot          # singlet above the BS mixture above the triplet
    rt = uobdf_state(t, 8)
    assert abs(rt['e_tot'] - -75.95294449473147) < 1e-8 and abs(rt['s2'] - 2.00195) < 1e-4
    rb = uobdf_state(bs, 8)
    assert abs(rb['e_tot'] - -75.94137066268074) < 1e-8 and abs(rb['s2'] - 1.17153) < 1e-4


def test_lccd(water):
    '''RO-OBLCCD triplet and open-shell singlet.  Without the internal
    amplitude the LCCD equations of the mixed determinant are well behaved
    (on the single mixed determinant that amplitude is about 2.4).'''
    mk, mf, i, a = water
    assert abs(OBLCCD(mf, conv_tol=1e-10).run().e_tot - REF_LCCD['gs']) < 1e-8
    mt = scf.ROHF(mk(2)).run(conv_tol=1e-9)
    t = ESROOBLCCD(mt, mf.mo_coeff, configuration(mf, [i], [a]), conv_tol=1e-10).run()
    assert t.converged and abs(t.spin_square()[0] - 2.) < 1e-8
    assert abs(t.e_tot - REF_LCCD['T']) < 1e-7
    r = ROSSOBLCCD(mf, i, a, conv_tol=1e-9)
    e = r.kernel()
    assert r.converged
    assert abs(e - REF_LCCD['S']) < 1e-7
    assert abs(e - (2 * r.e_M - r.e_T)) < 1e-10
    assert REF_LCCD['T'] < e
    r.set_det('M')
    amp = r.mp._t_last[0][0, 1]
    c = r.ncore
    assert amp[c, 0, c, 0] == 0. and abs(amp).max() < .1


def test_roobdf_density_fitting_matches_obdf():
    '''With density fitting the RO-OBDF Hamiltonian uses the integrals of the
    dressing: closed shell, it is the OBDF Hamiltonian.'''
    from pycmf.downfold.obdf import OBDF
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-11)
    g = pycmf.OBMP2(mf).run()
    e_ro = solve_cas(build_roobdf(g, 6, 2), 0, nroots=1)[0][0]
    e = OBDF(g, 6, 6).kernel()
    e = e[0] if isinstance(e, tuple) else e
    assert abs(e_ro - e) < 1e-9
