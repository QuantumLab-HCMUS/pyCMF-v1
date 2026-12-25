'''qcsolver.sqd: OBDF reference, configuration recovery and two-phase OBDF-Guide SQD.'''

import numpy
import pytest

pytest.importorskip('openfermion')
pytest.importorskip('qiskit_addon_sqd')

from pyscf import fci, gto, scf  # noqa: E402

import pycmf  # noqa: E402
from pycmf.qcsolver import sqd  # noqa: E402


@pytest.fixture(scope='module')
def h6_inputs():
    mol = gto.M(atom=[['H', (0, 0, 0.9 * i)] for i in range(6)], basis='6-31g', verbose=0)
    mp = pycmf.OBMP2(scf.RHF(mol).run(conv_tol=1e-12), verbose=0).run()
    ham = pycmf.OBDF(mp, ncas=8, nelecas=6).build()
    inp = sqd.obdf_sqd_inputs(ham)
    e_fci = fci.direct_spin1.FCI().kernel(inp['h1'], inp['h2'], inp['norb'], inp['nelec'])[0]
    return inp, e_fci + inp['e_core']


def test_inputs(h6_inputs):
    inp, _ = h6_inputs
    na = inp['nelec'][0]
    nv = inp['norb'] - na
    assert inp['t2'].shape == (na, nv, na, nv)
    assert inp['t1'].shape == (na, nv)
    # opposite-spin MP2 amplitudes are symmetric under (ia) <-> (jb)
    assert numpy.allclose(inp['t2'], inp['t2'].transpose(2, 3, 0, 1))
    for occ in inp['occupancies']:
        assert abs(occ.sum() - na) < 1e-10
        assert numpy.all((occ >= 0) & (occ <= 1))
    f = sqd.active_fock(inp['h1'], inp['h2'], na)
    assert numpy.allclose(f, f.T)


def test_prior_tables_and_reference(h6_inputs):
    inp, _ = h6_inputs
    na, norb = inp['nelec'][0], inp['norb']
    s1, tss = sqd.prior_tables(inp['t2'], inp['t1'])
    assert numpy.all(s1 >= numpy.round(numpy.abs(inp['t1']), 10) - 1e-12)
    assert numpy.allclose(tss, tss.transpose(0, 3, 2, 1))       # |t_ab - t_ba| symmetric in (p, p')
    assert numpy.allclose(numpy.einsum('ipip->ip', tss), 0)      # no double occupation of a spin orbital
    kept = sqd.hf_reference((s1, tss), na, norb, 1e-5)
    hf = (1 << na) - 1
    assert kept[hf] == 1.0
    assert all(bin(s).count('1') == na for s in kept)
    for s, pi in kept.items():
        assert pi >= 1e-5
        if s != hf:
            assert pi == pytest.approx(sqd.string_prior(s, na, norb, s1, tss, {}))
    # single excitation i -> a has prior >= s1[i, a]
    s = hf ^ 1 ^ (1 << na)
    assert sqd.string_prior(s, na, norb, s1, tss, {}) >= s1[0, 0] - 1e-12


def test_flip_probs_match_library():
    from qiskit_addon_sqd.configuration_recovery import _p_flip_0_to_1, _p_flip_1_to_0
    occ = numpy.linspace(0, 1, 9)
    p01, p10 = sqd.flip_probs(occ, 3)
    ratio = 3 / 9
    assert numpy.allclose(p01, [_p_flip_0_to_1(ratio, x, 0.01) for x in occ])
    assert numpy.allclose(p10, [_p_flip_1_to_0(ratio, x, 0.01) for x in occ])


def test_recovery_fixes_particle_number(h6_inputs):
    inp, _ = h6_inputs
    norb, (na, nb) = inp['norb'], inp['nelec']
    m, p = sqd.bit_array_to_arrays(sqd.uniform_bit_array(300, 2 * norb, seed=3))
    kept = sqd.hf_reference(sqd.prior_tables(inp['t2'], inp['t1']), na, norb, 1e-5)
    refs = {'alpha': kept, 'beta': kept}
    rows, probs, nfix = sqd.recover_rows(m, p, inp['occupancies'], (na, nb), refs, 1.0, 1e-4, 0.2, 0.8,
                                         numpy.random.default_rng(1))
    assert numpy.all(rows[:, norb:].sum(1) == na) and numpy.all(rows[:, :norb].sum(1) == nb)
    assert abs(probs.sum() - 1) < 1e-12 and nfix > 0
    # with lam1 = 0 only the reference decides, so every repaired half is a reference string
    # whenever the reference has a string reachable by flips of the right kind
    rows2, _, _ = sqd.recover_rows(m, p, inp['occupancies'], (na, nb), refs, 1.0, 0.0, 0.0, 1.0,
                                   numpy.random.default_rng(1))
    ints = sqd.bitstring_matrix_to_integers(rows2[:, norb:])
    assert numpy.mean([int(s) in kept for s in ints]) > 0.9


@pytest.mark.parametrize('mode', ['prior', 'pt1'])
def test_two_phase_reaches_fci(h6_inputs, mode):
    inp, e_fci = h6_inputs
    bits = sqd.uniform_bit_array(2000, 2 * inp['norb'], seed=86)
    obj = sqd.OBDFGuideSQD.from_inputs(inp, phase2=mode, samples_per_batch=30)
    e = obj.kernel(bits, seed=95)
    assert obj.converged
    assert e >= e_fci - 1e-8
    assert e - e_fci < 2e-4
    assert obj.history[0]['phase'] == 1 and obj.history[-1]['phase'] == 2
    # same input and seed give the same run
    e2 = sqd.OBDFGuideSQD.from_inputs(inp, phase2=mode, samples_per_batch=30).kernel(bits, seed=95)
    assert e2 == e


def test_baselines(h6_inputs):
    inp, e_fci = h6_inputs
    bits = sqd.uniform_bit_array(2000, 2 * inp['norb'], seed=86)
    e, d, hist = sqd.sqd_baseline(inp, bits, samples_per_batch=30, max_iterations=20, seed=95)
    assert e >= e_fci - 1e-8 and d <= sqd.full_space_dim(inp['norb'], inp['nelec'])
    assert len(hist) > 0
    rows = sqd.sci_scan(inp, [1e-2, 3e-3, 1e-3, 3e-4])
    assert all(r['E'] >= e_fci - 1e-8 for r in rows)
    assert rows[-1]['E'] - e_fci < 1e-3
    cmp = sqd.compare_same_d(rows, rows[1]['D'], rows[1]['E'])
    assert cmp['e_sci_same_d'] <= rows[1]['E'] + 1e-12


def test_lucj_aer_matches_ffsim():
    ffsim = pytest.importorskip('ffsim')
    pytest.importorskip('qiskit_aer')
    try:
        ffsim.UCJOpSpinBalanced(diag_coulomb_mats=numpy.zeros((1, 2, 2, 2)),
                                orbital_rotations=numpy.eye(2)[None])
    except TypeError:
        pytest.skip('ffsim dataclasses are broken on this Python (needs >= 3.9.8)')
    from pycmf.qcsolver import lucj
    mol = gto.M(atom=[['H', (0, 0, 1.2 * i)] for i in range(4)], basis='sto-3g', verbose=0)
    mp = pycmf.OBMP2(scf.RHF(mol).run(conv_tol=1e-12), verbose=0).run()
    inp = sqd.obdf_sqd_inputs(pycmf.OBDF(mp, ncas=4, nelecas=4).build())
    n, ne = inp['norb'], inp['nelec']
    t1, t2, _, conv = lucj.active_ccsd(inp['h1'], inp['h2'], ne)
    assert conv
    op = lucj.lucj_operator(t1, t2, n)
    isa = lucj.transpile_lucj(lucj.lucj_circuit(op, n, ne), n)
    assert set(isa.count_ops()) <= set(lucj.BASIS_GATES) | {'measure', 'barrier'}
    shots = 20000
    pa = sqd.bit_array_to_arrays(lucj.sample_aer(isa, shots, 0.0, seed=1))
    pf = sqd.bit_array_to_arrays(lucj.sample_ffsim(op, n, ne, shots, seed=2))
    da = dict(zip(map(bytes, pa[0]), pa[1]))
    df = dict(zip(map(bytes, pf[0]), pf[1]))
    keys = set(da) | set(df)
    assert sum(abs(da.get(k, 0) - df.get(k, 0)) for k in keys) / 2 < 0.03   # total variation
    noisy = sqd.bit_array_to_arrays(lucj.sample_aer(isa, 2000, 1.0, seed=1))
    m, p = noisy
    valid = p[(m[:, n:].sum(1) == ne[0]) & (m[:, :n].sum(1) == ne[1])].sum()
    assert 0.3 < valid < 0.99
