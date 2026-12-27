"""qcsolver.sqd: OBDF reference, configuration recovery, two-phase OBDF-Guide SQD and baselines."""

from itertools import combinations

import numpy
import pytest

pytest.importorskip('openfermion')
pytest.importorskip('qiskit_addon_sqd')

from pyscf import ao2mo, fci, gto, scf  # noqa: E402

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


# ---------------------------------------------------------------------------
# Reference implementations (explicit loops) of the vectorised kernels
# ---------------------------------------------------------------------------


def ref_fix_distribution(h, n, occ, ref, strength, floor, lam1, lam2):
    """{target string: probability} for one half h, by enumerating the flip sets."""
    norb = len(occ)
    p01, p10 = sqd.flip_probs(occ, n)
    diff = bin(h).count('1') - n
    grow = diff < 0
    flippable = [p for p in range(norb) if ((h >> p) & 1) != grow]
    targets, w_occ, w_ref = [], [], []
    for c in combinations(flippable, abs(diff)):
        t, w = h, 1.0
        for p in c:
            t ^= 1 << p
            w *= p01[p] if grow else p10[p]
        targets.append(t)
        w_occ.append(w)
        w_ref.append((ref.get(t, floor) + 1e-12) ** strength)
    w_occ, w_ref = numpy.array(w_occ), numpy.array(w_ref)
    parts = [(lam, w / w.sum()) for lam, w in ((lam1, w_occ), (lam2, w_ref)) if lam > 0 and w.sum() > 0]
    p = sum(lam * w for lam, w in parts) / sum(lam for lam, _ in parts)
    return dict(zip(targets, p))


def ref_psi_reference(sci_state, tables, nocc, norb, eps, seed_w, seed_max, n_steps):
    s1, tss = tables
    amp2 = numpy.abs(numpy.asarray(sci_state.amplitudes)) ** 2
    out = {}
    for label, strs, w in (
        ('alpha', sci_state.ci_strs_a, amp2.sum(1) / amp2.sum()),
        ('beta', sci_state.ci_strs_b, amp2.sum(0) / amp2.sum()),
    ):
        order = numpy.argsort(w)[::-1][:seed_max]
        kept = {int(strs[k]): float(numpy.sqrt(w[k])) for k in order if w[k] >= seed_w}
        frontier = dict(kept)
        for _ in range(n_steps):
            new = {}

            def add(c, v):
                if v >= eps and v > kept.get(c, 0.0) and v > new.get(c, 0.0):
                    new[c] = v

            for s, pi in frontier.items():
                lo1 = [p for p in range(nocc) if (s >> p) & 1]
                lo0 = [p for p in range(nocc) if not (s >> p) & 1]
                hi1 = [p for p in range(nocc, norb) if (s >> p) & 1]
                hi0 = [p for p in range(nocc, norb) if not (s >> p) & 1]
                for x in lo1:
                    for y in hi0:
                        add(s ^ (1 << x) ^ (1 << y), pi * s1[x, y - nocc])
                for x in hi1:
                    for y in lo0:
                        add(s ^ (1 << x) ^ (1 << y), pi * s1[y, x - nocc])
                for x1, x2 in combinations(lo1, 2):
                    for y1, y2 in combinations(hi0, 2):
                        m = (1 << x1) ^ (1 << x2) ^ (1 << y1) ^ (1 << y2)
                        add(s ^ m, pi * tss[x1, y1 - nocc, x2, y2 - nocc])
                for x1, x2 in combinations(hi1, 2):
                    for y1, y2 in combinations(lo0, 2):
                        m = (1 << x1) ^ (1 << x2) ^ (1 << y1) ^ (1 << y2)
                        add(s ^ m, pi * tss[y1, x1 - nocc, y2, x2 - nocc])
            if not new:
                break
            kept.update(new)
            frontier = new
        out[label] = kept
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_inputs(h6_inputs):
    inp, _ = h6_inputs
    na = inp['nelec'][0]
    nv = inp['norb'] - na
    assert inp['t2'].shape == (na, nv, na, nv)
    assert inp['t1'].shape == (na, nv)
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
    assert numpy.allclose(tss, tss.transpose(0, 3, 2, 1))
    assert numpy.allclose(numpy.einsum('ipip->ip', tss), 0)
    kept = sqd.hf_reference((s1, tss), na, norb, 1e-5)
    hf = (1 << na) - 1
    assert kept[hf] == 1.0
    assert all(bin(s).count('1') == na for s in kept)
    for s, pi in kept.items():
        assert pi >= 1e-5
        if s != hf:
            assert pi == pytest.approx(sqd.string_prior(s, na, norb, s1, tss, {}))
    s = hf ^ 1 ^ (1 << na)
    assert sqd.string_prior(s, na, norb, s1, tss, {}) >= s1[0, 0] - 1e-12


def test_flip_probs_match_library():
    from qiskit_addon_sqd.configuration_recovery import _p_flip_0_to_1, _p_flip_1_to_0

    occ = numpy.linspace(0, 1, 9)
    p01, p10 = sqd.flip_probs(occ, 3)
    assert numpy.allclose(p01, [_p_flip_0_to_1(3 / 9, x, 0.01) for x in occ])
    assert numpy.allclose(p10, [_p_flip_1_to_0(3 / 9, x, 0.01) for x in occ])


def test_popcount_and_rows():
    x = numpy.array([0, 1, 7, 2**40 + 5, 2**62 - 1], dtype=numpy.int64)
    assert sqd.popcount(x).tolist() == [bin(int(v)).count('1') for v in x]
    a, b, w = sqd.merge_rows(numpy.array([3, 3, 5]), numpy.array([1, 1, 1]), numpy.array([0.2, 0.3, 0.5]))
    assert a.tolist() == [3, 5] and numpy.allclose(w, [0.5, 0.5])
    bits = sqd.uniform_bit_array(50, 8, seed=1)
    ra, rb, p = sqd.bit_array_rows(bits, 4)
    m, _ = sqd.bit_array_to_arrays(bits)
    assert ra[0] == sum(int(m[0, 4 + c]) << (3 - c) for c in range(4))
    assert rb[0] == sum(int(m[0, c]) << (3 - c) for c in range(4))
    assert abs(p.sum() - 1) < 1e-12


@pytest.mark.parametrize('lams', [(0.2, 0.8), (1.0, 0.0), (0.0, 1.0)])
def test_fix_distribution_matches_enumeration(h6_inputs, lams):
    """The vectorised recovery draws from exactly the enumerated distribution."""
    inp, _ = h6_inputs
    norb, na = inp['norb'], inp['nelec'][0]
    occ = inp['occupancies'][0]
    ref = sqd.hf_reference(sqd.prior_tables(inp['t2'], inp['t1']), na, norb, 1e-4)
    halves = [0b10110110, 0b00000001, 0b11000000, 0b00001111]
    nrep = 40000
    s = numpy.repeat(numpy.array(halves, dtype=numpy.int64), nrep)
    out, nfix = sqd.fix_strings(s, na, occ, ref, 1.0, 1e-4, *lams, numpy.random.default_rng(7))
    assert nfix == len(s)
    assert numpy.all(sqd.popcount(out) == na)
    for k, h in enumerate(halves):
        exact = ref_fix_distribution(h, na, occ, ref, 1.0, 1e-4, *lams)
        got = out[k * nrep : (k + 1) * nrep]
        assert set(numpy.unique(got).tolist()) <= set(exact)
        for t, p in exact.items():
            assert abs(numpy.mean(got == t) - p) < 5 * numpy.sqrt(p * (1 - p) / nrep) + 1e-3


def test_recovery_fixes_particle_number(h6_inputs):
    inp, _ = h6_inputs
    norb, (na, nb) = inp['norb'], inp['nelec']
    a, b, p = sqd.bit_array_rows(sqd.uniform_bit_array(300, 2 * norb, seed=3), norb)
    kept = sqd.hf_reference(sqd.prior_tables(inp['t2'], inp['t1']), na, norb, 1e-5)
    refs = {'alpha': kept, 'beta': kept}
    ra, rb, probs, nfix = sqd.recover_rows(
        a, b, p, inp['occupancies'], (na, nb), refs, 1.0, 1e-4, 0.2, 0.8, numpy.random.default_rng(1)
    )
    assert numpy.all(sqd.popcount(ra) == na) and numpy.all(sqd.popcount(rb) == nb)
    assert abs(probs.sum() - 1) < 1e-12 and nfix > 0
    ra2, _, _, _ = sqd.recover_rows(
        a, b, p, inp['occupancies'], (na, nb), refs, 1.0, 0.0, 0.0, 1.0, numpy.random.default_rng(1)
    )
    assert numpy.mean([int(s) in kept for s in ra2]) > 0.9


def test_psi_reference_matches_loops(h6_inputs):
    inp, _ = h6_inputs
    norb, (na, nb) = inp['norb'], inp['nelec']
    tables = sqd.prior_tables(inp['t2'], inp['t1'])
    strs = sqd._strings(norb, na)[:30]
    res = sqd.solve_subspace(inp['h1'], inp['h2'], norb, (na, nb), strs, strs)
    for steps in (1, na):
        got, _ = sqd.psi_reference(res.sci_state, tables, na, norb, 1e-5, 1e-3, 50, steps)
        exp = ref_psi_reference(res.sci_state, tables, na, norb, 1e-5, 1e-3, 50, steps)
        for label in ('alpha', 'beta'):
            assert set(got[label]) == set(exp[label])
            assert all(abs(got[label][s] - exp[label][s]) < 1e-12 for s in exp[label])


def test_solve_subspace_full_space_is_fci(h6_inputs):
    inp, e_fci = h6_inputs
    norb, nelec = inp['norb'], inp['nelec']
    s = sqd._strings(norb, nelec[0])
    res = sqd.solve_subspace(inp['h1'], inp['h2'], norb, nelec, s, s)
    assert res.energy + inp['e_core'] == pytest.approx(e_fci, abs=1e-8)
    assert abs(sum(res.orbital_occupancies[0]) - nelec[0]) < 1e-8
    warm = sqd.solve_subspace(inp['h1'], inp['h2'], norb, nelec, s, s, ci0=res.sci_state)
    assert warm.energy == pytest.approx(res.energy, abs=1e-9)
    # a warm start from an excited state (another symmetry sector) must still reach the ground state
    es, cs = fci.direct_spin1.FCI().kernel(inp['h1'], inp['h2'], norb, nelec, nroots=6)
    k = next(i for i in range(1, 6) if es[i] - es[0] > 1e-3)
    exc = sqd.SCIState(amplitudes=numpy.asarray(cs[k]), ci_strs_a=s, ci_strs_b=s, norb=norb, nelec=nelec)
    trap = sqd.solve_subspace(inp['h1'], inp['h2'], norb, nelec, s, s, ci0=exc)
    assert trap.energy == pytest.approx(res.energy, abs=1e-8)


@pytest.mark.parametrize(
    'opts',
    [
        dict(phase2='prior'),
        dict(phase2='pt1'),
        dict(phase2='pt1', prior_trust=0.0),
        dict(phase2='pt1', ref0='data'),
    ],
)
def test_two_phase_reaches_fci(h6_inputs, opts):
    inp, e_fci = h6_inputs
    bits = sqd.uniform_bit_array(2000, 2 * inp['norb'], seed=86)
    obj = sqd.OBDFGuideSQD.from_inputs(inp, samples_per_batch=30, **opts)
    e = obj.kernel(bits, seed=95)
    assert obj.converged
    assert e >= e_fci - 1e-8
    assert e - e_fci < 2e-4
    assert obj.history[0]['phase'] == 1 and obj.history[-1]['phase'] == 2
    if opts.get('prior_trust') == 0.0:
        assert all(r['lam'] == (1.0, 0.0) for r in obj.history)
    e2 = sqd.OBDFGuideSQD.from_inputs(inp, samples_per_batch=30, **opts).kernel(bits, seed=95)
    assert e2 == e


def test_input_checks(h6_inputs):
    inp, _ = h6_inputs
    with pytest.raises(ValueError):
        sqd.OBDFGuideSQD.from_inputs(inp, phase2='bad').check_sanity()
    with pytest.raises(ValueError):
        sqd.OBDFGuideSQD.from_inputs(inp, phase2='prior', prior_trust=0.0).check_sanity()
    with pytest.raises(TypeError):
        sqd.OBDFGuideSQD.from_inputs(inp, no_such_option=1)


def test_excitations_and_scores(h6_inputs):
    inp, _ = h6_inputs
    norb, na = inp['norb'], inp['nelec'][0]
    hf = (1 << na) - 1
    ex = sqd.excitations(numpy.array([hf]), norb)
    exp = {int(s) for s in sqd._strings(norb, na) if 0 < bin(int(s) ^ hf).count('1') <= 4}
    assert set(ex.tolist()) == exp
    singles = sqd.excitations(numpy.array([hf]), norb, singles_only=True)
    assert set(singles.tolist()) == {s for s in exp if bin(s ^ hf).count('1') == 2}
    eri = ao2mo.restore(1, inp['h2'], norb)
    cand = numpy.concatenate(([hf], ex))
    de = sqd.string_scores(numpy.array([hf]), numpy.ones(1), cand, inp['h1'], eri, -1.0, norb, 3e-3)
    assert de[0] == 0.0
    assert numpy.all(de >= 0) and numpy.any(de > 0)


def test_baselines(h6_inputs):
    inp, e_fci = h6_inputs
    bits = sqd.uniform_bit_array(2000, 2 * inp['norb'], seed=86)
    e, d, hist = sqd.sqd_baseline(inp, bits, samples_per_batch=30, max_iterations=20, seed=95)
    assert e >= e_fci - 1e-8 and d <= sqd.full_space_dim(inp['norb'], inp['nelec'])
    assert len(hist) > 0
    ham = sqd.hamstring_sqd(inp, bits, samples_per_batch=30, seed=95)
    assert ham['e_tot'] >= e_fci - 1e-8 and ham['e_tot'] - e_fci < 1e-4
    assert ham['converged']
    assert all(ham['history'][k + 1][1] >= ham['history'][k][1] for k in range(len(ham['history']) - 1))
    scan = sqd.hamstring_sqd(inp, bits, samples_per_batch=30, seed=95, cuts=(1e-3, 1e-4))
    assert len(scan['history']) >= len(ham['history'])
    rows = sqd.sci_scan(inp, [1e-2, 3e-3, 1e-3, 3e-4])
    assert all(r['E'] >= e_fci - 1e-8 for r in rows)
    assert rows[-1]['E'] - e_fci < 1e-3
    cmp = sqd.compare_same_d(rows, rows[1]['D'], rows[1]['E'])
    assert cmp['e_sci_same_d'] <= rows[1]['E'] + 1e-12


def test_lucj_aer_matches_ffsim():
    ffsim = pytest.importorskip('ffsim')
    pytest.importorskip('qiskit_aer')
    try:
        ffsim.UCJOpSpinBalanced(
            diag_coulomb_mats=numpy.zeros((1, 2, 2, 2)), orbital_rotations=numpy.eye(2)[None]
        )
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
    assert sum(abs(da.get(k, 0) - df.get(k, 0)) for k in keys) / 2 < 0.03
    m, p = sqd.bit_array_to_arrays(lucj.sample_aer(isa, 2000, 1.0, seed=1))
    valid = p[(m[:, n:].sum(1) == ne[0]) & (m[:, :n].sum(1) == ne[1])].sum()
    assert 0.3 < valid < 0.99
