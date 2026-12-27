'''k-point OBMP2: threads, kappa regularization, contraction order of the integrals
and the start options of the self-consistent loop.  Every option must reproduce the
plain code path (to rounding) or its defining limit.'''

import numpy
import pytest
from pyscf.pbc import gto, scf

from pycmf.pbc import KOBMP2, kbch, kintegrals, kqp

pytestmark = pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')

A0 = 3.5668


def diamond():
    return gto.M(atom='C 0 0 0; C %.10f %.10f %.10f' % (A0 / 4, A0 / 4, A0 / 4),
                 a=[[0, A0 / 2, A0 / 2], [A0 / 2, 0, A0 / 2], [A0 / 2, A0 / 2, 0]],
                 basis='gth-szv', pseudo='gth-pade', verbose=0)


@pytest.fixture(scope='module')
def c222():
    cell = diamond()
    mf = scf.KRHF(cell, cell.make_kpts([2, 2, 2]), exxdiv=None).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    return mf


def run(mf, **kwargs):
    mp = KOBMP2(mf)
    mp.conv_tol = 1e-10
    mp.__dict__.update(kwargs)
    mp.kernel()
    return mp


def tables(se):
    return numpy.concatenate([numpy.concatenate([s['A'].ravel(), s['B'].ravel(), s['dA'], s['dB']])
                              for s in se if s is not None])


@pytest.mark.parametrize('opts', [{}, {'c_ss': 0., 'c_os': 1.2}, {'c_ss': 0., 'c_os': 1.2, 'kappa': 1.5},
                                  {'kpt_symmetry': False}])
def test_threads_reproduce_serial(c222, opts):
    ref = run(c222, **opts)
    se_ref = ref.self_energy(nvir=1, nocc=1)
    mp = run(c222, threads=3, **opts)
    se = mp.self_energy(nvir=1, nocc=1)
    assert abs(mp.e_tot - ref.e_tot) < 1e-10
    for e, f in zip(mp.mo_energy, ref.mo_energy):
        assert abs(e - f).max() < 1e-8
    assert abs(tables(se) - tables(se_ref)).max() < 1e-10


def test_kappa_amplitudes(c222, monkeypatch):
    '''kappa of KOBMP2 = the regularized denominator patched into the plain code.'''
    kap = 1.5
    mp = run(c222, c_ss=0., c_os=1.2, kappa=kap)
    plain = kbch._denominator

    def patched(e_ia, e_jb, shift, kappa=0.):
        d = plain(e_ia, e_jb, shift)
        return d / (1 - numpy.exp(kap * d))

    monkeypatch.setattr(kbch, '_denominator', patched)
    ref = run(c222, c_ss=0., c_os=1.2)
    assert abs(mp.e_tot - ref.e_tot) < 1e-10
    monkeypatch.undo()
    # and kappa -> infinity is the plain amplitude
    big = run(c222, c_ss=0., c_os=1.2, kappa=1e3)
    assert abs(big.e_tot - run(c222, c_ss=0., c_os=1.2).e_tot) < 1e-10


def test_kappa_self_energy(c222):
    mp = run(c222, c_ss=0., c_os=1.2)
    plain = mp.self_energy(nvir=1, nocc=1, kappa=0.)
    # a very large kappa is the plain resolvent where the denominators are about a gap
    # away: at the band energies and the centre of the grid (the edges of the default
    # grid, +-1.4 gaps, reach the poles, where the two resolvents differ)
    big = mp.self_energy(nvir=1, nocc=1, kappa=1e3)
    for s, t in zip(big, plain):
        if s is None:
            continue
        mid = abs(s['grid']) < .3 * abs(s['grid']).max()
        for key in ('A0', 'B0', 'dA', 'dB'):
            assert abs(s[key] - t[key]).max() < 1e-12
        assert abs(s['A'][:, mid] - t['A'][:, mid]).max() < 1e-12
        assert abs(s['B'][:, mid] - t['B'][:, mid]).max() < 1e-12
    # one pass for several kappas = separate passes
    both = mp.self_energy(nvir=1, nocc=1, kappa=(0., 1.5))
    one = mp.self_energy(nvir=1, nocc=1, kappa=1.5)
    assert abs(tables(both[0]) - tables(plain)).max() < 1e-14
    assert abs(tables(both[1]) - tables(one)).max() < 1e-14
    assert abs(tables(one) - tables(plain)).max() > 1e-6
    # the frequency derivative of the regularized table
    s = one[0]
    g = s['grid']
    i0 = int(numpy.argmin(abs(g)))
    fd = (s['A'][:, i0 + 1] - s['A'][:, i0 - 1]) / (g[i0 + 1] - g[i0 - 1])
    assert abs(fd - s['dA']).max() < 1e-3 * max(1., abs(s['dA']).max())


def test_sandwich_order(c222):
    mp = run(c222, max_cycle=1)
    ints = kintegrals.KDFInts(c222.with_df, c222.kpts)
    ints.mo_coeff = [numpy.asarray(c, dtype=complex) for c in mp.mo_coeff]
    lpq = ints._ao_pair(1, 3)
    c1 = ints.mo_coeff[1][:, :2]
    c2 = ints.mo_coeff[3][:, 2:]
    ref = ints._left(c1, ints._half(lpq, None, c2))
    assert abs(ints._sandwich(lpq, c1, c2) - ref).max() < 1e-12
    ref = ints._left(c2[:, :1], ints._half(lpq, None, c1))
    assert abs(ints._sandwich(lpq, c2[:, :1], c1) - ref).max() < 1e-12


def test_start_options_same_solution(c222):
    ref = run(c222, c_ss=0., c_os=1.2)
    mp = run(c222, c_ss=0., c_os=1.2, fock_shift=.2, diis_start_grad=1e-2)
    assert abs(mp.e_tot - ref.e_tot) < 1e-9
    # warm start from another solution
    warm = KOBMP2(c222)
    warm.conv_tol = 1e-10
    warm.c_ss, warm.c_os = 0., 1.1
    warm.mo_coeff, warm.mo_occ, warm.mo_energy = ref.mo_coeff, ref.mo_occ, ref.mo_energy
    warm.kernel()
    assert abs(warm.e_tot - run(c222, c_ss=0., c_os=1.1).e_tot) < 1e-9


def test_tabulate_threads():
    rng = numpy.random.default_rng(3)
    nk, naux, no, nv, npb = 3, 5, 2, 3, 2
    kconserv = numpy.array([[[(i - a + t) % nk for t in range(nk)] for a in range(nk)] for i in range(nk)])
    e_o = [-1 - rng.random(no) for _ in range(nk)]
    e_v = [1 + rng.random(nv) for _ in range(nk)]
    ovs = {(i, a): rng.random((naux, no, nv)) + 1j * rng.random((naux, no, nv))
           for i in range(nk) for a in range(nk)}
    l_pv = [rng.random((naux, npb, nv)) + 1j * rng.random((naux, npb, nv)) for _ in range(nk)]
    l_op = [rng.random((naux, no, npb)) + 1j * rng.random((naux, no, npb)) for _ in range(nk)]
    grid = numpy.linspace(-.1, .1, 5)
    args = (0, [-.5, .5], grid, kconserv, e_o, e_v, lambda i, a: ovs[i, a], l_pv, l_op, .6, 0.)
    ref = kqp.tabulate(*args, kappa=(0., 2.))
    out = kqp.tabulate(*args, kappa=(0., 2.), threads=4)
    for x, y in zip(ref, out):
        for u, w in zip(x, y):
            assert abs(u - w).max() < 1e-14


def test_ao_pair_hermitian(c222):
    '''L(k2, k1) is taken from L(k1, k2): it must be the tensor of the density fitting.'''
    ints = kintegrals.KDFInts(c222.with_df, c222.kpts)
    ints.mo_coeff = [numpy.asarray(c, dtype=complex) for c in c222.mo_coeff]
    nao = c222.mo_coeff[0].shape[0]
    for k1, k2 in [(3, 1), (7, 0), (5, 2), (4, 4)]:
        ref = [lr + 1j * li for lr, li, _ in c222.with_df.sr_loop(c222.kpts[[k1, k2]], compact=False)]
        ref = numpy.vstack(ref).reshape(-1, nao, nao)
        # (the two pairs come from separate Cholesky factors of the metric: ~1e-11)
        assert abs(ints._ao_pair(k1, k2) - ref).max() < 1e-10
    assert all(a <= b for a, b in ints._ao)


def test_shared_ao_cache(c222):
    ref = run(c222, c_ss=0., c_os=1.2)
    se_ref = ref.self_energy(nvir=1, nocc=1)
    cache = {}
    mp = run(c222, c_ss=0., c_os=1.2, ao_cache=cache)
    assert len(cache['ao']) == 8 * 9 // 2
    se = mp.self_energy(nvir=1, nocc=1)
    assert abs(mp.e_tot - ref.e_tot) < 1e-12
    assert abs(tables(se) - tables(se_ref)).max() < 1e-12
    # the next calculation reads nothing
    nxt = KOBMP2(c222)
    nxt.ao_cache = cache
    nxt.max_cycle = 1
    nxt.kernel()
    assert len(cache['ao']) == 36


@pytest.mark.parametrize('opts', [{'kappa': 0.}, {'kappa': 1.5}, {'kappa': 1.5, 'kpt_symmetry': False},
                                  {'kappa': 0., 'bch_order': 1},
                                  {'kappa': 1.5, 'vir_window': .3, 'occ_window': .4}])
def test_laplace_potential(c222, opts):
    '''The Laplace potential = the amplitude potential (c_ss = 0) at every cycle, with and
    without k-point symmetry, and the same self-consistent solution.'''
    from pycmf.pbc import klaplace
    diffs = []

    def both(*args, **kw):
        ref = kbch.correlation_potential(*args, **kw)
        lap = klaplace.correlation_potential(*args, tol=1e-11, **kw)
        diffs.append((max(abs(x - y).max() for x, y in zip(ref[0], lap[0])), abs(ref[1] - lap[1]),
                      0. if ref[2] is None else max(abs(x - y).max() for r, s in zip(ref[2], lap[2])
                                                    for x, y in zip(r, s))))
        return ref

    mp = KOBMP2(c222, kpt_symmetry=opts.get('kpt_symmetry', True))
    mp.c_ss, mp.c_os, mp.kappa = 0., 1.2, opts['kappa']
    mp.bch_order = opts.get('bch_order', 2)
    win = {k: opts[k] for k in ('vir_window', 'occ_window') if k in opts}
    mp.__dict__.update(win)
    mp.max_cycle = 3
    mp._cp_function = lambda: both
    mp.kernel()
    assert len(diffs) >= 2
    assert max(d[0] for d in diffs) < 1e-8
    assert max(d[1] for d in diffs) < 1e-9
    assert max(d[2] for d in diffs) < 1e-8
    lap = run(c222, c_ss=0., c_os=1.2, kappa=opts['kappa'], laplace=True, laplace_tol=1e-11,
              bch_order=mp.bch_order, kpt_symmetry=mp.kpt_symmetry, **win)
    ref = run(c222, c_ss=0., c_os=1.2, kappa=opts['kappa'], bch_order=mp.bch_order,
              kpt_symmetry=mp.kpt_symmetry, **win)
    assert abs(lap.e_tot - ref.e_tot) < 1e-9


def test_laplace_quadrature():
    from pycmf.pbc import klaplace
    for kap in (0., 1., 3.):
        t, w, err = klaplace.quadrature(.3, 4., kap, tol=1e-10)
        x = numpy.linspace(.3, 4., 50)
        f = numpy.exp(-numpy.outer(x, t)).dot(w)
        g = 1 / x if not kap else (1 - numpy.exp(-kap * x)) / x
        assert abs(f / g - 1).max() < 1e-9


def test_occupied_window(c222):
    '''Occupied window: all orbitals inside = full calculation; first cycle of the frozen
    environment exact (also with the virtual window); the window rows cut from the full ones
    are those of a new transformation.'''
    full = run(c222)
    for env in ('cut', 'frozen'):
        assert abs(run(c222, occ_window=100., window_env=env).e_tot - full.e_tot) < 1e-10
    one_full = run(c222, max_cycle=1)
    for win in ({'occ_window': .4}, {'occ_window': .4, 'vir_window': .3}):
        one = run(c222, max_cycle=1, window_env='frozen', **win)
        occ, vir = one._cache['window_sets']
        assert sum(map(len, occ)) < 4 * len(occ)
        assert abs(one.e_tot - one_full.e_tot) < 1e-10
    cut = run(c222, occ_window=.4, window_env='cut')
    assert abs(cut.e_tot - full.e_tot) > 1e-6

    mf = c222
    ints = kintegrals.KDFInts(mf.with_df, mf.kpts, 4000)
    nk = len(mf.kpts)
    mo = [numpy.asarray(c, dtype=complex) for c in mf.mo_coeff]
    occ = [numpy.arange(4)] * nk
    vir = [numpy.arange(4, 8)] * nk
    ints.update(mo, occ, vir)
    ints.build_rows()
    occ2 = [numpy.array([1, 3])] * nk
    vir2 = [numpy.array([4, 6, 7])] * nk
    ints.update(mo, occ2, vir2)
    assert len(ints._rows) == nk
    kept = {k: [x.copy() for x in r] for k, r in ints._rows.items()}
    ints._rows = {}
    for k in range(nk):
        for ka in range(nk):
            assert abs(ints.ov(k, ka) - kept[k][ka]).max() < 1e-12


def test_frequency_quadrature():
    from pycmf.pbc import klaplace
    om, wt, err = klaplace.frequency_quadrature(.3, 4., tol=1e-10)
    assert err < 1e-10
    x = numpy.linspace(.15, 2., 9)
    xx, yy = numpy.meshgrid(x, x)
    f = sum(c * (1 / ((-xx + 1j * o) * (-yy - 1j * o)) + 1 / ((-xx - 1j * o) * (-yy + 1j * o)))
            for o, c in zip(om, wt)).real / (2 * numpy.pi)
    assert abs(f * (xx + yy) - 1).max() < 1e-9


def test_ring_zero_potential(c222):
    '''ring = 0 (frequency route, first-order amplitudes) = the amplitude potential (c_ss = 0).'''
    from pycmf.pbc import klaplace
    diffs = []

    def both(*args, **kw):
        ref = kbch.correlation_potential(*args, **kw)
        kw.pop('kappa', None)
        fr = klaplace.correlation_potential(*args, tol=1e-11, ring=0., **kw)
        diffs.append((max(abs(x - y).max() for x, y in zip(ref[0], fr[0])), abs(ref[1] - fr[1])))
        return ref

    mp = KOBMP2(c222)
    mp.c_ss, mp.c_os = 0., 1.2
    mp.max_cycle = 2
    mp._cp_function = lambda: both
    mp.kernel()
    assert max(d[0] for d in diffs) < 1e-8
    assert max(d[1] for d in diffs) < 1e-9


def test_ring_factors_sylvester(c222):
    '''The ring factors reproduce the dense solution of the linearized direct-ring equation
    X t + t Y = conj(g) of every momentum-transfer group.'''
    import scipy.linalg
    from pycmf.pbc import klaplace
    mf = c222
    nk = len(mf.kpts)
    mo = [numpy.asarray(c, dtype=complex) for c in mf.mo_coeff]
    no = mf.cell.nelectron // 2
    occ = [numpy.arange(no)] * nk
    vir = [numpy.arange(no, c.shape[1]) for c in mo]
    ints = kintegrals.KDFInts(mf.with_df, mf.kpts, 2000)
    ints.update(mo, occ, vir)
    e = [numpy.asarray(x) for x in mf.mo_energy]
    eo, ev = [x[:no] for x in e], [x[no:] for x in e]
    from pyscf.pbc.lib.kpts_helper import get_kconserv
    kc = get_kconserv(mf.cell, mf.kpts)
    om, wt, _ = klaplace.frequency_quadrature(2 * min(ev[k][0] - eo[k][-1] for k in range(nk)),
                                              2 * max(ev[k][-1] - eo[k][0] for k in range(nk)), tol=1e-11)
    for q, (left, right) in klaplace._groups(kc, nk).items():
        A = numpy.hstack([ints.ov(i, a).reshape(ints.ov(i, a).shape[0], -1) for i, a in left])
        B = numpy.hstack([ints.ov(j, b).reshape(ints.ov(j, b).shape[0], -1) for j, b in right])
        eI = numpy.concatenate([(eo[i][:, None] - ev[a][None]).ravel() for i, a in left])
        eJ = numpy.concatenate([(eo[j][:, None] - ev[b][None]).ravel() for j, b in right])
        for r in (0., 1.):
            L, R, sw = klaplace._ring_factors(A, B, eI, eJ, nk, om, wt, r)
            t = (L * sw[:, None]).T.dot(R)
            X = numpy.diag(eI) - 2 * r * A.T.dot(A.conj()).conj() / nk
            Y = numpy.diag(eJ) - 2 * r * B.T.dot(B.conj()) / nk
            ref = scipy.linalg.solve_sylvester(X, Y, (A.T.dot(B) / nk).conj())
            assert abs(t - ref).max() < 1e-10 * max(1., abs(ref).max())


def test_ring_scf(c222):
    '''Screened KO2BMP2 (ring = 1) converges and differs from the unscreened solution;
    ring needs laplace and kappa = 0.'''
    ref = run(c222, c_ss=0., c_os=1., laplace=True, laplace_tol=1e-10)
    scr = run(c222, c_ss=0., c_os=1., laplace=True, laplace_tol=1e-10, ring=1.)
    assert scr.converged
    assert abs(scr.e_tot - ref.e_tot) > 1e-6
    mp = KOBMP2(c222)
    mp.c_ss, mp.ring = 0., 1.
    with pytest.raises(ValueError):
        mp._cp_function()
    mp.laplace, mp.kappa = True, 1.5
    with pytest.raises(NotImplementedError):
        mp.max_cycle = 1
        mp.kernel()
