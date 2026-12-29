'''Speed options of k-point O2BMP2: the exact ones reproduce the plain path, the
approximate ones (ao_single, compute32) stay close to it.'''

import numpy
import pytest

from pycmf.pbc import KO2BMP2, kbch, kintegrals, kqp

from test_kobmp2 import diamond, krhf

pytestmark = pytest.mark.filterwarnings('ignore::pycmf.core.status.ExperimentalWarning')


@pytest.fixture(scope='module')
def c222():
    return krhf(diamond(), [2, 2, 2])


@pytest.fixture
def plain(monkeypatch):
    '''all module-level speed flags off; restored after the test'''
    monkeypatch.setattr(kbch, 'BATCH', False)
    monkeypatch.setattr(kbch, 'COMPUTE32', False)
    monkeypatch.setattr(kqp, 'VECTOR', False)
    init = kintegrals.KDFInts.__init__

    def slow(self, *a, **kw):
        init(self, *a, **kw)
        self.fast_read = False
    monkeypatch.setattr(kintegrals.KDFInts, '__init__', slow)
    return init


def _run(mf, **kw):
    mp = KO2BMP2(mf, c_os=1.0)
    mp.conv_tol = 1e-10
    mp.single_precision = True
    mp.__dict__.update(kw)
    mp.kernel()
    se = mp.self_energy(nvir=1, nocc=1)
    return mp, se


def _close(a, b, de, dse):
    (ma, sa), (mb, sb) = a, b
    assert ma.converged and mb.converged
    assert abs(ma.e_tot - mb.e_tot) < de
    for x, y in zip(sa, sb):
        for key in ('A', 'B', 'dA', 'dB'):
            assert abs(numpy.asarray(x[key]) - numpy.asarray(y[key])).max() < dse


def test_exact_flags(c222, plain, monkeypatch):
    ref = _run(c222)
    monkeypatch.setattr(kbch, 'BATCH', True)
    monkeypatch.setattr(kqp, 'VECTOR', True)
    monkeypatch.setattr(kintegrals.KDFInts, '__init__', plain)    # fast_read on
    _close(ref, _run(c222), 1e-9, 1e-8)
    _close(ref, _run(c222, threads=2, ao_cache={}), 1e-9, 1e-8)


def test_partial_cache(c222):
    full = _run(c222)
    part = _run(c222, ao_min_frac=0., max_memory=full[0].max_memory)
    _close(full, part, 1e-10, 1e-9)
    tiny = _run(c222, ao_min_frac=0., max_memory=1.)
    _close(full, tiny, 1e-10, 1e-9)


def test_approximate_flags(c222):
    ref = _run(c222)
    single = _run(c222, ao_single=True)
    _close(ref, single, 1e-7, 1e-6)
    # compute32: single-precision cycles first, double precision near convergence,
    # so that the converged result is the double-precision one
    _close(single, _run(c222, ao_single=True, compute32=True), 1e-9, 1e-8)
    assert kbch.COMPUTE32 is False
    # never switched: stays in single precision, close to but not at the double result
    m32 = _run(c222, ao_single=True, compute32=True, compute32_switch=0., max_cycle=4)
    assert kbch.COMPUTE32 is True
    assert abs(m32[0].e_tot - single[0].e_tot) < 1e-5


def test_minao_start():
    from pyscf.pbc import scf
    from pycmf.pbc.kobmp2 import minao_start
    cell = diamond()
    ref = krhf(cell, [2, 2, 2], exxdiv=None)
    a = _run(ref)
    mf = scf.KRHF(cell, cell.make_kpts([2, 2, 2]), exxdiv=None).density_fit()
    mf.with_df = ref.with_df
    cache = {}
    minao_start(mf, ao_cache=cache)
    assert cache
    b = _run(mf, ao_cache=cache)
    assert b[0]._sym.nibz < 8                  # the start keeps the k-point symmetry
    _close(a, b, 1e-8, 1e-6)


def test_time_reversal(monkeypatch):
    # a 3^3 mesh: 13 couples (k, -k) besides Gamma (a 2^2^2 mesh has only k = -k)
    mf = krhf(diamond(), [3, 3, 3])
    ref = _run(mf)
    seen = {'rt': [], 'rows': set(), 'pairs': None}
    setup, store = kintegrals.KDFInts._rows_tr_setup, kintegrals.KDFInts._store

    def setup_(self):
        r = setup(self)
        seen['rt'].append(r is not None)
        seen['pairs'] = len(self._canonical_pairs())
        return r

    def store_(self, k, out):
        if self.rows_time_reversal:         # (not the integrals of the self-energy)
            seen['rows'].add(k)
        return store(self, k, out)
    monkeypatch.setattr(kintegrals.KDFInts, '_rows_tr_setup', setup_)
    monkeypatch.setattr(kintegrals.KDFInts, '_store', store_)
    tr = _run(mf, ao_time_reversal=True, rows_time_reversal=True, ao_cache={})
    assert seen['rt'] and all(seen['rt'])
    assert len(seen['rows']) == 14
    assert seen['pairs'] < 27 * 28 // 2 * .6
    _close(ref, tr, 1e-9, 1e-8)
