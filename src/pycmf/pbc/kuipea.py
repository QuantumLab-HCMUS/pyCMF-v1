# Copyright 2021-2026 The pyCMF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''
Second-order self-energy and IP/EA corrections for the bands of unrestricted
k-point OBMP2 (IPEA-KUOBMP2).  EXPERIMENTAL.

Unrestricted version of :mod:`pycmf.pbc.kqp` and :mod:`pycmf.pbc.kipea`.
For a band p of spin s at k-point k,

    A_p(w) = sum_{iab} W[i,a,p,b] / (w + e_i - e_a - e_b)       (2p1h)
    B_p(w) = sum_{iaj} W[i,a,j,p] / (w + e_a - e_i - e_j)       (2h1p)

where b (or j) has the spin s of p and the pair (i,a) runs over both spins:

    (i,a) of spin s      W = c_ss Re[ conj(g - g_exchange) g ]
    (i,a) of spin 1-s    W = c_os |g|^2

with g = (ia|pb)/Nk or (ia|jp)/Nk.  For a closed-shell reference the sum of
the two is the W of the restricted code, 2 Re[conj(alpha g - beta g_x) g]
with alpha = (c_ss + c_os)/2, beta = c_ss/2, so that the self-energy of
either spin equals the restricted one.  The spin-component factors are those
of :mod:`pycmf.pbc.kqp` (``scaling='linear'``, the IPEA formula, or
'hylleraas').

The quasiparticle schemes of :func:`pycmf.pbc.kqp.quasiparticle` apply to
each spin channel; the static scheme with reference='obmp2' gives the IPEA
corrections

    IP(h,k,s) = -e(h,k,s) - B_h(e_h)      EA(l,k,s) = -e(l,k,s) - A_l(e_l)

and the gap is taken over both spins: the lowest virtual band of either spin
minus the highest occupied band of either spin.
'''

import numpy
from pyscf.lib import logger

from pycmf.pbc import kintegrals, kqp


def self_energy(mp, nvir=2, kpts_index=None, grid=None, mo_energy=None, nocc=None,
                scaling='linear', symmetry=True, degeneracy_tol=1e-6):
    '''Tabulate the diagonal second-order self-energy near the band energies,
    for both spin channels.

    Args:
        mp : KUOBMP2 object with orbitals (after ``kernel()`` or
            ``init_from_scf()``)
        mo_energy : pair (alpha, beta) of lists of orbital energies (default
            ``mp.mo_energy``)
        others : as for :func:`pycmf.pbc.kqp.self_energy`, applied to every
            spin channel

    Returns:
        pair (alpha, beta) of lists over the k-points of the mesh of dicts in
        the format of :func:`pycmf.pbc.kqp.self_energy`
    '''
    log = logger.new_logger(mp)
    cput0 = (logger.process_clock(), logger.perf_counter())
    sym = mp._sym
    nk = sym.nkpts
    spins = (0, 1)
    kconserv = mp._kconserv()
    mo_coeff = [[numpy.asarray(c) for c in mp.mo_coeff[s]] for s in spins]
    if mo_energy is None:
        mo_energy = mp.mo_energy
    mo_energy = [[numpy.asarray(e) for e in mo_energy[s]] for s in spins]
    nelec = [[int(numpy.count_nonzero(o > 0)) for o in mp.mo_occ[s]] for s in spins]
    nmo = [[c.shape[1] for c in mo_coeff[s]] for s in spins]
    occ, vir = zip(*[mp._active(nelec[s], nmo[s]) for s in spins])
    if mp.with_df is None:
        mp.with_df = kintegrals.as_gdf(mp._scf)
    ints = []
    for s in spins:
        x = kintegrals.KDFInts(mp.with_df, mp.kpts, mp.max_memory // 2, mp.verbose, mp.stdout)
        x.single_precision = getattr(mp, 'single_precision', False)
        if ints:
            x._ao = ints[0]._ao
        x.update(mo_coeff[s], occ[s], vir[s])
        ints.append(x)
    if scaling == 'linear':
        c_os, c_ss = mp.c_os, mp.c_ss
    elif scaling == 'hylleraas':
        c_os, c_ss = 2 * mp.c_os - mp.c_os**2, 2 * mp.c_ss - mp.c_ss**2
    else:
        raise ValueError(scaling)
    e_o = [[mo_energy[s][k][occ[s][k]] for k in range(nk)] for s in spins]
    e_v = [[mo_energy[s][k][vir[s][k]] for k in range(nk)] for s in spins]
    # frequency grid as in kqp, from the gap of the orbital energies of both spins
    top = max(e.max() for s in spins for e in e_o[s] if e.size)
    bottom = min(e.min() for s in spins for e in e_v[s] if e.size)
    gap0 = bottom - top
    if not gap0 > 0:
        # as in kqp: the default grid, the pole-free window of the dynamic equation and the
        # band-edge assignment assume a gapped reference.  gap0 is taken across both spins, so it
        # is also <= 0 when the beta LUMO lies below the alpha HOMO.
        raise ValueError('the reference has no gap between the occupied and the virtual orbital '
                         'energies of both spins (gap %.3g Hartree): check that the mean-field or '
                         'KUOBMP2 solution is converged and insulating' % gap0)
    if grid is None:
        half = min(.4, 1.4 * gap0)
        grid = numpy.linspace(-half, half, 41)
    grid = numpy.asarray(grid, dtype=float)
    i0 = int(numpy.argmin(abs(grid)))
    if abs(grid[i0]) > 1e-12:
        raise ValueError('the frequency grid must contain 0')
    targets = [int(k) for k in (sym.ibz2bz if kpts_index is None else kpts_index)]
    use_sym = symmetry and not sym.trivial
    out = ([None] * nk, [None] * nk)
    for s in spins:
        for kt in targets:
            n_l = min(nvir, len(vir[s][kt]))
            n_o = len(occ[s][kt])
            occ_t = occ[s][kt] if nocc is None else occ[s][kt][n_o - min(nocc, n_o):]
            bands = numpy.concatenate([occ_t, vir[s][kt][:n_l]])
            is_occ = numpy.arange(len(bands)) < len(occ_t)
            if use_sym:
                calc, levels = kqp._levels(bands, mo_energy[s][kt], (occ[s][kt], vir[s][kt]),
                                           degeneracy_tol)
                pairs = kqp.pair_orbits(sym, kt)
            else:
                calc, levels, pairs = bands, None, None
            e_c = mo_energy[s][kt][calc]
            c_p = mo_coeff[s][kt][:, calc]
            # integrals of the bands p with the orbitals of their own spin
            l_pv = [ints[s].block(kt, kb, c_p, mo_coeff[s][kb][:, vir[s][kb]]) for kb in range(nk)]
            l_op = [ints[s].block(kj, kt, mo_coeff[s][kj][:, occ[s][kj]], c_p) for kj in range(nk)]
            a = b = da = db = 0.
            # same spin: alpha = beta = c_ss / 2;  opposite spin: alpha = c_os / 2
            for x, alpha, beta in ((s, .5 * c_ss, .5 * c_ss), (1 - s, .5 * c_os, 0.)):
                if alpha == 0:
                    continue
                r = kqp.tabulate(kt, e_c, grid, kconserv, e_o[x], e_v[x], ints[x].ov,
                                 l_pv, l_op, alpha, beta, pairs, e_o_p=e_o[s], e_v_p=e_v[s])
                a, b, da, db = a + r[0], b + r[1], da + r[2], db + r[3]
            if numpy.isscalar(a):
                a = b = numpy.zeros((len(calc), grid.size))
                da = db = numpy.zeros(len(calc))
            if use_sym:
                for lev in levels:
                    for y in (a, b, da, db):
                        y[lev] = y[lev].mean(axis=0)
                pos = [int(numpy.where(calc == p)[0][0]) for p in bands]
                a, b, da, db = a[pos], b[pos], da[pos], db[pos]
            out[s][kt] = {'occ': is_occ, 'e': mo_energy[s][kt][bands], 'grid': grid,
                          'A': a, 'B': b, 'A0': a[:, i0].copy(), 'B0': b[:, i0].copy(),
                          'dA': da, 'dB': db, 'gap': gap0}
        if kpts_index is None:
            for k, i in enumerate(sym.bz2ibz):
                out[s][k] = out[s][sym.ibz2bz[i]]
    log.timer('second-order self-energy (unrestricted)', *cput0)
    return out


def gaps(se, scheme='static', reference='obmp2'):
    '''Gaps from the quasiparticle energies of :func:`pycmf.pbc.kqp.quasiparticle`.

    Returns ``(direct, fundamental, (direct_alpha, direct_beta))``:

    - ``direct``: lowest virtual minus highest occupied band at the first
      computed k-point, over both spins.  It can be a spin-flip gap (alpha top,
      beta bottom or the reverse); the same-spin values are the third element.
    - ``fundamental``: smallest gap on the mesh over both spins.

    The first computed k-point is index 0 of the k-points that were computed
    (``kpts_index``, if given, else the irreducible ones), not necessarily Gamma.
    '''
    tops, bottoms = [], []
    for se_s in se:
        se_s = [x for x in se_s if x is not None]
        e_qp, _ = kqp.quasiparticle(se_s, scheme, reference)
        v, c = kqp.band_edges(se_s, e_qp)
        tops.append(v)
        bottoms.append(c)
    same_spin = tuple(float(c_s[0] - v_s[0]) for v_s, c_s in zip(tops, bottoms))
    v = numpy.max(tops, axis=0)
    c = numpy.min(bottoms, axis=0)
    return c[0] - v[0], c.min() - v.max(), same_spin


def kernel(mp, nvir=4, kpts_index=None):
    '''IPEA corrections for the bands of a converged KUOBMP2 calculation.

    Returns:
        ip, ea : pairs (alpha, beta) of lists over the k-points of the mesh
        (see :func:`pycmf.pbc.kipea.kernel`)
    '''
    se = self_energy(mp, nvir, kpts_index, grid=[0.])
    mp._se = se
    ip = tuple([None if x is None else -(x['e'] + x['B0'])[x['occ']] for x in se_s]
               for se_s in se)
    ea = tuple([None if x is None else -(x['e'] + x['A0'])[~x['occ']] for x in se_s]
               for se_s in se)
    return ip, ea
