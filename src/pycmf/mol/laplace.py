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
Laplace-transformed, density-fitted opposite-spin MP2 energy.  EXPERIMENTAL.

For a set of orbitals the opposite-spin second-order energy is

    E_os = sum_{ia (alpha), jb (beta)} (ia|jb)^2 / D_{iajb},
    D_{iajb} = e_i - e_a + e_j - e_b < 0,

which for a closed-shell reference is a single sum over spatial orbitals.
With 1/D = -int_0^inf exp(D t) dt and (ia|jb) = sum_Q B^Q_ia B^Q_jb,

    E_os = -sum_q w_q  sum_{QQ'} P^alpha_{QQ'}(t_q) P^beta_{QQ'}(t_q),
    P_{QQ'}(t) = sum_ia B^Q_ia B^Q'_ia exp((e_i - e_a) t).

The cost is O(n_q N_aux^2 o v) and the (ia|jb) tensor is never formed.

Relation to pyCMF methods: ``c_os * E_os`` is the SOS-MP2 energy.  The first
cycle of O2BMP2 from HF orbitals uses amplitudes scaled by c_os and gives
(2 c_os - c_os^2) E_os.  This module is not used by the self-consistent loop;
it only pays off for large numbers of occupied orbitals.

References:
    J. Almlof, Chem. Phys. Lett. 181, 319 (1991)
    Y. Jung, R. C. Lochan, A. D. Dutoi and M. Head-Gordon,
    J. Chem. Phys. 121, 9793 (2004)
'''

import numpy
from pyscf import lib
from pyscf.ao2mo import _ao2mo
from pyscf.lib import logger
from scipy.optimize import least_squares


def laplace_quadrature(xmin, xmax, n):
    '''Exponents t and weights w with sum_k w_k exp(-x t_k) ~ 1/x on [xmin, xmax].

    Least-squares fit of the relative error x sum_k w_k exp(-x t_k) - 1 on a
    logarithmic grid (from the optimize/memory-speed branch).  With 10 points
    the opposite-spin energy is within 2e-7 Ha of DF-MP2 for the test
    molecules; the fit depends slightly on the SciPy version.

    Returns:
        t, w, max_rel_err
    '''
    if xmin <= 0:
        raise ValueError('The Laplace quadrature needs a positive gap.')
    x = numpy.exp(numpy.linspace(numpy.log(xmin), numpy.log(xmax), 300))
    t0 = numpy.exp(numpy.linspace(numpy.log(.3 / xmax), numpy.log(6. / xmin), n))

    def resid(p):
        # bounded exponents keep the trial steps of the fit finite
        p = numpy.clip(p, -60., 60.)
        t, w = numpy.exp(p[:n]), numpy.exp(p[n:])
        return (numpy.exp(-numpy.outer(x, t)) @ w) * x - 1

    w0 = numpy.linalg.lstsq(numpy.exp(-numpy.outer(x, t0)) * x[:, None],
                            numpy.ones_like(x), rcond=None)[0]
    p0 = numpy.concatenate([numpy.log(t0), numpy.log(numpy.abs(w0) + 1e-8)])
    sol = least_squares(resid, p0, method='lm', max_nfev=4000)
    p = numpy.clip(sol.x, -60., 60.)
    return numpy.exp(p[:n]), numpy.exp(p[n:]), abs(resid(p)).max()


def _bov(with_df, c, nocc):
    '''B^Q_ia as a (naux, nocc*nvir) array.'''
    nmo = c.shape[1]
    nvir = nmo - nocc
    out = numpy.empty((with_df.get_naoaux(), nocc * nvir))
    if nocc == 0 or nvir == 0:
        return out
    p0 = 0
    for eri1 in with_df.loop():
        p1 = p0 + eri1.shape[0]
        out[p0:p1] = _ao2mo.nr_e2(eri1, numpy.asarray(c, order='F'),
                                  (0, nocc, nocc, nmo), aosym='s2').reshape(p1 - p0, -1)
        p0 = p1
    return out


def os_energy(with_df, mo_energy, mo_coeff, nocc, nquad=10, verbose=None):
    '''Opposite-spin second-order energy E_os (unscaled).

    Args:
        with_df : PySCF density-fitting object
        mo_energy, mo_coeff, nocc : one entry (closed shell) or two entries
            (alpha, beta) per argument
        nquad : number of quadrature points

    Returns:
        E_os (negative)
    '''
    if len(nocc) == 1:
        mo_energy, mo_coeff, nocc = [mo_energy[0]] * 2, [mo_coeff[0]] * 2, [nocc[0]] * 2
        closed = True
    else:
        closed = False
    eia = [e[:n, None] - e[None, n:] for e, n in zip(mo_energy, nocc)]
    if min(x.size for x in eia) == 0:
        return 0.
    log = logger.new_logger(with_df, verbose)
    emin = -(eia[0].max() + eia[1].max())
    emax = -(eia[0].min() + eia[1].min())
    t, w, err = laplace_quadrature(emin, emax, nquad)
    if err > 1e-4:
        log.warn('Laplace quadrature: max relative error %.1e on [%.3g, %.3g] with %d '
                 'points; increase nquad.', err, emin, emax, nquad)

    b = [_bov(with_df, mo_coeff[0], nocc[0])]
    b.append(b[0] if closed else _bov(with_df, mo_coeff[1], nocc[1]))
    e = 0.
    for tq, wq in zip(t, w):
        p = []
        for s in range(1 if closed else 2):
            bt = b[s] * numpy.exp(eia[s].ravel() * (.5 * tq))
            p.append(lib.dot(bt, bt.T))
        if closed:
            p.append(p[0])
        e -= wq * numpy.dot(p[0].ravel(), p[1].ravel())
    log.debug('Laplace-DF E_os = %.15g (%d points, quadrature error %.1e)', e, nquad, err)
    return e


def sos_mp2_energy(mp, c_os=None, nquad=10):
    '''SOS-MP2 correlation energy c_os * E_os on the orbitals of ``mp``
    (converged orbitals if available, otherwise the starting orbitals).'''
    if mp.with_df is None:
        raise RuntimeError('Laplace-DF needs density fitting (mp.density_fit()).')
    if c_os is None:
        c_os = mp.c_os
    if mp.mo_energy is not None:
        mo_energy, mo_coeff, nocc = mp._channels()
    else:
        mo_energy, mo_coeff, nocc = mp._init_orbitals()
    return c_os * os_energy(mp.with_df, mo_energy, mo_coeff, nocc, nquad, mp.verbose)
