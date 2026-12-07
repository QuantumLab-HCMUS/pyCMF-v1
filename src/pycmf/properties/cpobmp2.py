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

r'''
Coupled-perturbed OBMP2 for imaginary one-electron perturbations.  EXPERIMENTAL.

An imaginary Hermitian perturbation i*lambda*h (h real antisymmetric, e.g. the
orbital Zeeman or the spin-orbit operator) rotates the orbitals as
C -> C (1 + i X) with X real symmetric.  To first order the imaginary part of
the spin-sigma Fock matrix in the rotated MO basis is

    R^s(X) = F^s X - X F^s + V^s[D^a(1), D^b(1)] + s_s h,

    D^s(1) = C (X n^s - n^s X) C^T          (real antisymmetric, AO basis),

with F^s the converged (correlated) Fock matrix in the MO basis, n^s the
occupation numbers and s_s the spin sign of the perturbation.  The kernel V is

    level 'B'     V^s = -K[D^s(1)]  (the Coulomb part vanishes for an
                  antisymmetric density); the correlation potential rotates
                  with the orbitals (it enters F^s X - X F^s) but does not
                  respond.  Level (B) of the g-tensor report.
    'uncoupled'   V = 0.

The response equations are the first-order stationarity conditions:

    unrestricted (UOBMP2)   R^a_vo = 0 and R^b_vo = 0, X^a and X^b independent;
    restricted open shell   one X for both spins on the closed (c), open (o) and
    (RO-OBMP2)              virtual (v) blocks, with the Roothaan conditions
                            R^b_oc = 0, (R^a + R^b)_vc = 0, R^a_vo = 0.

For a Hartree-Fock reference (F^s = HF Fock matrices) these rows are the
gradient of the energy, so the response matrix is the (symmetric) orbital
Hessian and the interchange theorem holds; :func:`solve` is checked against it.
The full CP-OBMP2 kernel (level 'C': response of the correlation potential and
of the amplitudes) is not implemented.
'''

import numpy
from pyscf import lib
from pyscf.lib import logger

LEVELS = ('B', 'uncoupled')


class Reference:
    '''Orbitals and Fock matrices that define the response problem.

    Attributes:
        hf : mean-field object providing ``get_k``
        mo_coeff : (C^a, C^b); identical arrays for a restricted open shell
        nocc : (n^a, n^b)
        fock_mo : (F^a, F^b) in the MO basis
        restricted : True for restricted open shell (orbitals ordered
            [closed | open | virtual], n^b closed and n^a - n^b open orbitals)
    '''

    def __init__(self, hf, mo_coeff, nocc, fock_mo, restricted=False):
        self.hf = hf
        self.mo_coeff = [numpy.asarray(c) for c in mo_coeff]
        self.nocc = [int(n) for n in nocc]
        self.fock_mo = [numpy.asarray(f) for f in fock_mo]
        self.restricted = bool(restricted)
        self.mol = hf.mol
        if self.restricted:
            if self.nocc[1] > self.nocc[0]:
                raise ValueError('Restricted open shell needs n_alpha >= n_beta.')
            if not numpy.array_equal(self.mo_coeff[0], self.mo_coeff[1]):
                raise ValueError('Restricted open shell needs one set of orbitals.')
        self.occ = [(numpy.arange(c.shape[1]) < n).astype(float)
                    for c, n in zip(self.mo_coeff, self.nocc)]

    @classmethod
    def from_obmp2(cls, mp):
        '''From a converged UOBMP2/UO2BMP2/OBDH (unrestricted) or ROOBMP2.'''
        from pycmf.mol.roobmp2 import ROOBMP2
        _, mo_coeff, nocc = mp._channels()
        if len(nocc) != 2:
            raise ValueError('The response needs an open-shell (two-channel) reference.')
        fock = mp.get_intermediates().fock_mo
        return cls(mp.get_hf(), mo_coeff, nocc, fock, isinstance(mp, ROOBMP2))

    @classmethod
    def from_scf(cls, mf):
        '''From a converged UHF or ROHF object (Hartree-Fock limit).'''
        from pyscf import scf
        if isinstance(mf, scf.uhf.UHF):
            idx = [numpy.argsort(-o, kind='stable') for o in mf.mo_occ]
            mo = [numpy.asarray(c)[:, i] for c, i in zip(mf.mo_coeff, idx)]
            nocc = [int(numpy.count_nonzero(o > 0)) for o in mf.mo_occ]
            fock = mf.get_fock()
            return cls(mf, mo, nocc, [c.T.dot(f).dot(c) for c, f in zip(mo, fock)])
        if isinstance(mf, scf.rohf.ROHF):
            occ = numpy.asarray(mf.mo_occ)
            idx = numpy.hstack([numpy.where(occ == n)[0] for n in (2, 1, 0)])
            c = numpy.asarray(mf.mo_coeff)[:, idx]
            nb = int(numpy.count_nonzero(occ == 2))
            na = nb + int(numpy.count_nonzero(occ == 1))
            fock = mf.get_fock()
            fa, fb = fock.focka, fock.fockb
            return cls(mf, [c, c], [na, nb], [c.T.dot(fa).dot(c), c.T.dot(fb).dot(c)],
                       restricted=True)
        raise TypeError('from_scf needs a UHF or ROHF object.')

    # ---- parameterisation of X
    def blocks(self):
        '''Non-redundant blocks (spin or None, rows, cols) of X.'''
        nmo = self.mo_coeff[0].shape[1]
        if self.restricted:
            na, nb = self.nocc
            c, o, v = slice(0, nb), slice(nb, na), slice(na, nmo)
            return [(None, o, c), (None, v, c), (None, v, o)]
        out = []
        for s, (cs, n) in enumerate(zip(self.mo_coeff, self.nocc)):
            out.append((s, slice(n, cs.shape[1]), slice(0, n)))
        return out

    def size(self):
        return sum(_len(r) * _len(c) for _, r, c in self.blocks())

    def unpack(self, x):
        '''Vector -> (X^a, X^b), real symmetric matrices.'''
        nmo = [c.shape[1] for c in self.mo_coeff]
        xs = [numpy.zeros((n, n)) for n in nmo]
        p0 = 0
        for s, r, c in self.blocks():
            p1 = p0 + _len(r) * _len(c)
            blk = x[p0:p1].reshape(_len(r), _len(c))
            for t in ((0, 1) if s is None else (s,)):
                xs[t][r, c] = blk
                xs[t][c, r] = blk.T
            p0 = p1
        return xs

    def rows(self, res):
        '''(R^a, R^b) -> vector of the stationarity conditions.'''
        out = []
        if self.restricted:
            (_, o, c), (_, v, _c), (_, _v, _o) = self.blocks()
            out.append(res[1][o, c])
            out.append(res[0][v, c] + res[1][v, c])
            out.append(res[0][v, o])
        else:
            for s, r, c in self.blocks():
                out.append(res[s][r, c])
        return numpy.hstack([b.ravel() for b in out])

    def diagonal(self):
        '''Diagonal of the zeroth-order part, used as preconditioner.'''
        e = [numpy.diag(f) for f in self.fock_mo]
        out = []
        if self.restricted:
            (_, o, c), (_, v, _c), (_, _v, _o) = self.blocks()
            out.append(e[1][o, None] - e[1][None, c])
            ea = e[0] + e[1]
            out.append(ea[v, None] - ea[None, c])
            out.append(e[0][v, None] - e[0][None, o])
        else:
            for s, r, c in self.blocks():
                out.append(e[s][r, None] - e[s][None, c])
        return numpy.hstack([b.ravel() for b in out])

    # ---- response
    def densities(self, xs):
        '''First-order (imaginary part) AO densities D^s(1), real antisymmetric.'''
        out = []
        for c, n, x in zip(self.mo_coeff, self.occ, xs):
            d = x * n[None, :] - n[:, None] * x
            out.append(c.dot(d).dot(c.T))
        return out

    def kernel(self, dms, level):
        '''V^s in the MO basis for a list of (D^a(1), D^b(1)) pairs.'''
        if level == 'uncoupled':
            return [[0., 0.] for _ in dms]
        if level != 'B':
            raise NotImplementedError('CP-OBMP2 level %r is not implemented.' % (level,))
        nset = len(dms)
        stack = numpy.array([d for pair in dms for d in pair])
        vk = numpy.asarray(self.hf.get_k(self.mol, stack, hermi=0)).reshape(nset, 2, *stack.shape[1:])
        return [[-c.T.dot(vk[k, s]).dot(c) for s, c in enumerate(self.mo_coeff)]
                for k in range(nset)]

    def residual(self, xs, v, h=None):
        res = []
        for s in range(2):
            f = self.fock_mo[s]
            r = f.dot(xs[s]) - xs[s].dot(f) + v[s]
            if h is not None:
                r = r + h[s]
            res.append(r)
        return res


def _len(s):
    return s.stop - s.start


def solve(ref, h_ao, signs=(1., 1.), level='B', conv_tol=1e-9, max_cycle=100,
          verbose=None):
    '''First-order densities for the perturbations i*sign_s*h_ao[k].

    Args:
        ref : :class:`Reference`
        h_ao : (nset, nao, nao) real antisymmetric perturbation matrices
        signs : spin signs (1, 1) for a spin-independent perturbation (orbital
            Zeeman), (1, -1) for a spin-dependent one (spin-orbit along z)
        level : 'B' or 'uncoupled'

    Returns:
        (D^a(1), D^b(1)) as two (nset, nao, nao) arrays
    '''
    log = logger.new_logger(ref.hf, verbose)
    h_ao = numpy.asarray(h_ao)
    if h_ao.ndim == 2:
        h_ao = h_ao[None]
    nset = h_ao.shape[0]
    h_mo = [[signs[s] * c.T.dot(h).dot(c) for s, c in enumerate(ref.mo_coeff)]
            for h in h_ao]
    zero = [numpy.zeros_like(f) for f in ref.fock_mo]
    b = numpy.array([ref.rows(ref.residual(zero, zero, hk)) for hk in h_mo])
    diag = ref.diagonal()
    if numpy.any(abs(diag) < 1e-6):
        log.warn('CP-OBMP2: near-zero preconditioner (%.1e); the response may be '
                 'ill-conditioned', abs(diag).min())
    diag = numpy.where(abs(diag) < 1e-8, 1e-8, diag)

    def matvec(x):
        x = numpy.asarray(x).reshape(-1, ref.size())
        xs = [ref.unpack(xk) for xk in x]
        vs = ref.kernel([ref.densities(xk) for xk in xs], level)
        return numpy.array([ref.rows(ref.residual(xk, vk)) for xk, vk in zip(xs, vs)])

    # (1 + P^-1 (A - P)) x = -P^-1 b, P = diag
    def aop(x):
        x = numpy.asarray(x).reshape(-1, ref.size())
        return (matvec(x) - x * diag) / diag

    x = lib.krylov(aop, -b / diag, tol=conv_tol, max_cycle=max_cycle, verbose=log)
    x = numpy.asarray(x).reshape(nset, -1)
    err = abs(matvec(x) + b).max()
    if err > max(1e3 * conv_tol, 1e-6):
        log.warn('CP-OBMP2 residual %.1e after %d cycles', err, max_cycle)
    dms = [ref.densities(ref.unpack(xk)) for xk in x]
    return (numpy.array([d[0] for d in dms]), numpy.array([d[1] for d in dms]))
