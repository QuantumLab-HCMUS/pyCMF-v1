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
One-sided tensor hypercontraction of the density-fitted integrals,

    (pq|rs) ~ sum_P X_pP X_qP V_P,rs ,      X_pP = phi_p(r_P),

(interpolative separable density fitting).  The interpolation points r_P are
selected once per geometry from a molecular grid by a pivoted Cholesky
decomposition of S_PP' = (sum_mu phi_mu(r_P) phi_mu(r_P'))^2, and V follows from
a least-squares fit of the orbital products.  The factorisation is made in the
AO basis, so an orbital update costs two AO->MO transformations.

References:
    R. M. Parrish et al., J. Chem. Phys. 137, 224106 (2012)   [LS-THC]
    J. Lu and L. Ying, J. Comput. Phys. 302, 329 (2015)       [ISDF]
    D. A. Matthews, J. Chem. Theory Comput. 16, 1382 (2020)   [pivoted grids]
'''

import numpy
import scipy.linalg
from pyscf import dft, lib
from pyscf.ao2mo import _ao2mo


def _pivoted_points(x, npt, tol):
    '''Pivoted Cholesky of (x x^T)^2, x[grid, ao]; returns the pivots.'''
    ng = x.shape[0]
    diag = numpy.einsum('gi,gi->g', x, x)**2
    npt = min(npt, ng)
    low = numpy.empty((npt, ng))
    piv = []
    d0 = diag.max()
    for k in range(npt):
        p = int(diag.argmax())
        if diag[p] < tol * d0:
            break
        row = x.dot(x[p])**2
        if k:
            row -= low[:k, p].dot(low[:k])
        low[k] = row / numpy.sqrt(diag[p])
        diag = diag - low[k]**2
        diag[p] = -1.
        piv.append(p)
    return numpy.array(piv)


class THC:
    '''Factors of one geometry.

    Args:
        with_df : density-fitting object (three-index AO integrals)
        c_thc : number of points per basis function
        grid_level : PySCF grid from which the points are selected
    '''

    def __init__(self, mol, with_df, c_thc=8., grid_level=1, tol=1e-11):
        self.mol, self.with_df = mol, with_df
        grids = dft.gen_grid.Grids(mol)
        grids.level = grid_level
        grids.prune = None
        grids.verbose = 0
        grids.build(with_non0tab=False)
        ao = dft.numint.eval_ao(mol, grids.coords)
        ao *= (abs(grids.weights)**.25)[:, None]
        nao = ao.shape[1]
        norm = numpy.einsum('gi,gi->g', ao, ao)
        ao = ao[norm > 1e-6 * norm.max()]
        piv = _pivoted_points(ao, int(numpy.ceil(c_thc * nao)), tol)
        self.x = x = numpy.asarray(ao[piv].T, order='C')     # (nao, npt)
        npt = x.shape[1]
        s = x.T.dot(x)**2
        # D[P, Q] with V_P,rs = sum_Q D[P, Q] B^Q_rs
        e = numpy.empty((npt, with_df.get_naoaux()))
        p0 = 0
        for eri1 in with_df.loop():
            p1 = p0 + eri1.shape[0]
            low = lib.unpack_tril(eri1)
            for q in range(p1 - p0):
                e[:, p0 + q] = numpy.einsum('mP,mP->P', x, low[q].dot(x))
            p0 = p1
        # diagonal scaling before the fit: the points differ much in weight
        sc = 1. / numpy.sqrt(s.diagonal())
        w, u = scipy.linalg.eigh(s * sc[:, None] * sc)
        keep = w > 1e-10 * w[-1]
        u = u[:, keep]
        self.d = sc[:, None] * (u / w[keep]).dot(u.T.dot(sc[:, None] * e))
        self.npt = npt

    def mo_factors(self, c):
        '''X[p, P] and V[P, r, s] in the basis of the orbitals c.'''
        n = c.shape[1]
        co = numpy.asarray(c, order='F')
        v = numpy.zeros((self.npt, n * n))
        p0 = 0
        for eri1 in self.with_df.loop():
            p1 = p0 + eri1.shape[0]
            b = _ao2mo.nr_e2(eri1, co, (0, n, 0, n), aosym='s2')
            lib.dot(self.d[:, p0:p1], b, 1, v, 1)
            p0 = p1
        return c.T.dot(self.x), v.reshape(self.npt, n, n)
