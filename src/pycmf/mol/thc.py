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


def _kmeans_points(mol, npt, grid_level=1, max_iter=30, seed=1, max_memory=2000):
    """Interpolation points by weighted k-means (centroidal Voronoi
    tessellation) of a molecular grid.

    The weight of a grid point is w_g rho(r_g)^2, rho = sum_mu phi_mu^2, the
    weight of the orbital products in the least-squares fit (Dong, Hu and
    Lin, J. Chem. Theory Comput. 14, 1311 (2018)).  Memory O(N_grid); the
    AO values are evaluated in blocks.  Returns the (npt, 3) centroids.
    """
    from scipy.spatial import cKDTree
    grids = dft.gen_grid.Grids(mol)
    grids.level = grid_level
    grids.verbose = 0
    grids.build(with_non0tab=False)
    coords, gw = grids.coords, abs(grids.weights)
    ng, nao = coords.shape[0], mol.nao
    rho = numpy.empty(ng)
    blk = max(64, int(max_memory * 1e6 / 8 / max(nao, 1) / 4))
    for g0 in range(0, ng, blk):
        ao = dft.numint.eval_ao(mol, coords[g0:g0 + blk])
        rho[g0:g0 + blk] = numpy.einsum('gi,gi->g', ao, ao)
    w = gw * rho**2
    keep = w > 1e-14 * w.max()
    coords, w = coords[keep], w[keep]
    npt = min(npt, coords.shape[0])
    rng = numpy.random.RandomState(seed)
    # weighted sampling without replacement as the start
    cen = coords[rng.choice(coords.shape[0], npt, replace=False, p=w / w.sum())].copy()
    for _ in range(max_iter):
        lab = cKDTree(cen).query(coords)[1]
        wsum = numpy.bincount(lab, weights=w, minlength=npt)
        new = numpy.empty_like(cen)
        for k in range(3):
            new[:, k] = numpy.bincount(lab, weights=w * coords[:, k], minlength=npt)
        empty = wsum <= 0
        new[~empty] /= wsum[~empty, None]
        new[empty] = cen[empty]
        shift = abs(new - cen).max()
        cen = new
        if shift < 1e-4:
            break
    return cen


def _atomic_points(mol, npt, grid_level=1, tol=1e-11, cand=4., max_memory=2000):
    """Two-stage pivoted Cholesky: candidates per atom (grid points closest
    to the atom, about ``cand`` times its share of points), then a global
    pivoted Cholesky on the candidates.  Memory O(npt * cand * npt) instead
    of O(npt * N_grid).  Returns the weighted AO values (ncand_kept, nao)
    at the selected points.
    """
    from scipy.spatial import cKDTree
    grids = dft.gen_grid.Grids(mol)
    grids.level = grid_level
    grids.prune = None
    grids.verbose = 0
    grids.build(with_non0tab=False)
    coords, gw = grids.coords, abs(grids.weights)
    lab = cKDTree(mol.atom_coords()).query(coords)[1]
    nao = mol.nao
    ao_loc = mol.ao_loc_nr()
    nao_atom = numpy.array([ao_loc[b1] - ao_loc[b0] for b0, b1 in
                            mol.aoslice_by_atom()[:, :2]])
    rows = []
    for a in range(mol.natm):
        sel = numpy.flatnonzero(lab == a)
        if sel.size == 0:
            continue
        na = int(numpy.ceil(cand * npt * nao_atom[a] / nao))
        ao = dft.numint.eval_ao(mol, coords[sel])
        ao *= (gw[sel]**.25)[:, None]
        norm = numpy.einsum('gi,gi->g', ao, ao)
        ao = ao[norm > 1e-8 * norm.max()]
        piv = _pivoted_points(ao, na, tol)
        rows.append(ao[piv])
        ao = None
    cand_ao = numpy.vstack(rows)
    piv = _pivoted_points(cand_ao, npt, tol)
    return cand_ao[piv]


class THC:
    '''Factors of one geometry.

    Args:
        with_df : density-fitting object (three-index AO integrals)
        c_thc : number of points per basis function
        grid_level : PySCF grid from which the points are selected
        select : 'cholesky' (pivoted Cholesky on the grid, memory
            N_P x N_grid), 'atomic' (pivoted Cholesky per atom, then on the
            candidates; memory about 2 N_P^2, for large molecules) or
            'kmeans' (weighted k-means centroids; much less accurate here)
        max_memory : MB for the blocks of the fit

    Attributes:
        x : (nao, npt) AO values at the points;  d : (npt, naux), with
        B^Q_mn ~ sum_P x_mP x_nP d_PQ;  npt
    '''

    def __init__(self, mol, with_df, c_thc=8., grid_level=1, tol=1e-11, select='cholesky',
                 max_memory=None):
        self.mol, self.with_df = mol, with_df
        self.select = select
        if max_memory is None:
            max_memory = getattr(with_df, 'max_memory', 4000)
        nao = mol.nao
        npt = int(numpy.ceil(c_thc * nao))
        if select == 'atomic':
            self.x = x = numpy.asarray(_atomic_points(mol, npt, grid_level, tol).T, order='C')
        elif select == 'kmeans':
            cen = _kmeans_points(mol, npt, grid_level, max_memory=max_memory)
            x = dft.numint.eval_ao(mol, cen)
            x /= numpy.linalg.norm(x, axis=1)[:, None]
            self.x = x = numpy.asarray(x.T, order='C')
        elif select == 'cholesky':
            grids = dft.gen_grid.Grids(mol)
            grids.level = grid_level
            grids.prune = None
            grids.verbose = 0
            grids.build(with_non0tab=False)
            ao = dft.numint.eval_ao(mol, grids.coords)
            ao *= (abs(grids.weights)**.25)[:, None]
            norm = numpy.einsum('gi,gi->g', ao, ao)
            ao = ao[norm > 1e-6 * norm.max()]
            piv = _pivoted_points(ao, npt, tol)
            self.x = x = numpy.asarray(ao[piv].T, order='C')     # (nao, npt)
            ao = None
        else:
            raise ValueError("select must be 'cholesky', 'atomic' or 'kmeans'")
        self.npt = x.shape[1]
        self.d = self._fit(max_memory)
        self._z = None

    def _fit(self, max_memory):
        '''Least-squares d: sum_P x_mP x_nP d_PQ ~ B^Q_mn.'''
        x, npt, nao = self.x, self.x.shape[1], self.x.shape[0]
        s = x.T.dot(x)**2
        # E[P, Q] = sum_mn x_mP x_nP B^Q_mn, in blocks of the auxiliary index
        e = numpy.empty((npt, self.with_df.get_naoaux()))
        blk = max(1, int(max_memory * .3e6 / 8 / (nao * (nao + npt))))
        p0 = 0
        for eri1 in self.with_df.loop(blk):
            p1 = p0 + eri1.shape[0]
            low = lib.unpack_tril(eri1)                          # (nq, nao, nao)
            bx = numpy.matmul(low, x)                            # (nq, nao, npt)
            e[:, p0:p1] = numpy.einsum('mP,qmP->Pq', x, bx)
            low = bx = None
            p0 = p1
        # diagonal scaling before the fit: the points differ much in weight
        sc = 1. / numpy.sqrt(s.diagonal())
        w, u = scipy.linalg.eigh(s * sc[:, None] * sc)
        keep = w > 1e-10 * w[-1]
        u = u[:, keep]
        return sc[:, None] * (u / w[keep]).dot(u.T.dot(sc[:, None] * e))

    @property
    def z(self):
        '''Z = d d^T: (ij|kl) ~ sum_PP' x_iP x_jP Z_PP' x_kP' x_lP'.'''
        if self._z is None:
            self._z = lib.dot(self.d, self.d.T)
        return self._z

    def cderi(self):
        '''The three-index tensor represented by the factors, packed as
        PySCF's _cderi (naux, nao_pair); for tests.'''
        nao = self.x.shape[0]
        idx = numpy.tril_indices(nao)
        pair = (self.x[idx[0]] * self.x[idx[1]])                 # (npair, npt)
        return lib.dot(self.d.T, pair.T)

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
