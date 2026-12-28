"""Analytic nuclear gradient of RHF-based OBMP2 / O2BMP2 (Lagrangian + Z-vector).

OBMP2 is not variational.  Its stationarity conditions, with y = (kappa, eps):

    F_pq(y) = fbar_pq            (p > q)     orbitals diagonalise fbar
    F_p (y) = fbar_pp - eps_p                orbital energies used in the amplitudes

Lagrangian  L = E + lambda . F,  with  J^T lambda = -dE/dy  (J = dF/dy), and

    dE/dR = sum D_pq h^R_pq + sum G_pqrs (pq|rs)^R - 1/2 sum Y_pq S^R_pq + V_nn^R

where D = dL/dh_MO, G = dL/dg_MO (symmetrised), Y = dL/dM for the orbital change
C -> C (1 + M), and S^R the MO overlap derivative (symmetric connection of the orbitals).

E and fbar are written here as JAX functions of the MO integrals and eps, a transcription of
pycmf.mol.bch / pycmf.core.amplitudes for one (restricted) channel; all derivatives with
respect to h, g, eps and the orbital rotations are exact (automatic differentiation, no finite
differences).  Full 4-index MO tensors: for small molecules (validation and benchmark stage).
"""
import numpy as np
import jax
import jax.numpy as jnp
from pyscf import ao2mo, lib
from pyscf.grad import rhf as rhf_grad

jax.config.update('jax_enable_x64', True)


# ---------------------------------------------------------------------------
# OBMP2 energy and correlated Fock matrix in the MO basis (restricted reference)

def obmp2_terms(h, g, eps, nocc, c_os=1., c_ss=1., bch_order=2, shift=0.):
    '''Electronic energy and fbar (MO) of RHF-OBMP2 for MO integrals h, g=(pq|rs), eps.'''
    o = nocc
    n = h.shape[0]
    f = h + 2 * jnp.einsum('pqii->pq', g[:, :, :o, :o]) - jnp.einsum('piiq->pq', g[:, :o, :o, :])
    e_hf = jnp.trace(h[:o, :o]) + jnp.trace(f[:o, :o])

    eia = eps[:o, None] - eps[None, o:]
    denom = eia[:, :, None, None] + eia[None, None, :, :] - shift
    t = g[:o, o:, :o, o:] / denom

    def tt(x):
        return x.transpose(0, 3, 2, 1)

    t_ss = c_ss * t
    t_os = c_os * t
    items = [(t_ss, t_ss - tt(t_ss)), (t_os, t_os)]      # (t, tbar) of the two spin blocks
    tsum = t_ss - tt(t_ss) + t_os
    weight = 2.

    # first order  [H, A]_1
    c1 = jnp.zeros((n, n))
    c1 = c1.at[:, :o].add(2 * jnp.einsum('iapl,iakl->pk', g[:o, o:, :, o:], tsum))
    c1 = c1.at[:, o:].add(-2 * jnp.einsum('iakp,iakl->pl', g[:o, o:, :o, :], tsum))
    c0 = -weight * jnp.sum(g[:o, o:, :o, o:] * tsum)
    fov = f[:o, o:]
    c1 = c1.at[:o, o:].add(2 * jnp.einsum('ia,iakl->kl', fov, tsum))

    if bch_order == 1:
        c0 = .5 * c0
        c1 = .5 * c1
    elif bch_order == 2:
        y1 = jnp.einsum('ia,iakl->kl', fov, tsum)
        c1 = c1.at[:o, o:].add(jnp.einsum('iakl,kl->ia', tsum, y1))
        fo, fv_ = f[:o, :o], f[o:, o:]
        r_occ = jnp.zeros((o, o))
        r_vir = jnp.zeros((n - o, n - o))
        for a, b in items:
            fv = jnp.einsum('ac,icjd->iajd', fv_, b)
            gg = jnp.einsum('ik,kajd->iajd', fo, b)
            c1 = c1.at[:o, :o].add(jnp.einsum('iajb,kajb->ik', a, fv))
            c1 = c1.at[o:, o:].add(jnp.einsum('iajb,icjb->ac', a, gg))
            gg = gg - fv
            c1 = c1.at[:o, :o].add(-jnp.einsum('iajb,iakb->jk', a, gg))
            c1 = c1.at[o:, o:].add(jnp.einsum('iajb,iajd->bd', a, gg))
            c0 = c0 + weight * jnp.sum(a * gg)
            r_occ = r_occ + jnp.einsum('iajb,kajb->ik', a, b)
            r_vir = r_vir + jnp.einsum('iajb,icjb->ac', a, b)
        c1 = c1.at[:, :o].add(-f[:, :o] @ r_occ.T)
        c1 = c1.at[:, o:].add(-f[:, o:] @ r_vir)
    else:
        raise ValueError('bch_order must be 1 or 2')
    v = .5 * (c1 + c1.T)
    e_c = c0 + 2 * jnp.trace(v[:o, :o])
    return e_hf + e_c, f + v


def _rotate(h, g, m):
    '''h, g for the orbitals C (1 + m), to first order in m (m need not be antisymmetric).'''
    h1 = h + m.T @ h + h @ m
    g1 = (g + jnp.einsum('tqrs,tp->pqrs', g, m) + jnp.einsum('ptrs,tq->pqrs', g, m)
          + jnp.einsum('pqts,tr->pqrs', g, m) + jnp.einsum('pqrt,ts->pqrs', g, m))
    return h1, g1


def _sym8(x):
    '''Average of a 4-index array over the 8 permutations of real (pq|rs).'''
    x = .5 * (x + x.transpose(1, 0, 2, 3))
    x = .5 * (x + x.transpose(0, 1, 3, 2))
    return .5 * (x + x.transpose(2, 3, 0, 1))


class OBMP2Gradient:
    '''Analytic gradient of a converged restricted pycmf OBMP2/O2BMP2 object (no DF,
    no frozen core, no Laplace).'''

    def __init__(self, mp):
        if len(np.asarray(mp.mo_coeff).shape) != 2:
            raise NotImplementedError('restricted reference only')
        if mp.with_df is not None or getattr(mp, 'laplace', False) or mp._ncore([1])[0]:
            raise NotImplementedError('DF, Laplace and frozen core are not implemented')
        if hasattr(mp, 'ac') or hasattr(mp, 'xc'):
            raise NotImplementedError('double hybrids (OBDH) are not implemented yet')
        self.mp = mp
        self.mol = mp.mol
        self.opts = dict(c_os=float(mp.c_os), c_ss=float(mp.c_ss), bch_order=int(mp.bch_order),
                         shift=float(mp.level_shift))
        self.info = {}

    def _mo_integrals(self):
        mol, c = self.mol, np.asarray(self.mp.mo_coeff)
        n = c.shape[1]
        h = c.T @ self.mp._scf.get_hcore() @ c
        g = ao2mo.restore(1, ao2mo.full(mol, c, compact=True), n)
        return jnp.asarray(h), jnp.asarray(g)

    def kernel(self, solver='auto', degen_tol=1e-8):
        """solver: 'direct' (full J by forward AD), 'krylov' (GMRES with J^T products by
        reverse AD, preconditioned by the orbital-energy differences) or 'auto'.
        Rotations between orbitals with |eps_p - eps_q| < degen_tol are redundant (E and
        the conditions are invariant under them) and are removed with their condition."""
        mp, mol = self.mp, self.mol
        c = np.asarray(mp.mo_coeff)
        eps0 = jnp.asarray(mp.mo_energy)
        e_np = np.asarray(mp.mo_energy)
        nocc = int(np.count_nonzero(np.asarray(mp.mo_occ) > 0))
        n = c.shape[1]
        h, g = self._mo_integrals()
        opts = self.opts
        il = np.tril_indices(n, -1)
        keep = np.abs(e_np[il[0]] - e_np[il[1]]) >= degen_tol
        il = (il[0][keep], il[1][keep])
        self.info['n_redundant'] = int((~keep).sum())
        nk = len(il[0])

        def unpack(y):
            k = jnp.zeros((n, n)).at[il].set(y[:nk])
            return k - k.T, y[nk:]

        def ef(y):
            k, eps = unpack(y)
            h1, g1 = _rotate(h, g, k)
            e, fb = obmp2_terms(h1, g1, eps, nocc, **opts)
            return e, jnp.concatenate([fb[il], jnp.diag(fb) - eps])

        y0 = jnp.concatenate([jnp.zeros(nk), eps0])
        e0, F0 = ef(y0)
        self.info['e_elec'] = float(e0)
        self.info['max_F'] = float(jnp.abs(F0).max())
        dEdy = jax.grad(lambda y: ef(y)[0])(y0)
        F = lambda y: ef(y)[1]
        if solver == 'auto':
            solver = 'direct' if len(y0) <= 150 else 'krylov'   # jacfwd holds N copies of n^4 arrays
        self.info['solver'] = solver
        if solver == 'direct':
            J = jax.jacfwd(F)(y0)
            lam = jnp.linalg.solve(J.T, -dEdy)
            self.info['condJ'] = float(np.linalg.cond(np.asarray(J)))
        else:                                    # Krylov with J^T products (VJP)
            import scipy.sparse.linalg as sla
            _, vjp = jax.vjp(F, y0)
            vjp = jax.jit(vjp)
            d = np.concatenate([e_np[il[0]] - e_np[il[1]], -np.ones(n)])
            op = sla.LinearOperator((len(y0),) * 2, dtype=float,
                                    matvec=lambda v: np.array(vjp(jnp.asarray(v))[0]))
            prec = sla.LinearOperator((len(y0),) * 2, dtype=float, matvec=lambda v: v / d)
            it = [0]
            lam, info = sla.gmres(op, -np.array(dEdy), M=prec, rtol=1e-12, atol=0.,
                                  restart=300, maxiter=50,
                                  callback=lambda r: it.__setitem__(0, it[0] + 1),
                                  callback_type='pr_norm')
            if info != 0:
                raise RuntimeError('Z-vector GMRES did not converge (%d)' % info)
            self.info['gmres_iter'] = it[0]
            self.info['condJ'] = float('nan')
            lam = jnp.asarray(lam)
        resid = jax.vjp(F, y0)[1](lam)[0] + dEdy
        self.info['zvec_residual'] = float(jnp.abs(resid).max())
        self.info['max_dEdkappa'] = float(jnp.abs(dEdy[:nk]).max())

        def lagr(hh, gg, m):
            h1, g1 = _rotate(hh, gg, m)
            e, fb = obmp2_terms(h1, g1, eps0, nocc, **opts)
            return e + lam @ jnp.concatenate([fb[il], jnp.diag(fb) - eps0])

        m0 = jnp.zeros((n, n))
        D, G, Y = jax.grad(lagr, argnums=(0, 1, 2))(h, g, m0)
        D = np.asarray(.5 * (D + D.T))
        G = np.asarray(_sym8(G))
        Y = np.asarray(Y)
        self.D, self.G, self.Y, self.lam = D, G, Y, np.asarray(lam)
        return self.contract(c, D, G, Y)

    def contract(self, c, D, G, Y):
        '''dE/dR from the MO-basis effective densities.'''
        mol = self.mol
        d_ao = c @ D @ c.T
        g_ao = lib.einsum('pqrs,ip,jq,kr,ls->ijkl', G, c, c, c, c)
        gr = rhf_grad.Gradients(self.mp._scf)
        hcore_deriv = gr.hcore_generator(mol)
        ip1 = mol.intor('int2e_ip1', comp=3)          # (nabla mu nu|lam sig)
        ipovlp = mol.intor('int1e_ipovlp', comp=3)    # (nabla mu|nu)
        aoslices = mol.aoslice_by_atom()
        de = np.zeros((mol.natm, 3))
        for a in range(mol.natm):
            p0, p1 = aoslices[a, 2:]
            de[a] += np.einsum('xij,ij->x', hcore_deriv(a), d_ao)
            de[a] -= 4 * np.einsum('xijkl,ijkl->x', ip1[:, p0:p1], g_ao[p0:p1])
            s1 = np.zeros((3,) + d_ao.shape)
            s1[:, p0:p1] -= ipovlp[:, p0:p1]
            s1 = s1 + s1.transpose(0, 2, 1)
            s1_mo = np.einsum('ip,xij,jq->xpq', c, s1, c)
            de[a] -= .5 * np.einsum('xpq,pq->x', s1_mo, Y)
        de += gr.grad_nuc(mol)
        self.de = de
        return de
