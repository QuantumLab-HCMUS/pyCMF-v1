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
Electronic g-tensor from OBMP2 orbitals and orbital energies.  EXPERIMENTAL.

The g-tensor is computed following the Breit-Pauli second-order theory
of Neese [JCP 115, 11080 (2001); JCP 122, 034107 (2005)]:

.. math::  \mathbf{g} = g_e\,\mathbf{1} + \Delta\mathbf{g}^{\rm RMC}
           + \Delta\mathbf{g}^{\rm DSO} + \Delta\mathbf{g}^{\rm PSO}

Prefactors follow Neese (2001) with the QED factors set to 1, as in
PySCF's ``prop.gtensor`` module:

* **RMC** (relativistic mass correction): scalar, expectation value.
* **DSO** (diamagnetic spin-orbit / gauge correction): one-electron,
  bare nuclear charges, expectation value.
* **PSO** (paramagnetic spin-orbit / orbital Zeeman): linear response.
  All nine elements come from the same orbital-Zeeman response density
  (coupled-perturbed, :mod:`pycmf.properties.cpobmp2` level B, for UOBMP2
  and RO-OBMP2; or uncoupled); no spin-flip excitations enter, so the tensor
  rotates with the molecule.

A common gauge origin is used (default: electronic charge centre).

Spin-orbit mean-field (SOMF) approximation for the two-electron SOC is
supported via ``somf=True``.  This follows Neese, JCP 122, 034107 (2005)
Eq. (19) and the atomic mean-field integral (AMFI) scheme of
Hess, Marian, Wahlgren, Gropen, CPL 251, 365 (1996).

Simple usage::

    >>> from pyscf import gto, scf
    >>> import pycmf
    >>> mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='cc-pvdz', spin=1)
    >>> mf = scf.UHF(mol).run()
    >>> mp = pycmf.OBMP2(mf).run()
    >>> result = mp.g_tensor()
    >>> print(result.g_principal)
    >>> # With SOMF (recommended for quantitative accuracy):
    >>> result_somf = mp.g_tensor(somf=True)

References:
    Neese, J. Chem. Phys. 115, 11080 (2001)
    Neese, J. Chem. Phys. 122, 034107 (2005)
    Hess, Marian, Wahlgren, Gropen, Chem. Phys. Lett. 251, 365 (1996)
'''

import copy
import numpy
from pyscf import lib
from pyscf.data import nist
from pyscf.lib import logger


ALPHA2 = nist.ALPHA ** 2
GE = nist.G_ELECTRON
MUB = .5  # Bohr magneton in atomic units


# =====================================================================
#  SOMF — Spin-Orbit Mean-Field integrals
# =====================================================================

def _get_jk_soc2e(mol, dm0):
    r'''Two-electron SOC Coulomb (vj) and exchange (vk) matrices.

    Uses the ``int2e_p1vxp1`` integral:
    (p_1 × r_{12}/r_{12}^3 × p_1 | 2) which gives the two-electron
    spin-orbit integrals in the Breit-Pauli approximation.

    Args:
        mol: Mole object.
        dm0: (2, nao, nao) density matrices [dm_alpha, dm_beta].

    Returns:
        vj: (2, 3, nao, nao) — Coulomb-type SOC matrices for each spin
            and each Cartesian component.
        vk: (2, 3, nao, nao) — Exchange-type SOC matrices.
    '''
    from pyscf.scf import _vhf
    vj, vk, vk1 = _vhf.direct_mapdm(
        mol._add_suffix('int2e_p1vxp1'),
        'a4ij', ('lk->s2ij', 'jk->s1il', 'li->s1kj'),
        dm0, 3, mol._atm, mol._bas, mol._env)
    for i in range(3):
        lib.hermi_triu(vj[0, i], hermi=2, inplace=True)
        lib.hermi_triu(vj[1, i], hermi=2, inplace=True)
    vk += vk1
    return vj, vk


def _get_jk_amfi(mol, dm0):
    r'''Atomic mean-field integral (AMFI) approximation for 2e SOC.

    Evaluates the two-electron SOC integrals atom-by-atom, neglecting
    inter-atomic contributions.  This is much cheaper than the full
    integral and usually accurate to ~1% for the SOC.

    Args:
        mol: Mole object.
        dm0: (2, nao, nao) density matrices [dm_alpha, dm_beta].

    Returns:
        vj, vk: same shape as :func:`_get_jk_soc2e`.
    '''
    dma, dmb = dm0
    ao_loc = mol.ao_loc_nr()
    nao = ao_loc[-1]
    vj = numpy.zeros((2, 3, nao, nao))
    vk = numpy.zeros((2, 3, nao, nao))
    atom = copy.copy(mol)
    aoslice = mol.aoslice_by_atom(ao_loc)
    for ia in range(mol.natm):
        b0, b1, p0, p1 = aoslice[ia]
        atom._bas = mol._bas[b0:b1]
        vj1, vk1 = _get_jk_soc2e(
            atom, (dma[p0:p1, p0:p1], dmb[p0:p1, p0:p1]))
        vj[:, :, p0:p1, p0:p1] = vj1
        vk[:, :, p0:p1, p0:p1] = vk1
    return vj, vk


def get_soc_somf(mol, dm0, amfi=True):
    r'''Effective one-electron SOMF spin-orbit operator.

    Builds the SOMF effective SOC matrix:

    .. math::
        h^{\rm SOMF}_l = h^{\rm 1e}_l + h^{\rm 2e,SOMF}_l

    where the two-electron part is contracted with the ground-state
    density following Neese, JCP 122, 034107 (2005), Eq. (19):

    .. math::
        h^{\rm 2e,SOMF}_{l,\mu\nu} = \sum_{\kappa\lambda}
        D^{\rm tot}_{\kappa\lambda}\,
        [({\mu\nu}|{\kappa\lambda})^{\rm SOC}
         - \tfrac{3}{2}\,({\mu\kappa}|{\lambda\nu})^{\rm SOC}]

    For the PSO g-tensor, the SOMF operator replaces the bare 1e SOC
    in the contraction with the response density.

    Args:
        mol: Mole object.
        dm0: (2, nao, nao) density matrices [dm_alpha, dm_beta].
        amfi: bool, use AMFI approximation (default True).

    Returns:
        hso_somf: (3, nao, nao) — effective SOMF SOC matrices, one per
            Cartesian component.  Real, antisymmetric.
    '''
    hso_1e = get_soc1e(mol)

    if amfi:
        vj, vk = _get_jk_amfi(mol, dm0)
    else:
        vj, vk = _get_jk_soc2e(mol, dm0)

    # SOMF (Neese 2005, Eq 19; same form as PySCF make_para_soc2e):
    #   h^SOMF_l = h^1e_l + (α²/4) [J_l[P^α+P^β] - 3/2 K_l[P^α+P^β]]
    # which replaces h^1e_l in the PSO contraction with the response density.
    hso_2e = numpy.zeros_like(hso_1e)
    for l in range(3):
        j_tot = vj[0, l] + vj[1, l]  # sum over both spins
        k_tot = vk[0, l] + vk[1, l]
        hso_2e[l] = (ALPHA2 / 4) * (j_tot - 1.5 * k_tot)

    hso_somf = hso_1e + hso_2e
    return hso_somf


class GTensorResult:
    '''Container for g-tensor results.

    Attributes:
        g : (3, 3) ndarray -- full g-tensor (rows: magnetic field,
            columns: spin).  It need not be symmetric.
        g_principal : (3,) ndarray -- principal g-values (ascending), the
            square roots of the eigenvalues of G = g g^T.
        g_axes : (3, 3) ndarray -- principal axes as columns.
        g_iso : float -- isotropic g = Tr(g) / 3.
        dg_ppm : (3, 3) ndarray -- g-shift in ppm.
        dg_rmc, dg_dso, dg_pso : individual contributions.
    '''
    def __init__(self, g_tot, dg_rmc, dg_dso, dg_pso):
        self.g = g_tot
        self.dg_rmc = dg_rmc
        self.dg_dso = dg_dso
        self.dg_pso = dg_pso
        self.dg = g_tot - GE * numpy.eye(3)
        self.dg_ppm = self.dg * 1e6
        self.g_iso = numpy.trace(g_tot) / 3
        eigvals, eigvecs = numpy.linalg.eigh(g_tot.dot(g_tot.T))
        self.g_principal = numpy.sqrt(eigvals)
        self.g_axes = eigvecs


def _charge_center(mol, dm):
    r_ao = mol.intor_symmetric('int1e_r', comp=3)
    s_ao = mol.intor_symmetric('int1e_ovlp')
    nel = numpy.einsum('ij,ji->', dm, s_ao)
    return numpy.array([numpy.einsum('ij,ji->', dm, r_ao[u])
                        for u in range(3)]) / nel


def get_soc1e(mol):
    r'''One-electron Breit-Pauli SOC integrals.

    Returns the real antisymmetric matrices h_l such that the 1e SOC
    operator is (α²/4) σ·(∇V × p) = Σ_l σ_l (i h_l), i.e. h_l is the
    coefficient of the Pauli matrix σ_l (not of s_l = σ_l/2).
    '''
    return mol.intor_asymmetric('int1e_pnucxp', 3) * (ALPHA2 / 4)


def get_oz1e(mol, gauge_origin):
    r'''Orbital-Zeeman perturbation h1 = -(1/2) <μ|r_O × ∇|ν>.

    Real antisymmetric representation of the imaginary operator
    μ_B B·L with the common gauge origin O (μ_B = 1/2 a.u.).
    '''
    with mol.with_common_origin(gauge_origin):
        return -.5 * mol.intor('int1e_cg_irxp', 3)


def _make_rmc(mol, spindm, effspin):
    r'''Relativistic mass correction:
    Δg^RMC = -(α²/S) Tr[P^{α-β} T] · 1
    '''
    T_ao = mol.intor_symmetric('int1e_kin')
    val = -ALPHA2 / effspin * numpy.einsum('ij,ji->', spindm, T_ao)
    return val * numpy.eye(3)


def _make_dso(mol, spindm, effspin, gauge_origin):
    r'''One-electron diamagnetic spin-orbit (gauge correction) term:

    .. math::
        \Delta g^{\rm DSO}_{kl} = \frac{\alpha^2}{4 S \mu_B} \sum_N Z_N
        \langle P^{\alpha-\beta} |
        \frac{(\mathbf r_O\cdot\mathbf r_N)\delta_{kl} - r_{O,k} r_{N,l}}{r_N^3}
        \rangle

    with r_O measured from the gauge origin and r_N from nucleus N.
    '''
    h11 = 0
    with mol.with_common_origin(gauge_origin):
        for ia in range(mol.natm):
            with mol.with_rinv_origin(mol.atom_coord(ia)):
                h11 = h11 + mol.atom_charge(ia) * mol.intor('int1e_cg_a11part', 9)
    trh11 = h11[0] + h11[4] + h11[8]
    h11[0] -= trh11
    h11[4] -= trh11
    h11[8] -= trh11
    dg = numpy.einsum('xij,ji->x', h11, spindm).reshape(3, 3)
    return dg * (ALPHA2 / 4) / effspin / MUB


def _make_pso(mf, mo_energy, mo_coeff, nocc, hso_ao, h1_ao, effspin,
              cphf=True, max_cycle=50, conv_tol=1e-9, log=None):
    r'''Paramagnetic spin-orbit (SOC/OZ cross) term.

    The first-order orbitals are the response to the orbital-Zeeman field
    B_k (same perturbation for α and β, no spin flip).  All nine elements
    use the same response density:

    .. math::
        \Delta g^{\rm PSO}_{kl} = -\frac{1}{S\mu_B}
        \left(\mathrm{Tr}[D^{\alpha}_{k} h_l] - \mathrm{Tr}[D^{\beta}_{k} h_l]\right)

    For a spin-isotropic (non-relativistic) reference the spin may be
    quantised along any axis l, so no spin-flip excitations enter; the
    tensor is then covariant under rotations of the molecule.

    With ``cphf=True`` the coupled-perturbed equations are solved with the
    Hartree-Fock kernel (exchange only, since the perturbation is
    imaginary); with ``cphf=False`` the kernel is set to zero (uncoupled
    sum over states).
    '''
    from pyscf.scf import ucphf
    ea, eb = mo_energy
    Ca, Cb = mo_coeff
    na, nb = nocc
    mol = mf.mol
    nao = mol.nao
    orboa, orbva = Ca[:, :na], Ca[:, na:]
    orbob, orbvb = Cb[:, :nb], Cb[:, nb:]
    nvira, nvirb = orbva.shape[1], orbvb.shape[1]
    nova, novb = nvira * na, nvirb * nb

    h1a = lib.einsum('pa,xpq,qi->xai', orbva, h1_ao, orboa)
    h1b = lib.einsum('pb,xpq,qj->xbj', orbvb, h1_ao, orbob)

    def _dm1(ua, ub):
        dma = lib.einsum('pa,xai,qi->xpq', orbva, ua, orboa)
        dmb = lib.einsum('pb,xbj,qj->xpq', orbvb, ub, orbob)
        return dma - dma.transpose(0, 2, 1), dmb - dmb.transpose(0, 2, 1)

    def fvind(mo1):
        mo1 = numpy.asarray(mo1).reshape(-1, nova + novb)
        nset = mo1.shape[0]
        dma, dmb = _dm1(mo1[:, :nova].reshape(nset, nvira, na),
                        mo1[:, nova:].reshape(nset, nvirb, nb))
        # Antisymmetric densities: the Coulomb part vanishes, v1 = -K[dm1]
        vk = mf.get_k(mol, numpy.vstack((dma, dmb)), hermi=0)
        vk = numpy.asarray(vk).reshape(2, nset, nao, nao)
        v1a = -lib.einsum('pa,xpq,qi->xai', orbva, vk[0], orboa)
        v1b = -lib.einsum('pb,xpq,qj->xbj', orbvb, vk[1], orbob)
        return numpy.hstack((v1a.reshape(nset, nova), v1b.reshape(nset, novb)))

    if cphf:
        mo_occ = (numpy.arange(len(ea)) < na).astype(float), \
                 (numpy.arange(len(eb)) < nb).astype(float)
        (mo10a, mo10b), _ = ucphf.solve_nos1(
            fvind, (ea, eb), mo_occ, (h1a, h1b), max_cycle=max_cycle,
            tol=conv_tol, verbose=log if log else 0)
    else:
        mo10a = -h1a / (ea[na:, None] - ea[None, :na])
        mo10b = -h1b / (eb[nb:, None] - eb[None, :nb])
    dm10a, dm10b = _dm1(mo10a, mo10b)

    dg_pso = (numpy.einsum('xji,yij->xy', dm10b, hso_ao)
              - numpy.einsum('xji,yij->xy', dm10a, hso_ao))
    return dg_pso / effspin / MUB


def g_tensor(mp, gauge_origin=None, correlated=False, cphf=True,
             somf=False, amfi=True, verbose=None):
    r'''Electronic g-tensor using OBMP2 orbitals and orbital energies.

    Args:
        mp: Converged UOBMP2/UO2BMP2 or ROOBMP2/ROO2BMP2; a converged UHF or
            ROHF object gives the Hartree-Fock limit.
        gauge_origin: (3,) array or None (default: electronic charge center).
        correlated: use MP2-like density for RMC/DSO.
        cphf: solve the coupled-perturbed equations for the PSO response
            (default True): level (B) of :mod:`pycmf.properties.cpobmp2`,
            i.e. the Hartree-Fock exchange kernel with the correlated Fock
            matrices of OBMP2, unrestricted or restricted open shell.  False
            drops the kernel (for an unrestricted reference this is the
            uncoupled sum over states).
        somf: use spin-orbit mean-field approximation for 2e SOC (default False).
            When True, the bare 1e SOC integrals are replaced by the effective
            SOMF operator in the PSO contribution.  Recommended for quantitative
            accuracy.
        amfi: use atomic mean-field integral approximation for 2e SOC integrals
            (default True).  Only relevant when somf=True.  AMFI is much cheaper
            and usually accurate to ~1%.
        verbose: int or None.

    Returns:
        :class:`GTensorResult`
    '''
    mol = mp.mol
    if verbose is None:
        verbose = mp.verbose
    log = logger.new_logger(mp, verbose)

    if mol.spin == 0:
        raise ValueError('g-tensor requires open-shell molecule.')
    if mol.has_ecp():
        raise NotImplementedError('g-tensor with ECPs')

    from pyscf import scf
    from pycmf.properties import cpobmp2
    if isinstance(mp, scf.hf.SCF):
        if correlated:
            raise ValueError('correlated=True needs an OBMP2 object.')
        ref = cpobmp2.Reference.from_scf(mp)
    else:
        ref = cpobmp2.Reference.from_obmp2(mp)
    effspin = mol.spin * .5

    log.info('')
    log.info('******** OBMP2 g-tensor ********')
    log.info('spin S = %.1f, CPHF = %s, SOMF = %s', effspin, cphf, somf)

    if isinstance(mp, scf.hf.SCF):
        dm_a, dm_b = mp.make_rdm1()
    else:
        dm_a, dm_b = mp.make_rdm1(ao_repr=True, correlated=correlated)
    spindm = dm_a - dm_b

    if gauge_origin is None:
        gauge_origin = _charge_center(mol, dm_a + dm_b)
    gauge_origin = numpy.asarray(gauge_origin, dtype=float)
    log.info('gauge origin: [%.6f, %.6f, %.6f]', *gauge_origin)

    if somf:
        hso_ao = get_soc_somf(mol, (dm_a, dm_b), amfi=amfi)
        log.info('SOC operator: SOMF (AMFI=%s)', amfi)
    else:
        hso_ao = get_soc1e(mol)
        log.info('SOC operator: 1-electron Breit-Pauli')
    h1_ao = get_oz1e(mol, gauge_origin)

    dg_rmc = _make_rmc(mol, spindm, effspin)
    log.info('g^RMC = %.1f ppm (iso)', numpy.trace(dg_rmc) / 3 * 1e6)

    dg_dso = _make_dso(mol, spindm, effspin, gauge_origin)
    log.info('g^DSO iso = %.1f ppm', numpy.trace(dg_dso) / 3 * 1e6)

    dm10a, dm10b = cpobmp2.solve(ref, h1_ao, (1., 1.), 'B' if cphf else 'uncoupled',
                                 verbose=log)
    dg_pso = (numpy.einsum('xji,yij->xy', dm10b, hso_ao)
              - numpy.einsum('xji,yij->xy', dm10a, hso_ao)) / effspin / MUB
    log.info('g^PSO iso = %.1f ppm (%s)', numpy.trace(dg_pso) / 3 * 1e6,
             'CPHF' if cphf else 'uncoupled')

    g = GE * numpy.eye(3) + dg_rmc + dg_dso + dg_pso
    result = GTensorResult(g, dg_rmc, dg_dso, dg_pso)

    log.note('')
    log.note('OBMP2 g-tensor results')
    log.note('  g_iso       = %.6f', result.g_iso)
    log.note('  Δg_iso      = %.1f ppm', (result.g_iso - GE) * 1e6)
    log.note('  g_principal = [%.6f, %.6f, %.6f]', *result.g_principal)
    dg_p = (result.g_principal - GE) * 1e6
    log.note('  Δg_princ    = [%.1f, %.1f, %.1f] ppm', *dg_p)
    log.note('')

    return result
