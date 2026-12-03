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
Electronic g-tensor from OBMP2 orbitals and orbital energies.

The g-tensor is computed following the Breit-Pauli second-order theory
of Neese [JCP 115, 11080 (2001); JCP 122, 034107 (2005)]:

.. math::  \mathbf{g} = g_e\,\mathbf{1} + \Delta\mathbf{g}^{\rm RMC}
           + \Delta\mathbf{g}^{\rm DSO} + \Delta\mathbf{g}^{\rm PSO}

Convention follows ORCA (Neese 2005):

* **RMC** (relativistic mass correction): scalar, expectation value.
* **DSO** (diamagnetic spin-orbit / gauge correction): tensor, expectation value.
* **PSO** (paramagnetic spin-orbit / orbital Zeeman): tensor, linear response.

For the PSO, the z-column of the g-tensor (using z-SOC with same-spin
excitations) is computed either via CPHF or uncoupled SOS.  The x,y-columns
(using x,y-SOC with cross-channel spin-flip excitations) always use the
uncoupled SOS approach.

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

    plus the spin-density-dependent SSO/SOO terms.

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

    # SOMF (Neese 2005, Eq 19):
    # h^{2e,SOMF}_l = (α²/4) × [J_tot - 1.5 × K_tot]
    # where J_tot = J_α + J_β contracted with P^{α-β}
    # and K_tot = K_α + K_β contracted with P^{α-β}
    #
    # But the actual SOMF for the effective 1e operator is:
    # For PSO:  the 2e contribution to g^PSO is
    #   g^{PSO,2e}_{kl} = -(α²/4)/(2S) × Tr[(dm10a-dm10b)_k × (J_tot - 1.5 K_tot)_l]
    #
    # We build the effective operator that replaces h^{1e}_l:
    #   h^{SOMF}_l = h^{1e}_l + (α²/4) × [J_tot_l - 1.5 × K_tot_l]
    # where J_tot_l and K_tot_l are from contracting dm0 with 2e SOC integrals.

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
        g : (3, 3) ndarray — full g-tensor.
        g_principal : (3,) ndarray — principal g-values (ascending).
        g_axes : (3, 3) ndarray — principal axes as columns.
        g_iso : float — isotropic g = Tr(g) / 3.
        dg_ppm : (3, 3) ndarray — g-shift in ppm.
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
        gsym = (g_tot + g_tot.T) * .5
        eigvals, eigvecs = numpy.linalg.eigh(gsym)
        self.g_principal = eigvals
        self.g_axes = eigvecs


def _charge_center(mol, dm):
    r_ao = mol.intor_symmetric('int1e_r', comp=3)
    s_ao = mol.intor_symmetric('int1e_ovlp')
    nel = numpy.einsum('ij,ji->', dm, s_ao)
    return numpy.array([numpy.einsum('ij,ji->', dm, r_ao[u])
                        for u in range(3)]) / nel


def get_soc1e(mol):
    r'''One-electron Breit-Pauli SOC integrals.

    Returns h^SOC[s] = (α²/4) <φ| [∇V × p]_s |φ'> (imaginary part,
    real antisymmetric matrix).  Follows the ORCA/Neese convention.
    '''
    try:
        hso = mol.intor_asymmetric('int1e_pnucxp', 3)
    except Exception:
        hso = mol.intor_asymmetric('int1e_prinvxp_sph', 3)
    hso *= ALPHA2 / 4
    return hso


def _make_rmc(mol, spindm, effspin):
    r'''RMC contribution (ORCA convention):
    g^RMC = -(α² g_e / (2S)) Tr[P^{α-β} · T] · I
    '''
    T_ao = mol.intor_symmetric('int1e_kin')
    val = -ALPHA2 * GE / (2 * effspin) * numpy.einsum('ij,ji->', spindm, T_ao)
    return val * numpy.eye(3)


def _make_dso(mol, spindm, effspin, gauge_origin):
    r'''DSO / gauge correction (ORCA convention):
    g^DSO_{μν} = (α² g_e / (4S)) Tr[P^{α-β} · G_{μν}]
    '''
    nao = mol.nao
    dg = numpy.zeros((3, 3))
    try:
        with mol.with_common_orig(gauge_origin):
            gc = mol.intor('int1e_giao_a11part', 9).reshape(3, 3, nao, nao)
        for s in range(3):
            for t in range(3):
                dg[s, t] = (ALPHA2 * GE / (4 * effspin)
                            * numpy.einsum('ij,ji->', spindm, gc[s, t]))
    except Exception:
        pass
    return dg


def _make_pso_uncoupled(mo_energy, mo_coeff, nocc, hso_ao, L_ao, effspin):
    r'''PSO via uncoupled SOS.

    Returns the full 3×3 g^PSO matrix.

    * z-column: from same-spin (ΔM_S=0) excitations with h_z SOC.
    * x,y-columns: from cross-channel (spin-flip) excitations with
      h_x, h_y SOC.

    Convention (ORCA/Neese, doublet S=1/2):
        g^PSO_{μ,z} = g_e [Σ_α L^μ h^z / de_α - Σ_β L^μ h^z / de_β]
        g^PSO_{μ,x} ≈ g_e [Σ_{α→β} L^μ h^x / de_{αβ}
                           -Σ_{β→α} L^μ h^x / de_{βα}]
    '''
    ea, eb = mo_energy
    Ca, Cb = mo_coeff
    na, nb = nocc
    nmo_a, nmo_b = Ca.shape[1], Cb.shape[1]

    # Same-spin MO transforms
    hso_a = lib.einsum('up,xuv,vq->xpq', Ca, hso_ao, Ca)
    hso_b = lib.einsum('up,xuv,vq->xpq', Cb, hso_ao, Cb)
    L_a = lib.einsum('up,xuv,vq->xpq', Ca, L_ao, Ca)
    L_b = lib.einsum('up,xuv,vq->xpq', Cb, L_ao, Cb)

    hso_ov_a = hso_a[:, :na, na:]
    hso_ov_b = hso_b[:, :nb, nb:]
    L_ov_a = L_a[:, :na, na:]
    L_ov_b = L_b[:, :nb, nb:]
    de_a = ea[na:][None, :] - ea[:na][:, None]
    de_b = eb[nb:][None, :] - eb[:nb][:, None]

    dg_pso = numpy.zeros((3, 3))

    # z-COLUMN (same-spin, h_z)
    for mu in range(3):
        sum_a = numpy.sum(L_ov_a[mu] * hso_ov_a[2] / de_a)
        sum_b = numpy.sum(L_ov_b[mu] * hso_ov_b[2] / de_b)
        dg_pso[mu, 2] = GE * (sum_a - sum_b)

    # x,y-COLUMNS (cross-channel, h_x, h_y)
    Ca_occ, Ca_vir = Ca[:, :na], Ca[:, na:]
    Cb_occ, Cb_vir = Cb[:, :nb], Cb[:, nb:]

    hso_ab = lib.einsum('up,xuv,vq->xpq', Ca_occ, hso_ao, Cb_vir)
    L_ba = lib.einsum('up,xuv,vq->xpq', Cb_vir, L_ao, Ca_occ)
    de_ab = eb[nb:][None, :] - ea[:na][:, None]

    hso_ba = lib.einsum('up,xuv,vq->xpq', Cb_occ, hso_ao, Ca_vir)
    L_ab = lib.einsum('up,xuv,vq->xpq', Ca_vir, L_ao, Cb_occ)
    de_ba = ea[na:][None, :] - eb[:nb][:, None]

    for nu in range(2):
        for mu in range(3):
            sum_ab = numpy.sum(L_ba[mu].T * hso_ab[nu] / de_ab)
            sum_ba = numpy.sum(L_ab[mu].T * hso_ba[nu] / de_ba)
            dg_pso[mu, nu] = GE * (sum_ab - sum_ba)

    return dg_pso


def _make_pso_cphf(mf, mo_energy, mo_coeff, nocc, hso_ao, L_ao, effspin,
                   max_cycle=50, conv_tol=1e-9, log=None):
    r'''PSO z-column via CPHF, x,y-columns via cross-channel SOS.'''
    ea, eb = mo_energy
    Ca, Cb = mo_coeff
    na, nb = nocc
    nmo_a, nmo_b = Ca.shape[1], Cb.shape[1]
    nvir_a, nvir_b = nmo_a - na, nmo_b - nb
    nova, novb = nvir_a * na, nvir_b * nb
    mol = mf.mol

    Ca_occ, Ca_vir = Ca[:, :na], Ca[:, na:]
    Cb_occ, Cb_vir = Cb[:, :nb], Cb[:, nb:]

    # OZ perturbation: h1 = (1/2) L in MO basis (vo block)
    h1a = lib.einsum('up,xuv,vq->xpq', Ca_vir, L_ao, Ca_occ) * .5
    h1b = lib.einsum('up,xuv,vq->xpq', Cb_vir, L_ao, Cb_occ) * .5

    # CPHF response function
    def fvind(mo1):
        mo1 = numpy.asarray(mo1).reshape(-1, nova + novb)
        nset = mo1.shape[0]
        u_a = mo1[:, :nova].reshape(nset, nvir_a, na)
        u_b = mo1[:, nova:].reshape(nset, nvir_b, nb)
        dm_a = lib.einsum('xai,pi,qa->xpq', u_a, Ca_occ, Ca_vir)
        dm_b = lib.einsum('xai,pi,qa->xpq', u_b, Cb_occ, Cb_vir)
        dm_a = dm_a - dm_a.transpose(0, 2, 1)
        dm_b = dm_b - dm_b.transpose(0, 2, 1)
        v = numpy.zeros((nset, 2, mol.nao, mol.nao))
        for x in range(nset):
            vj, vk = mf.get_jk(mol, numpy.array([dm_a[x], dm_b[x]]), hermi=0)
            v[x, 0] = vj[0] + vj[1] - vk[0]
            v[x, 1] = vj[0] + vj[1] - vk[1]
        va = lib.einsum('pa,xpq,qi->xai', Ca_vir, v[:, 0], Ca_occ)
        vb = lib.einsum('pa,xpq,qi->xai', Cb_vir, v[:, 1], Cb_occ)
        return numpy.hstack([va.reshape(nset, nova),
                             vb.reshape(nset, novb)])

    from pyscf.scf import ucphf
    mo_occ_a = numpy.zeros(nmo_a); mo_occ_a[:na] = 1
    mo_occ_b = numpy.zeros(nmo_b); mo_occ_b[:nb] = 1
    verb = log if log else 0
    mo10, _ = ucphf.solve_nos1(fvind, (ea, eb), (mo_occ_a, mo_occ_b),
                               (h1a, h1b), max_cycle=max_cycle,
                               tol=conv_tol, verbose=verb)
    mo10a, mo10b = mo10

    # Response density in AO
    dm10a = lib.einsum('xai,pi,qa->xpq', mo10a, Ca_occ, Ca_vir)
    dm10a = dm10a - dm10a.transpose(0, 2, 1)
    dm10b = lib.einsum('xai,pi,qa->xpq', mo10b, Cb_occ, Cb_vir)
    dm10b = dm10b - dm10b.transpose(0, 2, 1)

    # g^PSO_{μν} = -(g_e/(2S)) Tr[(dm10α - dm10β)_μ × h^SOC_ν]
    factor = -GE / (2 * effspin)
    dg_pso = numpy.zeros((3, 3))
    for mu in range(3):
        for nu in range(3):
            tr_a = numpy.einsum('ji,ij->', dm10a[mu], hso_ao[nu])
            tr_b = numpy.einsum('ji,ij->', dm10b[mu], hso_ao[nu])
            dg_pso[mu, nu] = factor * (tr_a - tr_b)

    if log:
        log.info('PSO from CPHF (all):')
        for i in range(3):
            log.info('  row %d: [%.1f, %.1f, %.1f] ppm',
                     i, *(dg_pso[i] * 1e6))

    # For common gauge origin: CPHF z-column is reliable,
    # x,y-columns need cross-channel SOS supplement.
    dg_pso_sos = _make_pso_uncoupled(mo_energy, mo_coeff, nocc,
                                     hso_ao, L_ao, effspin)
    for nu in range(2):
        dg_pso[:, nu] = dg_pso_sos[:, nu]

    if log:
        log.info('PSO final (CPHF z-col + SOS x,y-col):')
        for i in range(3):
            log.info('  row %d: [%.1f, %.1f, %.1f] ppm',
                     i, *(dg_pso[i] * 1e6))

    return dg_pso


def g_tensor(mp, gauge_origin=None, correlated=False, cphf=True,
             somf=False, amfi=True, verbose=None):
    r'''Electronic g-tensor using OBMP2 orbitals and orbital energies.

    Args:
        mp: Converged OBMP2 or O2BMP2 (unrestricted reference).
        gauge_origin: (3,) array or None (default: electronic charge center).
        correlated: use MP2-like density for RMC/DSO.
        cphf: use coupled-perturbed HF for the z-column of PSO.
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

    mo_energy, mo_coeff, nocc = mp._channels()
    if len(nocc) != 2:
        raise ValueError('g-tensor requires unrestricted (UHF) reference.')

    na, nb = nocc
    Ca, Cb = mo_coeff
    ea, eb = mo_energy
    nao = mol.nao
    effspin = mol.spin * .5

    log.info('')
    log.info('******** OBMP2 g-tensor ********')
    log.info('spin S = %.1f, CPHF = %s, SOMF = %s', effspin, cphf, somf)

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
    with mol.with_common_orig(gauge_origin):
        L_ao = mol.intor_asymmetric('int1e_cg_irxp_sph', 3)

    dg_rmc = _make_rmc(mol, spindm, effspin)
    log.info('g^RMC = %.1f ppm (iso)', numpy.trace(dg_rmc) / 3 * 1e6)

    dg_dso = _make_dso(mol, spindm, effspin, gauge_origin)
    log.info('g^DSO iso = %.1f ppm', numpy.trace(dg_dso) / 3 * 1e6)

    if cphf:
        dg_pso = _make_pso_cphf(mp._scf, (ea, eb), (Ca, Cb), (na, nb),
                                hso_ao, L_ao, effspin, log=log)
    else:
        dg_pso = _make_pso_uncoupled((ea, eb), (Ca, Cb), (na, nb),
                                     hso_ao, L_ao, effspin)
        log.info('PSO (uncoupled) iso = %.1f ppm',
                 numpy.trace(dg_pso) / 3 * 1e6)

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
