'''eOBDF with extended-Koopmans (EKT) hole and particle energies of the active orbitals.

The quasi-free ensemble Fock operator f gives an active orbital a single energy f_tt, half way between its
ionisation and attachment energies when n_t ~ 1/2.  The energies of the (N-1) and (N+1) states a_t Psi and
a+_t Psi of the active state Psi (here the CASCI state, as gamma) are
    e_h(t) = F_tt / D_tt,        e_p(t) = (f[D]_tt - F_tt) / (1 - D_tt),
with the generalised Fock matrix F_xy = sum_r f[D]_xr D_ry + 1/2 sum v_xqrs lambda_yqrs (= <a+_y [a_x, H]>),
f[D] the Fock matrix of the actual 1-RDM D and lambda the 2-cumulant of Psi; the second form uses
<{a_t, [H, a+_t]}> = f[D]_tt and that Psi is an eigenstate of the active Hamiltonian.  Both reduce to f_tt
for a quasi-free state; for a high-spin determinant they are the alpha and beta orbital energies of the
singly occupied orbitals; for a singlet-coupled pair they carry the on-site repulsion (Dyall/NEVPT-type
denominators).  Spin-summed (spin-adapted) values are used for both spin orbitals of a spatial orbital.

Consistency: the amplitudes solve [H0', A] = -V_ext with the shifted zeroth-order energies, so the
second-order term 1/2 [[F0, A], A] is replaced by 1/2 [F0'A, A] with F0'A = [H0', A], built directly
from the denominators (otherwise the Hylleraas form is stationary at the unshifted amplitudes and the shift
has almost no effect, as for obdf3.shifted_amplitudes).  At third order (build3 below), the perturbation
is H - H0': [V', A1] = [H, A1] - F0'A1.
'''
import numpy

import oo_full
import oodf
from ncomm import add, bare, comm, comm_proj, einsum, normal_order
from obdf2 import block_diag_part, semicanonical
from obdf3 import _excitation_part, bare3, comm3


def spaces(df):
    '''blocks (spin orbitals), hole and particle indices as obdf3.build_exact'''
    fz = getattr(df, 'frozen_idx', None)
    if fz is None:
        fz = numpy.arange(getattr(df, 'frozen', 0))
    corr_core = df.core[~numpy.isin(df.core % df.nmo, fz)]
    hole = numpy.concatenate([corr_core, df.act])
    part = numpy.concatenate([df.act, df.vir])
    nmo = df.nmo
    blocks = [df.core, df.act, df.vir]
    blocks = [b[b < nmo] for b in blocks] + [b[b >= nmo] for b in blocks]
    return [b for b in blocks if len(b)], hole, part


def casci_state(df, asp, nact, ts):
    '''CASCI vector of the bare active Hamiltonian on the current orbitals, its 1-RDM and 2-cumulant.'''
    n = df.occupations(nact)
    H = normal_order(df.enuc, df.h, df.v, n)
    act = df.act
    cb = bare(H[0], H[1][numpy.ix_(act, act)], H[2][numpy.ix_(act, act, act, act)], n[act])
    e, vec, _ = asp.solve(*cb, None, target_s=ts)
    g, d2 = oo_full.rdms(asp, vec)
    return e, vec, g, oo_full.cumulant(g, d2)


def ekt_energies(df, nact, g, lam):
    '''EKT hole / particle energies (spatial active orbitals) and the ensemble f_tt.'''
    n = df.occupations(nact)
    H = normal_order(df.enuc, df.h, df.v, n)
    act = df.act
    na = len(act) // 2
    vb = H[2][numpy.ix_(act, act, act, act)]
    fd = H[1][numpy.ix_(act, act)] + einsum('xqrs,qs->xr', vb, g - numpy.diag(n[act]))
    F = fd.dot(g) + .5 * einsum('xqrs,yqrs->xy', vb, lam)
    Fd, fdd, Dd = numpy.diag(F), numpy.diag(fd), numpy.diag(g)
    Fs, fs, Ds = Fd[:na] + Fd[na:], fdd[:na] + fdd[na:], Dd[:na] + Dd[na:]
    eh = Fs / Ds
    ep = (fs - Fs) / (2 - Ds)
    return eh, ep, numpy.diag(H[1])[act[:na]], Ds


def amplitudes(df, H, n, dh, dp, s, singles=True, x=None, sp=None):
    '''First-order amplitudes (x=None) or those of an excitation operator x = (x1, x2) with active hole
    energies f_tt + dh and particle energies f_tt + dp (spatial arrays; dh = dp = 0: obdf2.amplitudes).
    Returns A, F0'A = [H0', A] and F0.  sp: (blocks, hole, part), default spaces(df).'''
    f = H[1]
    act = df.act
    blocks, hole, part = spaces(df) if sp is None else sp
    M = f.shape[0]
    Sh, Sp = numpy.zeros_like(f), numpy.zeros_like(f)
    Sh[act, act] = numpy.tile(dh, 2)
    Sp[act, act] = numpy.tile(dp, 2)
    Uh, eh = semicanonical(f + Sh, blocks)
    Up, ep = semicanonical(f + Sp, blocks)
    ish, isp, isa = (numpy.zeros(M, bool) for _ in range(3))
    ish[hole], isp[part], isa[act] = True, True, True

    def reg(d):
        return -numpy.expm1(-s * d * d)

    v1, v2 = (f, df.v) if x is None else x
    vm = einsum('pqrs,pP,qQ,rR,sS->PQRS', v2, Up, Up, Uh, Uh)
    Dn = eh[None, None, :, None] + eh[None, None, None, :] - ep[:, None, None, None] - ep[None, :, None, None]
    mask = (isp[:, None, None, None] & isp[None, :, None, None]
            & ish[None, None, :, None] & ish[None, None, None, :])
    mask &= ~(isa[:, None, None, None] & isa[None, :, None, None] & isa[None, None, :, None]
              & isa[None, None, None, :])
    mask &= abs(Dn) > 1e-12
    r2 = numpy.where(mask, vm * reg(Dn), 0.)
    with numpy.errstate(divide='ignore', invalid='ignore'):
        t2 = numpy.where(mask, r2 / Dn, 0.)
    back = 'abij,Aa,Bb,Ii,Jj->ABIJ'
    t2, r2 = einsum(back, t2, Up, Up, Uh, Uh), einsum(back, r2, Up, Up, Uh, Uh)
    x2, fa2 = t2 - t2.transpose(2, 3, 0, 1), -(r2 + r2.transpose(2, 3, 0, 1))
    x1, fa1 = numpy.zeros((M, M)), numpy.zeros((M, M))
    if singles:
        fm = Up.T.dot(v1).dot(Uh)
        d1 = eh[None, :] - ep[:, None]
        m1 = isp[:, None] & ish[None, :] & ~(isa[:, None] & isa[None, :]) & (abs(d1) > 1e-12)
        r1 = numpy.where(m1, fm * reg(d1), 0.)
        with numpy.errstate(divide='ignore', invalid='ignore'):
            t1 = numpy.where(m1, r1 / d1, 0.)
        t1, r1 = Up.dot(t1).dot(Uh.T), Up.dot(r1).dot(Uh.T)
        x1, fa1 = t1 - t1.T, -(r1 + r1.T)
    A = (0., x1, x2)
    # the remaining (one-body) part of [F0, A] in the ensemble: sum_ab F0_ab A_biaj (n_a - n_b)
    F0 = (0., block_diag_part(f, blocks), None)
    fc = comm(F0, A, n)
    fa = (fc[0], fc[1] - (F0[1].dot(x1) - x1.dot(F0[1])) + fa1, fa2)
    return A, fa, F0


def shifts(df, nact, g, lam, kind='ekt', eps=.25):
    '''(dh, dp) for kind 'ekt' (cumulant of Psi), 'ipea' (consistent CASPT2-type, eps), 'none'.'''
    eh, ep, f0, Ds = ekt_energies(df, nact, g, lam)
    if kind == 'ekt':
        return eh - f0, ep - f0
    if kind == 'ipea':
        return -.5 * eps * (2 - Ds), .5 * eps * Ds
    z = numpy.zeros_like(f0)
    return z, z


def heff2(df, nact, s, dh, dp, singles=True):
    '''eOBDF2 active Hamiltonian (bare c, h, v) with the shifted zeroth order.'''
    n = df.occupations(nact)
    H = normal_order(df.enuc, df.h, df.v, n)
    A, fa, _ = amplitudes(df, H, n, dh, dp, s, singles)
    act = df.act
    c1, c2 = comm_proj(H, A, n, act), comm_proj(fa, A, n, act)
    ix1, ix2 = numpy.ix_(act, act), numpy.ix_(act, act, act, act)
    return bare(H[0] + c1[0] + .5 * c2[0], H[1][ix1] + c1[1] + .5 * c2[1], H[2][ix2] + c1[2] + .5 * c2[2],
                n[act])


def heff3(df, nact, s, dh, dp, singles1=True, singles2=True):
    '''eOBDF3 (as oodf.build3 with keep3, no cumulant options) with the shifted zeroth order.
    Returns (c, h, v) without the three-body part and its bare pieces (dc, dh, dv, w3).'''
    n = df.occupations(nact)
    H = normal_order(df.enuc, df.h, df.v, n)
    sp = oodf.spaces(df)                       # frozen core a separate block, as oodf.build3
    _, hole, part = sp
    M = H[1].shape[0]
    act = df.act
    A1, fa1, F0 = amplitudes(df, H, n, dh, dp, s, singles1, sp=sp)
    X = add(comm(H, A1, n), fa1, comm(fa1, A1, n), coef=[1., -1., .5])     # [H - H0', A1] + 1/2 [H0'A1, A1]
    x1, x2 = _excitation_part(X, hole, part, act, M)
    A2, fa2, _ = amplitudes(df, H, n, dh, dp, s, singles2, x=(x1, x2), sp=sp)
    A, fa = add(A1, A2), add(fa1, fa2)
    ha = comm(H, A, n)
    p2 = comm_proj(ha, A, n, act)
    ffa = comm(fa, A, n)
    p3 = comm_proj(ffa, A, n, act)
    ix1, ix2 = numpy.ix_(act, act), numpy.ix_(act, act, act, act)
    e0 = H[0] + ha[0] + .5 * p2[0] + p3[0] / 6.
    f1 = H[1][ix1] + ha[1][ix1] + .5 * p2[1] + p3[1] / 6.
    v2 = H[2][ix2] + ha[2][ix2] + .5 * p2[2] + p3[2] / 6.
    na = n[act]
    w3 = comm3(H, A, act) + .5 * comm3(ha, A, act) + comm3(ffa, A, act) / 6.
    return bare(e0, f1, v2, na), bare3(w3, na) + (w3,)
