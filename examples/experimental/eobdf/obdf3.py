'''
Three-body extension of the prototype (diagnostic, small active spaces).

The second-order CT Hamiltonian H + [H,A] + 1/2[[F0,A],A] is at most
three-body, so its projection on the active space is exact if the three-body
active part is kept.  Here it is built (normal-ordered w.r.t. the quasi-free
ensemble, converted to bare operators) and the active problem is solved by
exact diagonalisation in the S_z = 0 sector with S^2 projection.
'''
import itertools

import numpy

from ncomm import bare, comm, comm_proj, einsum, normal_order
from obdf2 import add, amplitudes, block_diag_part, rotate, semicanonical


def comm3(X, Y, O):
    '''Three-body part of [X2, Y2] with all six indices in O; operator
    (1/36) sum z[ijk,lmn] {i+ j+ k+ n m l}.'''
    x2, y2 = X[2], Y[2]
    ix = numpy.ix_(O, O, O, numpy.arange(x2.shape[0]))
    iy = numpy.ix_(numpy.arange(x2.shape[0]), O, O, O)
    t = einsum('ijla,akmn->ijklmn', x2[ix], y2[iy]) - einsum('ijla,akmn->ijklmn', y2[ix], x2[iy])
    t = t - t.transpose(2, 1, 0, 3, 4, 5) - t.transpose(0, 2, 1, 3, 4, 5)
    t = t - t.transpose(0, 1, 2, 4, 3, 5) - t.transpose(0, 1, 2, 5, 4, 3)
    return t


def bare3(z3, n):
    '''Lower-rank bare corrections of the normal-ordered 3-body operator z3
    (quasi-free, diagonal n): returns dc, dh, dv.'''
    dv = -einsum('ijklmk,k->ijlm', z3, n)
    dh = .5 * einsum('ijkljk,j,k->il', z3, n, n)
    dc = -einsum('ijkijk,i,j,k->', z3, n, n, n) / 6.
    return dc, dh, dv


# ---------------------------------------------------------------------------
# exact active-space diagonalisation with up to three-body operators
def _states(nso, N):
    return [s for s in range(1 << nso) if bin(s).count('1') == N]


def _ann(states_from, index_to, s):
    '''Matrix of a_s from the list states_from to the sector index_to.'''
    m = numpy.zeros((len(index_to), len(states_from)))
    for k, st in enumerate(states_from):
        if st >> s & 1:
            sign = -1. if bin(st & ((1 << s) - 1)).count('1') % 2 else 1.
            m[index_to[st ^ (1 << s)], k] = sign
    return m


class ActiveSpace:
    '''Determinant machinery for ncas spatial orbitals (spin orbitals
    [alpha | beta]) and nelec = (na, nb) electrons.'''

    def __init__(self, ncas, nelec, orbsym=None, wfnsym=0):
        nso = 2 * ncas
        self.nso, self.ncas = nso, ncas
        na, nb = nelec
        N = na + nb
        self.sz = .5 * (na - nb)
        sec = {k: _states(nso, k) for k in range(max(N - 3, 0), N + 1)}
        idx = {k: {st: i for i, st in enumerate(v)} for k, v in sec.items()}
        amask = (1 << ncas) - 1
        self.basis = [st for st in sec[N] if bin(st & amask).count('1') == na]
        if orbsym is not None:
            sym = list(orbsym) * 2

            def irrep(st):
                x = 0
                for p in range(nso):
                    if st >> p & 1:
                        x ^= sym[p]
                return x
            self.basis = [st for st in self.basis if irrep(st) == wfnsym]
        self.a = {}
        for k in range(1, min(3, N) + 1):
            mats = {}
            for tup in itertools.combinations(range(nso), k):
                cur = _ann(self.basis, idx[N - 1], tup[0])
                for j, s in enumerate(tup[1:], 1):
                    cur = _ann(sec[N - j], idx[N - j - 1], s).dot(cur)
                mats[tup] = cur
            self.a[k] = mats
        self._s2 = None

    def _stack(self, k):
        tups = list(self.a[k].keys())
        return numpy.array(tups), numpy.array([self.a[k][t] for t in tups])

    def operator(self, c, h, v, w3=None):
        H = c * numpy.eye(len(self.basis))
        _, D1 = self._stack(1)
        H += einsum('pq,pxi,qxj->ij', h, D1, D1)
        i2, D2 = self._stack(2)
        V = v[i2[:, 0][:, None], i2[:, 1][:, None], i2[:, 0][None, :], i2[:, 1][None, :]]
        H += einsum('PQ,Pxi,Qxj->ij', V, D2, D2)
        if w3 is not None and 3 in self.a:   # the pure 3-body part vanishes for < 3 electrons
            i3, D3 = self._stack(3)
            W = w3[i3[:, 0][:, None], i3[:, 1][:, None], i3[:, 2][:, None],
                   i3[:, 0][None, :], i3[:, 1][None, :], i3[:, 2][None, :]]
            H += einsum('PQ,Pxi,Qxj->ij', W, D3, D3)
        return H

    def s2(self):
        '''S^2 = S-S+ + Sz^2 + Sz in the basis (S+ maps out of the sector).'''
        if self._s2 is None:
            n = self.ncas
            out = {}
            rows, cols, vals = [], [], []
            for k, st in enumerate(self.basis):
                for p in range(n):
                    b, a_ = p + n, p
                    if not (st >> b & 1) or (st >> a_ & 1):
                        continue
                    sg = (-1) ** bin(st & ((1 << b) - 1)).count('1')
                    st1 = st ^ (1 << b)
                    sg *= (-1) ** bin(st1 & ((1 << a_) - 1)).count('1')
                    st2 = st1 | (1 << a_)
                    j = out.setdefault(st2, len(out))
                    rows.append(j)
                    cols.append(k)
                    vals.append(sg)
            Sp = numpy.zeros((max(len(out), 1), len(self.basis)))
            for r, c_, v_ in zip(rows, cols, vals):
                Sp[r, c_] += v_
            self._s2 = Sp.T.dot(Sp) + (self.sz ** 2 + self.sz) * numpy.eye(len(self.basis))
        return self._s2

    def solve(self, c, h, v, w3=None, nroots=4, target_s=None, ref_dm=None):
        '''Lowest root of the target spin, or (ref_dm given) the root among the
        lowest nroots whose spin-free 1-RDM is closest to ref_dm.'''
        if target_s is None:
            target_s = self.sz
        H = self.operator(c, h, v, w3)
        H = .5 * (H + H.T)
        w, u = numpy.linalg.eigh(self.s2())
        P = u[:, abs(w - target_s * (target_s + 1)) < 1e-6]
        e, cv = numpy.linalg.eigh(P.T.dot(H).dot(P))
        _, D1 = self._stack(1)
        n = self.ncas
        best = None
        for k in range(min(nroots, len(e)) if ref_dm is not None else 1):
            vec = P.dot(cv[:, k])
            av = einsum('pxi,i->px', D1, vec)
            g = av.dot(av.T)
            dm1 = g[:n, :n] + g[n:, n:]
            d = 0. if ref_dm is None else abs(dm1 - ref_dm).max()
            if best is None or d < best[0] - 1e-8:
                best = (d, e[k], vec, dm1)
        return best[1], best[2], best[3]


def build_exact(df, nact, s=.5, keep3=True, semi=True, singles=True, ipea=0., wfac=0., wsemi=True,
                cos=1., css=1.):
    '''Active Hamiltonian (bare c, h, v, w3) with the exact three-body part.'''
    n = df.occupations(nact)
    H = normal_order(df.enuc, df.h, df.v, n)
    blocks = [df.core, df.act, df.vir]
    fz = getattr(df, 'frozen_idx', None)
    if fz is None:
        fz = numpy.arange(getattr(df, 'frozen', 0))
    corr_core = df.core[~numpy.isin(df.core % df.nmo, fz)]
    hole = numpy.concatenate([corr_core, df.act])
    part = numpy.concatenate([df.act, df.vir])
    f = H[1]
    nmo = df.nmo
    blocks = [b[b < nmo] for b in blocks] + [b[b >= nmo] for b in blocks]
    blocks = [b for b in blocks if len(b)]
    if ipea == 0.:
        U, eps = semicanonical(f, blocks)
        fs = U.T.dot(f).dot(U)
        vs = einsum('pqrs,pP,qQ,rR,sS->PQRS', df.v, U, U, U, U)
        A = amplitudes(fs, vs, eps, hole, part, df.act, s=s, singles=singles, semi=semi)
        A = rotate(A, U)
    else:
        A = shifted_amplitudes(df, f, n, blocks, hole, part, s, semi, singles, ipea)
    if (cos, css) != (1., 1.):
        # O2BMP2-type spin-component scaling of the doubles: c_ss for pairs of
        # equal spin, c_os for opposite-spin pairs (spin orbitals [alpha | beta])
        sp = (numpy.arange(f.shape[0]) >= nmo).astype(int)
        nb = sp[:, None, None, None] + sp[None, :, None, None] + sp[None, None, :, None] \
            + sp[None, None, None, :]
        A = (A[0], A[1], numpy.where((nb == 0) | (nb == 4), css, cos) * A[2])
    F0 = (0., block_diag_part(f, blocks), None)
    act = df.act
    c1 = comm_proj(H, A, n, act)
    fa = comm(F0, A, n)
    c2 = comm_proj(fa, A, n, act)
    e0 = H[0] + c1[0] + .5 * c2[0]
    f1 = H[1][numpy.ix_(act, act)] + c1[1] + .5 * c2[1]
    v2 = H[2][numpy.ix_(act, act, act, act)] + c1[2] + .5 * c2[2]
    if wfac:
        # W term: wfac * [[V, A], A]  (wfac = 1/2: third-order, MP3-like);
        # wsemi=False builds it from the amplitudes with >= 2 external indices
        AW = A
        if not wsemi:
            AW = _drop_semi(A, act, f.shape[0])
        va = comm((0., 0. * H[1], H[2]), AW, n)
        c3 = comm_proj(va, AW, n, act)
        e0, f1, v2 = e0 + wfac * c3[0], f1 + wfac * c3[1], v2 + wfac * c3[2]
    na = n[act]
    c, h, v = bare(e0, f1, v2, na)
    w3 = None
    if keep3:
        w3 = comm3(H, A, act) + .5 * comm3(fa, A, act)
        dc, dh, dv = bare3(w3, na)
        c, h, v = c + dc, h + dh, v + dv
    return c, h, v, w3


def sym_eigh(g, orbsym):
    '''Eigenvectors of g within each irrep; orbital positions (and irreps) kept.'''
    orbsym = numpy.asarray(orbsym)
    occ = numpy.zeros(len(orbsym))
    U = numpy.zeros_like(g)
    for ir in set(orbsym.tolist()):
        idx = numpy.where(orbsym == ir)[0]
        w, u = numpy.linalg.eigh(g[numpy.ix_(idx, idx)])
        occ[idx] = w[::-1]
        U[numpy.ix_(idx, idx)] = u[:, ::-1]
    return occ, U


def shifted_amplitudes(df, f, n, blocks, hole, part, s, semi, singles, ipea):
    '''Amplitudes with separate hole / particle energies of the active
    orbitals (IPEA-type), in the natural-orbital basis:
        e_h = f - 1/2 eps_t (2 - D_t),   e_p = f + 1/2 eps_t D_t,
    D_t the spatial occupation; eps_t = ipea (a number) or, ipea='U', the
    on-site Coulomb integral (tt|tt) of the natural orbital.'''
    act = df.act
    nmo = df.nmo
    D = 2 * n[act]
    if ipea == 'U':
        eps_t = numpy.array([df.v[p, (p + nmo) % (2 * nmo), p, (p + nmo) % (2 * nmo)]
                             for p in act])
    else:
        eps_t = numpy.full(len(act), float(ipea))
    Sh = numpy.zeros_like(f)
    Sp = numpy.zeros_like(f)
    Sh[act, act] = -.5 * eps_t * (2 - D)
    Sp[act, act] = .5 * eps_t * D
    Uh, eh = semicanonical(f + Sh, blocks)
    Up, ep = semicanonical(f + Sp, blocks)
    M = f.shape[0]
    ish = numpy.zeros(M, bool)
    ish[hole] = True
    isp = numpy.zeros(M, bool)
    isp[part] = True
    isa = numpy.zeros(M, bool)
    isa[act] = True

    def reg(d):
        return -numpy.expm1(-s * d * d)

    vm = einsum('pqrs,pP,qQ,rR,sS->PQRS', df.v, Up, Up, Uh, Uh)
    Dn = (eh[None, None, :, None] + eh[None, None, None, :]
          - ep[:, None, None, None] - ep[None, :, None, None])
    mask = (isp[:, None, None, None] & isp[None, :, None, None]
            & ish[None, None, :, None] & ish[None, None, None, :])
    cnt = (isa[:, None, None, None].astype(int) + isa[None, :, None, None]
           + isa[None, None, :, None] + isa[None, None, None, :])
    mask &= cnt != 4
    if not semi:
        mask &= cnt != 3
    with numpy.errstate(divide='ignore', invalid='ignore'):
        t2 = numpy.where(mask & (abs(Dn) > 1e-12), vm * reg(Dn) / Dn, 0.)
    t2 = einsum('abij,Aa,Bb,Ii,Jj->ABIJ', t2, Up, Up, Uh, Uh)
    x2 = t2 - t2.transpose(2, 3, 0, 1)
    x1 = numpy.zeros((M, M))
    if singles:
        fm = Up.T.dot(f).dot(Uh)
        d1 = eh[None, :] - ep[:, None]
        m1 = isp[:, None] & ish[None, :] & ~(isa[:, None] & isa[None, :])
        with numpy.errstate(divide='ignore', invalid='ignore'):
            t1 = numpy.where(m1 & (abs(d1) > 1e-12), fm * reg(d1) / d1, 0.)
        t1 = Up.dot(t1).dot(Uh.T)
        x1 = t1 - t1.T
    return 0., x1, x2


def _drop_semi(A, act, M):
    '''Remove from A the doubles with exactly three active indices.'''
    isa = numpy.zeros(M, bool)
    isa[act] = True
    cnt = (isa[:, None, None, None].astype(int) + isa[None, :, None, None]
           + isa[None, None, :, None] + isa[None, None, None, :])
    return A[0], A[1], numpy.where(cnt == 3, 0., A[2])


def _excitation_part(X, hole, part, act, M):
    '''Hole->particle blocks of a 1- and 2-body operator (not all-active),
    as the T-type tensors x1[a,i], x2[a,b,i,j].'''
    ish = numpy.zeros(M, bool)
    ish[hole] = True
    isp = numpy.zeros(M, bool)
    isp[part] = True
    isa = numpy.zeros(M, bool)
    isa[act] = True
    m1 = isp[:, None] & ish[None, :] & ~(isa[:, None] & isa[None, :])
    m2 = (isp[:, None, None, None] & isp[None, :, None, None]
          & ish[None, None, :, None] & ish[None, None, None, :])
    m2 &= ~(isa[:, None, None, None] & isa[None, :, None, None]
            & isa[None, None, :, None] & isa[None, None, None, :])
    return numpy.where(m1, X[1], 0.), numpy.where(m2, X[2], 0.)


def build_order3(df, nact, s=.5):
    '''Third-order ensemble downfolding (eDF3): A = A1 + A2, with A2 from the
    second-order amplitude equation, and
        Hbar = H + [H,A] + 1/2 [[H,A],A] + 1/6 [[[F0,A],A],A]
    (intermediates truncated to two-body).  Returns bare (c, h, v) of the
    active space (three-body active part dropped).'''
    n = df.occupations(nact)
    H = normal_order(df.enuc, df.h, df.v, n)
    nfz = getattr(df, 'frozen_idx', None)
    if nfz is None:
        nfz = numpy.arange(getattr(df, 'frozen', 0))
    corr_core = df.core[~numpy.isin(df.core % df.nmo, nfz)]
    hole = numpy.concatenate([corr_core, df.act])
    part = numpy.concatenate([df.act, df.vir])
    f = H[1]
    nmo = df.nmo
    M = f.shape[0]
    blocks = [df.core, df.act, df.vir]
    blocks = [b[b < nmo] for b in blocks] + [b[b >= nmo] for b in blocks]
    blocks = [b for b in blocks if len(b)]
    U, eps = semicanonical(f, blocks)
    fs = U.T.dot(f).dot(U)
    vs = einsum('pqrs,pP,qQ,rR,sS->PQRS', df.v, U, U, U, U)
    A1 = rotate(amplitudes(fs, vs, eps, hole, part, df.act, s=s), U)
    F0 = (0., block_diag_part(f, blocks), None)
    # second-order amplitudes: [F0, A2]_od = -([H - F0, A1] + 1/2 [[F0,A1],A1])_od
    V1 = (0., f - F0[1], H[2])
    fa1 = comm(F0, A1, n)
    X = add(comm(V1, A1, n), comm(fa1, A1, n), coef=[1., .5])
    x1, x2 = _excitation_part(X, hole, part, df.act, M)
    x1s = U.T.dot(x1).dot(U)
    x2s = einsum('pqrs,pP,qQ,rR,sS->PQRS', x2, U, U, U, U)
    A2 = amplitudes(x1s, x2s, eps, hole, part, df.act, s=s)
    A2 = rotate(A2, U)
    A = add(A1, A2)
    act = df.act
    ha = comm(H, A, n)
    hha = comm(ha, A, n)
    fa = comm(F0, A, n)
    ffa = comm(fa, A, n)
    p1 = (ha[0], ha[1][numpy.ix_(act, act)], ha[2][numpy.ix_(act, act, act, act)])
    p2 = (hha[0], hha[1][numpy.ix_(act, act)], hha[2][numpy.ix_(act, act, act, act)])
    p3 = comm_proj(ffa, A, n, act)
    e0 = H[0] + p1[0] + .5 * p2[0] + p3[0] / 6.
    f1 = H[1][numpy.ix_(act, act)] + p1[1] + .5 * p2[1] + p3[1] / 6.
    v2 = H[2][numpy.ix_(act, act, act, act)] + p1[2] + .5 * p2[2] + p3[2] / 6.
    return bare(e0, f1, v2, n[act]) + (None,)
