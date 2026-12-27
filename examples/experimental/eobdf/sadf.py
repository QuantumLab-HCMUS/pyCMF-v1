'''
Spin-adapted, block-sparse, density-fitted eOBDF3 (gamma only).  Same algebra as
oodf.build3(df, n, s, singles1=, singles2=) with keep3=False, lam=None, wact=1:
    Hbar = H + [H,A] + 1/2[[H,A],A] + 1/6[[[F0,A],A],A],   A = A1 + A2,
two-body (IMSRG(2)) truncation, quasi-free (ensemble) normal order, active part returned.
  * spatial orbitals: every operator is spin free; a two-body part is stored as its alpha-beta
    block g[p,q,r,s] (coefficient of p+_a q+_b s_b r_a); the same-spin block is g - g^(pqsr).
  * blocks labelled by orbital space: c (core, n = 1), a (active, natural occupations), v
    (virtual, n = 0).  The amplitudes have only hole -> particle blocks, and every
    intermediate is computed only in the blocks that the active projection uses (dry run).
  * integrals of the blocks: density fitting (auxbasis) or exact (AO integrals held once in
    memory when they fit, else ao2mo per block; no N^4 MO array).  Blocks above block_mb
    ((vv|vv)) are never stored but contracted in slices.  Frozen core: in the ensemble Fock
    operator and the constant only.
    DF error (flow/test_sadf_df2.log, CAS(6,6)): RI of the same cardinal number 0.1-0.4 mEh, not
    cancelling along a PES (0.1-0.3); one cardinal number higher (cc-pvdz -> cc-pvtz-ri) <= 0.1
    absolute and relative, at no extra cost.  autoaux is no better than same-cardinal RI.
    c, h1, eri = build3(mol, C, ncore, ncas, nact, s=1., frozen=(), auxbasis=None)
C ordered [core | active | virtual], active columns = natural orbitals with occupations nact.
Returns the bare active Hamiltonian (spatial h1, chemists' eri).  eri lacks the
(pr|qs) = (rp|qs) symmetry: use fci.direct_nosym or block2, not direct_spin0/1.
Protocol driver (gamma from a bare CASCI, from OBMP2, or given; optional self-consistent gamma;
FCI or DMRG; any 2S):
    r = kernel(mf, ncas, nelecas, gamma='obmp2', sc=True, solver='fci')
'''
import itertools

import numpy
from pyscf import ao2mo, lib, scf
from pyscf import df as pdf

LABELS = 'cav'


class Op:
    '''c + one-body blocks o1 + two-body (alpha-beta) blocks o2 (or None).'''

    def __init__(self, c, o1, o2=None):
        self.c, self.o1, self.o2 = c, o1, o2


class Recorder:
    '''Stands for an operator in a dry run: every block is present, the used ones are recorded.'''

    def __init__(self):
        self.rec = set()


class ERI:
    '''Lazy alpha-beta blocks g[x,y,z,w] = (xz|yw) of the bare two-electron operator.
    Exact blocks come from the AO integrals held in memory once (s8) when they fit in max_mb,
    otherwise from ao2mo.general per block; DF blocks from B[xz].B[yw].  A block of more than
    block_mb (in practice (vv|vv)) is never stored: Engine.ctr contracts it in slices (chunk).'''

    PERM = ((1, 0, 3, 2), (2, 3, 0, 1), (2, 1, 0, 3), (0, 3, 2, 1))

    def __init__(self, mol, Cs, with_df=None, exact='', max_mb=2000, block_mb=500):
        '''exact: orbital spaces whose blocks stay exact under DF (e.g. 'ca': no virtual index).'''
        self.mol, self.Cs, self.cache, self.exact = mol, Cs, {}, set(exact)
        self.block_mb = block_mb
        self.B = None if with_df is None else df_mo(with_df, Cs)
        self.eri_ao = None
        if (self.B is None or self.exact) and mol.nao ** 4 / 8 * 8e-6 < max_mb:
            self.eri_ao = mol.intor('int2e', aosym='s8')

    def __contains__(self, lab):
        return True

    def size_mb(self, lab):
        return numpy.prod([self.Cs[k].shape[1] for k in lab]) * 8e-6

    def lazy(self, lab):
        '''True for a block that is contracted in slices instead of being stored.'''
        return lab not in self.cache and self.size_mb(lab) > self.block_mb

    def _gen(self, lab, axis=None, p0=0, p1=None):
        '''g[x,y,z,w], optionally restricted to p0:p1 along one axis.'''
        Cs = [self.Cs[k] for k in lab]
        if axis is not None:
            Cs[axis] = Cs[axis][:, p0:p1]
        Cx, Cy, Cz, Cw = Cs
        nx, ny, nz, nw = (c.shape[1] for c in Cs)
        if self.B is None or set(lab) <= self.exact:
            if self.eri_ao is not None:
                g = ao2mo.incore.general(self.eri_ao, (Cx, Cz, Cy, Cw), compact=False)
            else:
                g = ao2mo.general(self.mol, (Cx, Cz, Cy, Cw), compact=False)
        else:
            x, y, z, w = lab
            sl = [slice(None)] * 4
            if axis is not None:
                sl[axis] = slice(p0, p1)
            bxz = self.B[x + z][:, sl[0], sl[2]]
            byw = self.B[y + w][:, sl[1], sl[3]]
            naux = bxz.shape[0]
            g = bxz.reshape(naux, -1).T.dot(byw.reshape(naux, -1))
        return numpy.ascontiguousarray(g.reshape(nx, nz, ny, nw).transpose(0, 2, 1, 3))

    def chunk(self, lab, axis, p0, p1):
        return self._gen(lab, axis, p0, p1)

    def __getitem__(self, lab):
        if lab in self.cache:
            return self.cache[lab]
        for p in self.PERM:                       # g[x,y,z,w] from an equivalent cached block
            src = ''.join(lab[i] for i in p)
            if src in self.cache:
                return self.cache[src].transpose(p)
        g = self._gen(lab)
        self.cache[lab] = g
        return g


def df_mo(with_df, Cs):
    '''3-index DF tensors B[xy] (naux, nx, ny) for every pair of orbital spaces.'''
    labs = [x for x in LABELS if x in Cs and Cs[x].shape[1]]
    pairs = [(x, y) for i, x in enumerate(labs) for y in labs[i:]]
    naux = with_df.get_naoaux()
    B = {x + y: numpy.empty((naux, Cs[x].shape[1], Cs[y].shape[1])) for x, y in pairs}
    p0 = 0
    for cderi in with_df.loop():
        p1 = p0 + cderi.shape[0]
        L = lib.unpack_tril(cderi)
        for x, y in pairs:
            B[x + y][p0:p1] = lib.einsum('Pin,nj->Pij', lib.einsum('Pmn,mi->Pin', L, Cs[x]), Cs[y])
        p0 = p1
    for x, y in pairs:
        if x != y:
            B[y + x] = B[x + y].transpose(0, 2, 1)
    return B


def fold(arr, s, lt, x):
    '''arr[s] * x[lt] (lt a subset of the indices s), by broadcasting.'''
    order = sorted(range(len(lt)), key=lambda k: s.index(lt[k]))
    shape = [arr.shape[i] if ch in lt else 1 for i, ch in enumerate(s)]
    return arr * x.transpose(order).reshape(shape)


class Engine:
    '''Block contractions with occupation weights (per-spin n of each orbital space).'''

    def __init__(self, dims, n):
        self.labs = [x for x in LABELS if dims[x]]
        self.n, self.dry, self._w = n, False, {}

    def weight(self, kind, lab):
        key = (kind, lab)
        if key not in self._w:
            n = self.n
            if kind == 'n':
                w = n[lab[0]]
            elif kind == 'nb':
                w = 1. - n[lab[0]]
            elif kind == 'nn':                    # n_a - n_b
                w = n[lab[0]][:, None] - n[lab[1]][None, :]
            else:                                 # 'lad': 1 - n_a - n_b
                w = 1. - n[lab[0]][:, None] - n[lab[1]][None, :]
            self._w[key] = w if abs(w).max() > 1e-14 else None
        return self._w[key]

    def ctr(self, acc, spec, ops, outs, w=(), coef=1.):
        '''acc[o] += coef * einsum(spec, blocks of ops, weights) for every output block o.'''
        ins, out = spec.split('->')
        ins = ins.split(',')
        inner = sorted(set(''.join(ins)) - set(out))
        for o in outs:
            lab = dict(zip(out, o))
            for combo in itertools.product(self.labs, repeat=len(inner)):
                lab.update(zip(inner, combo))
                keys = [''.join(lab[c] for c in s) for s in ins]
                if not all(k in op for k, op in zip(keys, ops) if not isinstance(op, Recorder)):
                    continue
                ws = [(lt, self.weight(kind, ''.join(lab[c] for c in lt))) for lt, kind in w]
                if any(x is None for _, x in ws):
                    continue
                if self.dry:
                    for k, op in zip(keys, ops):
                        if isinstance(op, Recorder):
                            op.rec.add(k)
                    continue
                lz = next((j for j, (k, op) in enumerate(zip(keys, ops))
                           if isinstance(op, ERI) and op.lazy(k)), None)
                ch = None if lz is None else next((x for x in ins[lz] if x in out), None)
                if ch is None:
                    lz = None
                arrs = [None if j == lz else op[k] for j, (k, op) in enumerate(zip(keys, ops))]
                pend = []                         # weights that only fit the sliced operand
                for lt, x in ws:                  # fold each weight into an operand
                    cand = [j for j, s in enumerate(ins) if set(lt) <= set(s)]
                    i = next((j for j in cand if j != lz), None)
                    if i is None:
                        pend.append((lt, x))
                        continue
                    arrs[i] = fold(arrs[i], ins[i], lt, x)
                if lz is None:
                    r = lib.einsum(spec, *arrs) if out else numpy.einsum(spec, *arrs,
                                                                         optimize=True)
                else:
                    r = self._sliced(spec, ins, out, arrs, ops[lz], keys[lz], lz, ch, pend)
                if o in acc:
                    acc[o] = acc[o] + coef * r
                else:
                    acc[o] = coef * r

    @staticmethod
    def _sliced(spec, ins, out, arrs, eri, key, lz, ch, pend):
        '''einsum with the lazy ERI operand lz generated in slices along its output index ch.'''
        axis = ins[lz].index(ch)
        n = eri.Cs[key[axis]].shape[1]
        step = max(1, int(n * eri.block_mb / max(eri.size_mb(key), 1e-12)))
        parts = []
        for p0 in range(0, n, step):
            p1 = min(n, p0 + step)
            a = list(arrs)
            a[lz] = eri.chunk(key, axis, p0, p1)
            for lt, x in pend:
                if ch in lt:
                    x = numpy.take(x, numpy.arange(p0, p1), axis=lt.index(ch))
                a[lz] = fold(a[lz], ins[lz], lt, x)
            parts.append(lib.einsum(spec, *a))
        return numpy.concatenate(parts, axis=out.index(ch))


def comm(E, X, Y, out1=(), out2=(), scalar=True):
    '''[X, Y] (spin free, two-body truncated) in the requested one- and two-body blocks.
    Spin-summed form of ncomm.comm.'''
    a0, a1, a2 = {}, {}, {}
    x1, g, y1, h = X.o1, X.o2, Y.o1, Y.o2
    c = E.ctr
    nn = [('ab', 'nn')]
    if scalar:
        c(a0, 'ab,ba->', [x1, y1], [''], nn, 2.)
        if g is not None and h is not None:
            w4 = [('a', 'n'), ('b', 'n'), ('c', 'nb'), ('d', 'nb')]
            c(a0, 'abcd,cdab->', [g, h], [''], w4, 2.)
            c(a0, 'abdc,cdab->', [g, h], [''], w4, -1.)
            c(a0, 'abcd,cdab->', [h, g], [''], w4, -2.)
            c(a0, 'abdc,cdab->', [h, g], [''], w4, 1.)
    if out1:
        c(a1, 'ia,aj->ij', [x1, y1], out1)
        c(a1, 'ia,aj->ij', [y1, x1], out1, coef=-1.)
        if h is not None:
            c(a1, 'ab,biaj->ij', [x1, h], out1, nn, 2.)
            c(a1, 'ab,bija->ij', [x1, h], out1, nn, -1.)
        if g is not None:
            c(a1, 'ab,biaj->ij', [y1, g], out1, nn, -2.)
            c(a1, 'ab,bija->ij', [y1, g], out1, nn, 1.)
        if g is not None and h is not None:
            for wa, wc in (('n', 'nb'), ('nb', 'n')):
                W = [('a', wa), ('b', wa), ('c', wc)]
                c(a1, 'ciab,abcj->ij', [g, h], out1, W, 2.)
                c(a1, 'ciab,abjc->ij', [g, h], out1, W, -1.)
                c(a1, 'ciab,abcj->ij', [h, g], out1, W, -2.)
                c(a1, 'ciab,abjc->ij', [h, g], out1, W, 1.)
    if out2:
        for p1, q2, sg in ((x1, h, 1.), (y1, g, -1.)):
            if q2 is None:
                continue
            c(a2, 'ia,ajkl->ijkl', [p1, q2], out2, coef=sg)
            c(a2, 'ja,iakl->ijkl', [p1, q2], out2, coef=sg)
            c(a2, 'ijal,ak->ijkl', [q2, p1], out2, coef=-sg)
            c(a2, 'ijka,al->ijkl', [q2, p1], out2, coef=-sg)
        if g is not None and h is not None:
            lad = [('ab', 'lad')]
            c(a2, 'ijab,abkl->ijkl', [g, h], out2, lad, 1.)
            c(a2, 'ijab,abkl->ijkl', [h, g], out2, lad, -1.)
            for spec, cf in (('bjal,aibk->ijkl', -2.), ('bjal,aikb->ijkl', 1.),
                             ('bjla,aibk->ijkl', 1.), ('bila,ajkb->ijkl', 1.),
                             ('bjka,ailb->ijkl', 1.), ('biak,ajbl->ijkl', -2.),
                             ('bika,ajbl->ijkl', 1.), ('biak,ajlb->ijkl', 1.)):
                c(a2, spec, [g, h], out2, nn, cf)
    return Op(a0.get('', 0.), a1, a2)


def needs(E, Y, out1, out2, scalar=True):
    '''Blocks of X used by comm(X, Y) for the requested output blocks.'''
    X = Op(0., Recorder(), Recorder())
    E.dry = True
    try:
        comm(E, X, Y, out1, out2, scalar)
    finally:
        E.dry = False
    return sorted(X.o1.rec), sorted(X.o2.rec)


def addop(*ops, coef=None):
    coef = coef or [1.] * len(ops)

    def merge(ds):
        out = {}
        for k, d in zip(coef, ds):
            for lab, x in (d or {}).items():
                out[lab] = out[lab] + k * x if lab in out else k * x
        return out
    return Op(sum(k * o.c for k, o in zip(coef, ops)), merge([o.o1 for o in ops]),
              merge([o.o2 for o in ops]))


def t_blocks(labs):
    '''Hole -> particle blocks (particle a, v; hole c, a), all-active excluded.'''
    P = [x for x in 'av' if x in labs]
    H = [x for x in 'ca' if x in labs]
    t1 = [p + q for p in P for q in H if p + q != 'aa']
    t2 = [a + b + i + j for a in P for b in P for i in H for j in H if a + b + i + j != 'aaaa']
    return t1, t2


def rot(x, lab, U):
    '''x'[..P..] = sum_p x[..p..] U[p, P] on the active axes of block x.'''
    for ax, l in enumerate(lab):
        if l == 'a':
            x = numpy.moveaxis(numpy.tensordot(x, U, axes=([ax], [0])), -1, ax)
    return x


def amplitudes(N1, N2, eps, Ua, s, t1, t2):
    '''Regularised first-order-type A from the numerators N1[ai], N2[abij] (natural-orbital
    basis); denominators in the semicanonical basis (active block rotated by Ua).'''
    def reg(d):
        return numpy.ones_like(d) if s is None else -numpy.expm1(-s * d * d)

    def div(num, D):
        with numpy.errstate(divide='ignore', invalid='ignore'):
            return numpy.where(abs(D) > 1e-12, num * reg(D) / D, 0.)
    A1, A2 = {}, {}
    for lab in t1 if N1 is not None else ():
        if lab in N1:
            a, i = lab
            x = rot(div(rot(N1[lab], lab, Ua), eps[i][None, :] - eps[a][:, None]), lab, Ua.T)
            A1[lab], A1[i + a] = x, -x.T
    for lab in t2:
        if lab in N2:
            a, b, i, j = lab
            D = (eps[i][None, None, :, None] + eps[j][None, None, None, :]
                 - eps[a][:, None, None, None] - eps[b][None, :, None, None])
            x = rot(div(rot(N2[lab], lab, Ua), D), lab, Ua.T)
            A2[lab], A2[i + j + a + b] = x, -x.transpose(2, 3, 0, 1)
    return Op(0., A1, A2)


def build3(mol, C, ncore, ncas, nact, s=1., singles1=True, singles2=True, frozen=(),
           auxbasis=None, df_jk=False, exact_occ=False, block_mb=500):
    '''auxbasis: DF basis of the integral blocks (None: exact); df_jk: also the ensemble Fock
    operator from DF (default: exact direct J/K, cheap, and free of the RI-basis error);
    exact_occ: blocks without a virtual index (bare (aa|aa) included) stay exact under DF;
    block_mb: integral blocks larger than this ((vv|vv)) are contracted in slices, never stored.'''
    nmo = C.shape[1]
    nact = numpy.asarray(nact, float)
    fz = set(int(p) for p in frozen)
    assert all(p < ncore for p in fz)
    idx = {'c': [p for p in range(ncore) if p not in fz], 'a': list(range(ncore, ncore + ncas)),
           'v': list(range(ncore + ncas, nmo))}
    # ensemble density, Fock operator and constant (frozen core included)
    Ca = C[:, idx['a']]
    D = 2 * C[:, :ncore].dot(C[:, :ncore].T) + (Ca * nact).dot(Ca.T)
    hcore = scf.hf.get_hcore(mol)
    with_df = None if auxbasis is None else pdf.DF(mol, auxbasis=auxbasis).build()
    if df_jk and with_df is not None:
        vj, vk = with_df.get_jk(D, hermi=1)
    else:
        vj, vk = scf.hf.get_jk(mol, D, hermi=1)
    fao = hcore + vj - .5 * vk
    e00 = mol.energy_nuc() + .5 * numpy.einsum('ij,ji->', D, hcore + fao)
    Cs = {}
    for lab in LABELS:                            # core and virtual: semicanonical
        Cx = C[:, idx[lab]]
        if lab != 'a' and Cx.shape[1]:
            Cx = Cx.dot(numpy.linalg.eigh(Cx.T.dot(fao).dot(Cx))[1])
        Cs[lab] = Cx
    dims = {lab: Cs[lab].shape[1] for lab in LABELS}
    n = {'c': numpy.ones(dims['c']), 'a': nact / 2., 'v': numpy.zeros(dims['v'])}
    E = Engine(dims, n)
    labs = E.labs
    f = {x + y: Cs[x].T.dot(fao).dot(Cs[y]) for x in labs for y in labs}
    ea, Ua = numpy.linalg.eigh(f['aa'])
    eps = {x: numpy.diag(f[x + x]).copy() for x in labs}
    eps['a'] = ea
    v = ERI(mol, Cs, with_df, 'ca' if exact_occ else '', block_mb=block_mb)
    H = Op(e00, f, v)
    F0 = Op(0., {x + x: f[x + x] for x in labs})
    V1 = Op(0., {k: x for k, x in f.items() if k[0] != k[1]}, v)
    t1, t2 = t_blocks(labs)
    A1 = amplitudes(f if singles1 else None, {k: v[k] for k in t2}, eps, Ua, s, t1, t2)
    # second-order amplitudes: excitation part of [V1, A1] + 1/2 [[F0, A1], A1]
    o1 = t1 if singles2 else []
    fa1 = comm(E, F0, A1, *needs(E, A1, o1, t2, False), scalar=False)
    X = addop(comm(E, V1, A1, o1, t2, scalar=False), comm(E, fa1, A1, o1, t2, scalar=False),
              coef=[1., .5])
    A = addop(A1, amplitudes(X.o1 if singles2 else None, X.o2, eps, Ua, s, t1, t2))
    # active part of H + [H, A] + 1/2 [[H, A], A] + 1/6 [[[F0, A], A], A]
    n1, n2 = needs(E, A, ['aa'], ['aaaa'])
    ha = comm(E, H, A, sorted(set(n1) | {'aa'}), sorted(set(n2) | {'aaaa'}))
    p2 = comm(E, ha, A, ['aa'], ['aaaa'])
    fa = comm(E, F0, A, *needs(E, A, n1, n2, False), scalar=False)
    p3 = comm(E, comm(E, fa, A, n1, n2, scalar=False), A, ['aa'], ['aaaa'])
    z1, z2 = numpy.zeros((ncas,) * 2), numpy.zeros((ncas,) * 4)
    e0 = H.c + ha.c + .5 * p2.c + p3.c / 6.
    f1 = f['aa'] + ha.o1.get('aa', z1) + .5 * p2.o1.get('aa', z1) + p3.o1.get('aa', z1) / 6.
    g2 = v['aaaa'] + ha.o2.get('aaaa', z2) + .5 * p2.o2.get('aaaa', z2) \
        + p3.o2.get('aaaa', z2) / 6.
    # bare operator w.r.t. the active occupations
    na = n['a']
    h1 = f1 - 2 * numpy.einsum('prqr,r->pq', g2, na) + numpy.einsum('prrq,r->pq', g2, na)
    c = e0 - 2 * numpy.dot(numpy.diag(h1), na) - numpy.einsum(
        'pqpq,p,q->', 2 * g2 - g2.transpose(0, 1, 3, 2), na, na)
    return c, h1, numpy.ascontiguousarray(g2.transpose(0, 2, 1, 3))


def fci_state(c, h1, eri, ncas, nelec, spin=0, nroots=None, ci0=None, tol=1e-11):
    '''Lowest state with 2S = spin of the active Hamiltonian (general two-body integrals,
    direct_nosym): (E, CI vector, spin-summed 1-RDM).
    Singlets: Davidson in the transposition-symmetric (even S) subspace of the Ms = 0 sector,
    one root (H_eff is spin free, so the subspace is invariant; S^2 is checked at the end).
    Otherwise, or nroots given: nroots lowest states of the sector, first one with the right S.'''
    from pyscf import fci
    from pyscf.fci import spin_op
    ne = ((nelec + spin) // 2, (nelec - spin) // 2)
    ss = .5 * spin * (.5 * spin + 1)
    sym = spin == 0 and nroots is None
    shape = None

    class Solver(fci.direct_nosym.FCISolver):
        def contract_2e(self, eri, fcivec, norb, nelec, link_index=None):
            x = fci.direct_nosym.contract_2e(eri, fcivec, norb, nelec, link_index)
            if sym:
                x = x.reshape(shape)
                x = .5 * (x + x.T)
            return x

    cis = Solver()
    cis.conv_tol, cis.max_cycle = tol, 500
    cis.nroots = 1 if sym else (nroots or 4)
    # pyscf restarts Davidson every 12 vectors, which stalls on the near-degenerate spin ladder
    # of stretched bonds (H6 R = 3 A: singlet-quintet gap 0.5 mEh); keep up to ~400 MB of vectors
    from pyscf.fci import cistring
    ndet = cistring.num_strings(ncas, ne[0]) * cistring.num_strings(ncas, ne[1])
    cis.max_space = max(12 + 2 * cis.nroots, min(60 + 10 * cis.nroots, int(4e8 / (16 * ndet))))
    if sym:
        na = cistring.num_strings(ncas, ne[0])
        shape = (na, na)
        if ci0 is None:                           # lowest closed-shell determinant
            hd = cis.make_hdiag(h1, eri, ncas, ne).reshape(shape)
            ci0 = numpy.zeros(shape)
            k = numpy.argmin(numpy.diag(hd))
            ci0[k, k] = 1.
        else:
            ci0 = numpy.asarray(ci0).reshape(shape)
            ci0 = .5 * (ci0 + ci0.T)
        ci0 = ci0 / numpy.linalg.norm(ci0)
    e, ci = cis.kernel(h1, eri, ncas, ne, ecore=c, ci0=ci0)
    assert numpy.all(cis.converged), 'FCI on H_eff not converged'
    if cis.nroots == 1:
        e, ci = [e], [ci]
    for ek, ck in zip(e, ci):
        if abs(spin_op.spin_square0(ck, ncas, ne)[0] - ss) < 1e-4:
            return ek, ck, fci.direct_spin1.make_rdm1(ck, ncas, ne)
    if sym:                                       # lowest even-S state is not a singlet
        return fci_state(c, h1, eri, ncas, nelec, spin, 6, None, tol)
    raise RuntimeError('no state with 2S = %d among %d roots' % (spin, cis.nroots))


def fci_singlet(c, h1, eri, ncas, nelec, nroots=None):
    '''Lowest singlet of the active Hamiltonian (no permutational symmetry assumed).'''
    return fci_state(c, h1, eri, ncas, nelec, 0, nroots)[:2]


def solve(c, h1, eri, ncas, nelec, spin=0, solver='fci', M=1000, **kw):
    '''Lowest state with 2S = spin: (E, spin-summed 1-RDM).  fci: direct_nosym; dmrg: block2
    SU(2) with general integrals (dmrg_eff.solve; kw e.g. n_threads, reverse, lowmem).'''
    if solver == 'fci':
        e, _, dm = fci_state(c, h1, eri, ncas, nelec, spin)
        return e, dm
    from dmrg_eff import solve as dmrg
    r = dmrg(h1, eri, c, ncas, nelec, numpy.zeros(ncas, int), M=M, spin=spin, **kw)
    return r[0], r[1]


def obmp2_nos(mf, frozen=None, **kw):
    '''Natural orbitals and occupations (0..2, decreasing) of the correlated (unrelaxed) OBMP2
    1-RDM (pyCMF), restricted closed shell.'''
    from pycmf.mol.obmp2 import OBMP2
    from pycmf.properties.rdm import make_rdm1_mo
    mp = OBMP2(mf, frozen=frozen, **kw)
    mp.verbose = 0
    mp.kernel()
    n, U = numpy.linalg.eigh(make_rdm1_mo(mp, correlated=True)[0])
    return mp.mo_coeff.dot(U[:, ::-1]), 2 * n[::-1], mp


def kernel(mf, ncas, nelecas, ncore=None, C=None, gamma='casci', sc=False, beta=.5, diis=True,
           tol=1e-6, maxit=50, spin=0, solver='fci', M=1000, s=1., frozen=(), auxbasis=None,
           log=print, **solver_kw):
    '''eOBDF3 (gamma only) for a closed-shell mean field mf.
    C: orbitals [core | active | virtual]; default RHF canonical (gamma 'casci' or an array) or the
       OBMP2 natural orbitals (gamma 'obmp2').
    gamma: 'casci' (bare active-space solve), 'obmp2' (OBMP2 occupations of the active NOs scaled to
       nelecas: no bare solve), or the active 1-RDM in the basis of C[:, ncore:ncore+ncas].
    sc: iterate gamma <- gamma(H_eff) until max|change| < tol, with DIIS (diis) or damping
       gamma <- (1 - beta) gamma(H_eff) + beta gamma; gamma is kept in the basis of the initial
       active orbitals, which are rotated to the current NOs at every step.
    Returns dict: e_tot, n (active occupations), C (active NOs), c/h1/eri (bare H_eff), history.'''
    mol = mf.mol
    ncore = (mol.nelectron - nelecas) // 2 if ncore is None else ncore
    if isinstance(gamma, str) and gamma == 'obmp2':
        Cno, occ, mp = obmp2_nos(mf, frozen=len(frozen) or None)
        C = Cno if C is None else C
        G = numpy.diag(occ[ncore:ncore + ncas] * nelecas / occ[ncore:ncore + ncas].sum())
        log('OBMP2 %.10f  NO occupations %s' % (mp.e_tot, numpy.round(occ[:ncore + ncas + 2], 4)))
    else:
        C = mf.mo_coeff if C is None else C
        if isinstance(gamma, str):
            from pyscf import mcscf
            cas = mcscf.CASCI(mf, ncas, nelecas)
            h1, ecore = cas.get_h1eff(C)
            g2 = ao2mo.restore(1, cas.get_h2eff(C), ncas)
            eb, G = solve(ecore, h1, g2, ncas, nelecas, spin, solver, M, **solver_kw)
            log('bare CASCI %.10f' % eb)
        else:
            G = numpy.asarray(gamma)
    C = C.copy()
    act = slice(ncore, ncore + ncas)
    C0 = C[:, act].copy()
    adiis = lib.diis.DIIS() if diis else None
    hist = []
    ci = u0 = None
    for it in range(maxit if sc else 1):
        w, u = numpy.linalg.eigh(G)
        w, u = w[::-1], u[:, ::-1]
        C[:, act] = C0.dot(u)                     # NOs of the current gamma
        c, h1, eri = build3(mol, C, ncore, ncas, w, s, frozen=frozen, auxbasis=auxbasis)
        if solver == 'fci' and spin == 0:         # warm start: previous CI vector in the new NOs
            if ci is not None:
                from pyscf.fci import addons
                ci = addons.transform_ci(ci, (nelecas // 2,) * 2, u0.T.dot(u))
            e, ci, D = fci_state(c, h1, eri, ncas, nelecas, ci0=ci)
            u0 = u
        else:
            e, D = solve(c, h1, eri, ncas, nelecas, spin, solver, M, **solver_kw)
        D = u.dot(D).dot(u.T)                     # back to the initial active basis
        err = abs(D - G).max()
        hist.append({'it': it, 'E': float(e), 'dgamma': float(err), 'n': w.tolist()})
        log('eOBDF3 it %2d  E %.10f  max|dgamma| %.2e' % (it, e, err))
        if err < tol:
            break
        G = adiis.update(D, xerr=D - G) if diis else (1 - beta) * D + beta * G
        G = .5 * (G + G.T)
    if sc and err >= tol:
        log('WARNING: gamma not self-consistent after %d iterations' % maxit)
    return {'e_tot': hist[-1]['E'], 'n': w, 'C': C, 'c': c, 'h1': h1, 'eri': eri, 'history': hist}
