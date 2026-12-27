"""Sparse-wavefunction kernels for ADAPT-VQE beyond full CI (experimental, 27/12/2026).

A state is a set of determinants with coefficients.  A determinant is one int64 key:
alpha string in bits 0..31, beta string in bits 32..63 (norb <= 31).  Fermion sign
convention: all alpha spin orbitals precede all beta spin orbitals; within a spin,
orbital p precedes p+1.  Every operator (pool generator, Hamiltonian) is applied in
this one convention, so energies are convention independent.

Kernels (numba):
  apply_terms   : sum_t c_t (product of ladder operators)_t |psi>
  expm_apply    : exp(theta A)|psi> by a Taylor series on the sparse vector, truncation
  sigma_target  : (H psi) restricted to a given determinant set (energies)
  sigma_full    : H psi on the whole connected space, heat-bath cut |H_ij c_j| > eps
"""

import numpy as np
import numba as nb
from numba import types
from numba.typed import Dict

SHIFT = 32
LOW = (1 << 31) - 1  # norb <= 31: alpha bits 0..30, beta bits 32..62


@nb.njit(cache=True)
def popcount(x):
    n = 0
    while x:
        x &= x - 1
        n += 1
    return n


@nb.njit(cache=True)
def _apply_one(key, ops, nops):
    """Apply ladder operators ops[nops-1], ..., ops[0] (right to left, as written) to key.
    ops[k] = (orbital, spin, dagger).  Returns (new_key, sign); sign 0 if annihilated."""
    a = key & LOW
    b = key >> SHIFT
    sign = 1
    for k in range(nops - 1, -1, -1):
        p = ops[k, 0]
        s = ops[k, 1]
        dag = ops[k, 2]
        bit = np.int64(1) << p
        if s == 0:
            occ = (a & bit) != 0
            par = popcount(a & (bit - 1))
            if dag:
                if occ:
                    return key, 0
                a |= bit
            else:
                if not occ:
                    return key, 0
                a ^= bit
        else:
            occ = (b & bit) != 0
            par = popcount(a) + popcount(b & (bit - 1))
            if dag:
                if occ:
                    return key, 0
                b |= bit
            else:
                if not occ:
                    return key, 0
                b ^= bit
        if par & 1:
            sign = -sign
    return a | (b << SHIFT), sign


@nb.njit(cache=True)
def apply_terms(keys, coef, t_ops, t_len, t_coef):
    """sum_t t_coef[t] * T_t |psi>, merged.  Returns (keys, coef)."""
    out = Dict.empty(key_type=types.int64, value_type=types.float64)
    for t in range(t_ops.shape[0]):
        ops = t_ops[t]
        n = t_len[t]
        ct = t_coef[t]
        for i in range(keys.shape[0]):
            k2, sg = _apply_one(keys[i], ops, n)
            if sg != 0:
                v = ct * sg * coef[i]
                if k2 in out:
                    out[k2] += v
                else:
                    out[k2] = v
    nk = len(out)
    ok = np.empty(nk, np.int64)
    oc = np.empty(nk, np.float64)
    j = 0
    for k, v in out.items():
        ok[j] = k
        oc[j] = v
        j += 1
    return ok, oc


@nb.njit(cache=True)
def apply_terms_cut(keys, coef, t_ops, t_len, t_coef, cut, max_out):
    """As apply_terms, but contributions |t_coef * c| < cut are skipped (heat-bath-type screening).
    Returns an empty result with overflow flag 1 if more than max_out determinants would be produced."""
    out = Dict.empty(key_type=types.int64, value_type=types.float64)
    amax = 0.0
    for i in range(coef.shape[0]):
        if abs(coef[i]) > amax:
            amax = abs(coef[i])
    for t in range(t_ops.shape[0]):
        ct = t_coef[t]
        if abs(ct) * amax < cut:
            continue
        ops = t_ops[t]
        n = t_len[t]
        for i in range(keys.shape[0]):
            v0 = ct * coef[i]
            if abs(v0) < cut:
                continue
            k2, sg = _apply_one(keys[i], ops, n)
            if sg != 0:
                v = v0 * sg
                if k2 in out:
                    out[k2] += v
                else:
                    out[k2] = v
                    if len(out) > max_out:
                        return np.empty(0, np.int64), np.empty(0, np.float64), 1
    nk = len(out)
    ok = np.empty(nk, np.int64)
    oc = np.empty(nk, np.float64)
    j = 0
    for k, v in out.items():
        ok[j] = k
        oc[j] = v
        j += 1
    return ok, oc, 0


@nb.njit(cache=True)
def expm_apply(keys, coef, t_ops, t_len, t_coef, theta, tol, trunc):
    """exp(theta A)|psi> for the anti-Hermitian A = sum_t t_coef[t] T_t (||A|| ~ 1), by a
    Taylor series on the sparse vector; entries with |c| < trunc are dropped at the end."""
    acc = Dict.empty(key_type=types.int64, value_type=types.float64)
    for i in range(keys.shape[0]):
        acc[keys[i]] = coef[i]
    ck, cc = keys, coef
    for m in range(1, 80):
        ck, cc = apply_terms(ck, cc, t_ops, t_len, t_coef)
        f = theta / m
        mx = 0.0
        for i in range(cc.shape[0]):
            cc[i] *= f
            v = abs(cc[i])
            if v > mx:
                mx = v
            if ck[i] in acc:
                acc[ck[i]] += cc[i]
            else:
                acc[ck[i]] = cc[i]
        if mx < tol or cc.shape[0] == 0:
            break
    n = 0
    for k, v in acc.items():
        if abs(v) >= trunc:
            n += 1
    ok = np.empty(n, np.int64)
    oc = np.empty(n, np.float64)
    j = 0
    for k, v in acc.items():
        if abs(v) >= trunc:
            ok[j] = k
            oc[j] = v
            j += 1
    return ok, oc


@nb.njit(cache=True)
def _occ_list(x, norb):
    out = np.empty(popcount(x), np.int64)
    j = 0
    for p in range(norb):
        if (x >> p) & 1:
            out[j] = p
            j += 1
    return out


@nb.njit(cache=True)
def _vir_list(x, norb):
    out = np.empty(norb - popcount(x), np.int64)
    j = 0
    for p in range(norb):
        if not (x >> p) & 1:
            out[j] = p
            j += 1
    return out


@nb.njit(cache=True)
def _sign_ops(key, ops, n):
    return _apply_one(key, ops, n)


@nb.njit(cache=True)
def _connections(key, cj, h1, eri, norb, sink_keys, sink_vals, cnt, eps):
    """Append (D', H_{D'D} c_j) for the determinant key = D (diagonal included) to the sink
    arrays; contributions with |H c| < eps skipped (eps = 0: exact).  Returns new count."""
    a = key & LOW
    b = key >> SHIFT
    oa = _occ_list(a, norb)
    ob = _occ_list(b, norb)
    va = _vir_list(a, norb)
    vb = _vir_list(b, norb)
    ops = np.zeros((4, 3), np.int64)
    # diagonal
    e = 0.0
    for i in oa:
        e += h1[i, i]
    for i in ob:
        e += h1[i, i]
    for x in range(oa.shape[0]):
        i = oa[x]
        for y in range(oa.shape[0]):
            j = oa[y]
            e += 0.5 * (eri[i, i, j, j] - eri[i, j, j, i])
        for y in range(ob.shape[0]):
            j = ob[y]
            e += eri[i, i, j, j]
    for x in range(ob.shape[0]):
        i = ob[x]
        for y in range(ob.shape[0]):
            j = ob[y]
            e += 0.5 * (eri[i, i, j, j] - eri[i, j, j, i])
    sink_keys[cnt] = key
    sink_vals[cnt] = e * cj
    cnt += 1
    # singles, both spins
    for s in range(2):
        occ = oa if s == 0 else ob
        vir = va if s == 0 else vb
        for i in occ:
            for c in vir:
                v = h1[c, i]
                for k in oa:
                    v += eri[c, i, k, k]
                    if s == 0:
                        v -= eri[c, k, k, i]
                for k in ob:
                    v += eri[c, i, k, k]
                    if s == 1:
                        v -= eri[c, k, k, i]
                if abs(v * cj) < eps or v == 0.0:
                    continue
                ops[0, 0] = c
                ops[0, 1] = s
                ops[0, 2] = 1
                ops[1, 0] = i
                ops[1, 1] = s
                ops[1, 2] = 0
                k2, sg = _apply_one(key, ops, 2)
                sink_keys[cnt] = k2
                sink_vals[cnt] = sg * v * cj
                cnt += 1
    # same-spin doubles
    for s in range(2):
        occ = oa if s == 0 else ob
        vir = va if s == 0 else vb
        no = occ.shape[0]
        nv = vir.shape[0]
        for x in range(no):
            i = occ[x]
            for y in range(x + 1, no):
                j = occ[y]
                for u in range(nv):
                    c = vir[u]
                    for w in range(u + 1, nv):
                        d = vir[w]
                        v = eri[c, i, d, j] - eri[c, j, d, i]
                        if v == 0.0 or abs(v * cj) < eps:
                            continue
                        ops[0, 0] = c
                        ops[0, 1] = s
                        ops[0, 2] = 1
                        ops[1, 0] = d
                        ops[1, 1] = s
                        ops[1, 2] = 1
                        ops[2, 0] = j
                        ops[2, 1] = s
                        ops[2, 2] = 0
                        ops[3, 0] = i
                        ops[3, 1] = s
                        ops[3, 2] = 0
                        k2, sg = _apply_one(key, ops, 4)
                        sink_keys[cnt] = k2
                        sink_vals[cnt] = sg * v * cj
                        cnt += 1
    # opposite-spin doubles
    for i in oa:
        for c in va:
            for j in ob:
                for d in vb:
                    v = eri[c, i, d, j]
                    if v == 0.0 or abs(v * cj) < eps:
                        continue
                    ops[0, 0] = c
                    ops[0, 1] = 0
                    ops[0, 2] = 1
                    ops[1, 0] = d
                    ops[1, 1] = 1
                    ops[1, 2] = 1
                    ops[2, 0] = j
                    ops[2, 1] = 1
                    ops[2, 2] = 0
                    ops[3, 0] = i
                    ops[3, 1] = 0
                    ops[3, 2] = 0
                    k2, sg = _apply_one(key, ops, 4)
                    sink_keys[cnt] = k2
                    sink_vals[cnt] = sg * v * cj
                    cnt += 1
    return cnt


@nb.njit(cache=True)
def _max_conn(norb, na, nb_):
    va, vb = norb - na, norb - nb_
    return (
        1
        + na * va
        + nb_ * vb
        + (na * (na - 1) // 2) * (va * (va - 1) // 2)
        + (nb_ * (nb_ - 1) // 2) * (vb * (vb - 1) // 2)
        + na * va * nb_ * vb
    )


@nb.njit(cache=True)
def sigma_target(keys, coef, tkeys, h1, eri, norb, na, nb_):
    """(H psi)_D for the determinants D in tkeys (exact)."""
    index = Dict.empty(key_type=types.int64, value_type=types.int64)
    for i in range(tkeys.shape[0]):
        index[tkeys[i]] = i
    out = np.zeros(tkeys.shape[0])
    m = _max_conn(norb, na, nb_)
    sk = np.empty(m, np.int64)
    sv = np.empty(m)
    for j in range(keys.shape[0]):
        n = _connections(keys[j], coef[j], h1, eri, norb, sk, sv, 0, 0.0)
        for t in range(n):
            if sk[t] in index:
                out[index[sk[t]]] += sv[t]
    return out


@nb.njit(cache=True)
def sigma_full(keys, coef, h1, eri, norb, na, nb_, eps):
    """H psi on the connected space; contributions |H_ij c_j| < eps dropped (heat-bath)."""
    acc = Dict.empty(key_type=types.int64, value_type=types.float64)
    m = _max_conn(norb, na, nb_)
    sk = np.empty(m, np.int64)
    sv = np.empty(m)
    for j in range(keys.shape[0]):
        n = _connections(keys[j], coef[j], h1, eri, norb, sk, sv, 0, eps)
        for t in range(n):
            if sk[t] in acc:
                acc[sk[t]] += sv[t]
            else:
                acc[sk[t]] = sv[t]
    nk = len(acc)
    ok = np.empty(nk, np.int64)
    oc = np.empty(nk)
    j = 0
    for k, v in acc.items():
        ok[j] = k
        oc[j] = v
        j += 1
    return ok, oc


@nb.njit(cache=True)
def dot_lookup(ak, ac, bk, bc):
    """<a|b> for two sparse vectors."""
    index = Dict.empty(key_type=types.int64, value_type=types.int64)
    for i in range(bk.shape[0]):
        index[bk[i]] = i
    s = 0.0
    for i in range(ak.shape[0]):
        if ak[i] in index:
            s += ac[i] * bc[index[ak[i]]]
    return s


@nb.njit(cache=True)
def sigma_at(tkeys, keys, coef, h1, eri, norb, na, nb_):
    """(H psi)_D for D in tkeys, target driven: sigma_D = sum_{D'} H_{D D'} c_{D'}, enumerating the
    connections of each target D and looking them up in psi.  Cost ~ |tkeys| x connections,
    independent of how many determinants psi connects to outside tkeys (H real symmetric)."""
    index = Dict.empty(key_type=types.int64, value_type=types.int64)
    for i in range(keys.shape[0]):
        index[keys[i]] = i
    out = np.zeros(tkeys.shape[0])
    m = _max_conn(norb, na, nb_)
    sk = np.empty(m, np.int64)
    sv = np.empty(m)
    for t in range(tkeys.shape[0]):
        n = _connections(tkeys[t], 1.0, h1, eri, norb, sk, sv, 0, 0.0)
        s = 0.0
        for u in range(n):
            if sk[u] in index:
                s += sv[u] * coef[index[sk[u]]]
        out[t] = s
    return out


@nb.njit(cache=True)
def diag_energies(keys, h1, eri, norb):
    """H_DD (electronic) for each determinant."""
    out = np.empty(keys.shape[0])
    for t in range(keys.shape[0]):
        a = keys[t] & LOW
        b = keys[t] >> SHIFT
        oa = _occ_list(a, norb)
        ob = _occ_list(b, norb)
        e = 0.0
        for i in oa:
            e += h1[i, i]
        for i in ob:
            e += h1[i, i]
        for x in range(oa.shape[0]):
            i = oa[x]
            for y in range(oa.shape[0]):
                j = oa[y]
                e += 0.5 * (eri[i, i, j, j] - eri[i, j, j, i])
            for y in range(ob.shape[0]):
                e += eri[i, i, ob[y], ob[y]]
        for x in range(ob.shape[0]):
            i = ob[x]
            for y in range(ob.shape[0]):
                j = ob[y]
                e += 0.5 * (eri[i, i, j, j] - eri[i, j, j, i])
        out[t] = e
    return out
