"""AdaSPA (SPA-OO + k ADAPT), HF + k ADAPT, sCC-ref and LUCJ(CCSD) as SQD sample sources, 12 and 16
qubits, and the orbital controls.

    python run_adaspa_large.py SYSTEM R NCAS K_HF K_SPA [spaorb | mp2no | fcino] [noscc] [nogates]
    e.g.  python run_adaspa_large.py N2 1.75 8 32 32      python run_adaspa_large.py H8 2.0 8 32 32 spaorb

SYSTEM is N2 (6 active electrons) or Hn (chain of n hydrogen atoms, n active electrons); K_HF, K_SPA are
the numbers of ADAPT operators from the closed-shell determinant and from the SPA-OO state.

Main run (-> adaspa_large_<key>.json): FCI oracle rows, LUCJ(CCSD), HF + k ADAPT, SPA-OO + k ADAPT
(AdaSPA), sCC-ref. In the SPA-OO branch the pair excitations are part of the ansatz, so ADAPT re-optimises
the pair angles; the circuit is built with the re-optimised angles 2 * theta[:K].

Controls (rows of kind 'HFS': closed-shell determinant + k ADAPT in another orbital basis; K_SPA unused):
  spaorb  SPA-OO orbitals                                        -> adaspa_ctrl_<key>.json
  mp2no   natural orbitals of the unrelaxed MP2 density of the active Hamiltonian, occupied and virtual
          blocks diagonalised separately                         -> adaspa_mp2no_<key>.json
  fcino   natural orbitals of the exact ground state (oracle)    -> adaspa_fcino_<key>.json

The Hamiltonian is H_OBDF of OBMP2/cc-pVDZ in the active space and is kept only in the (K alpha, K beta)
determinant sector (PySCF string order) instead of the full 2^(2 NCAS) qubit space, so 16 qubits fit in
about 1-1.5 GB. Circuit states are 2^(2 NCAS) statevectors of the decomposed circuit (products of Pauli
rotations, not exact exponentials); a determinant (alpha string a, beta string b) is the basis state with
qubit 2p = alpha p, 2p+1 = beta p, and carries the sign (-1)^(sum over alpha orbitals q of the number of
beta orbitals p < q) relative to the PySCF convention (checked against the sparse simulator at start-up).
"HF" labels the closed-shell determinant of the reference orbitals of H_OBDF (OBMP2 natural orbitals,
semicanonical in the active occupied and virtual blocks), not Hartree-Fock orbitals.

SQD: 10 repetitions, N = 1e2 ... 1e5 samples, product space of the sampled alpha/beta strings; M16 =
smallest number of strings (largest marginal weight first) that reaches 1.6 mHa. ADAPT: SparseADAPT, T2
screen 30 %, checkpoints 2, 4, 8, 12, 16, 24, 32. Gate counts: qiskit preset pass manager, optimisation
level 3, basis of pycmf.qcsolver.lucj, 'all' = all-to-all, 'ladder' = coupling map of LUCJ; nogates skips
them.

sCC-ref (scaled coupled-cluster reference): exp(s (T - T^dag))|HF> with the RCCSD amplitudes of the active
Hamiltonian. Rows 'sCC s=1', 'sCC s_ct' (s_ct = arctan(Lambda) / Lambda, Lambda = norm of (T - T^dag)|HF>)
and 'sCC s*' (energy-optimal s, an oracle) are exact exponentials; the circuit rows are one Trotter step
at s_ct over the singlet factors c (tau - tau^dag) sorted by |c|, keeping the largest 10, 20, 40, 70 and
100 % of them. noscc skips this part.
"""

import itertools
import json
import math
import sys
import time
import zlib

import numpy as np
from openfermion import FermionOperator, get_sparse_operator, hermitian_conjugated, jordan_wigner
from pyscf import gto, scf
from pyscf.fci import cistring, direct_spin1, spin_op
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import generate_preset_pass_manager
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import eigsh, expm_multiply

import ffsim
import pycmf
from pycmf.qcsolver import adapt as sv
from pycmf.qcsolver import lucj, spa
from pycmf.qcsolver.mapping import obdf_integrals
from pycmf.qcsolver.sparse_adapt.adapt import SparseADAPT, active_mp2_t2

name, R, ncas = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
K_REF = {'HF': int(sys.argv[4]), 'SPA': int(sys.argv[5])}
OPTS = set(sys.argv[6:])
# orbital control instead of the main run
CTRL = next((o for o in ('spaorb', 'mp2no', 'fcino') if o in OPTS), None)
CHECKPOINTS = (2, 4, 8, 12, 16, 24, 32)
SHOTS, NREP = (100, 1000, 10000, 100000), 10
FRACS = (0.1, 0.2, 0.4, 0.7, 1.0)
t0 = time.time()
T = lambda: time.time() - t0
if name == 'N2':
    mol, nelecas = gto.M(atom=[('N', (0, 0, 0)), ('N', (0, 0, R))], basis='cc-pvdz', verbose=0), 6
else:
    nat = int(name[1:])
    mol, nelecas = gto.M(atom=[('H', (0, 0, R * i)) for i in range(nat)], basis='cc-pvdz', verbose=0), nat
mp = pycmf.OBMP2(scf.RHF(mol).run(conv_tol=1e-11), verbose=0)
mp.max_cycle = 300
mp.kernel()
obdf = spa.obdf_active_space(mp, ncas=ncas, nelecas=nelecas)
h1, h2, ec, nelec = obdf_integrals(obdf)
nelec = (int(nelec[0]), int(nelec[1]))
n, K, N = ncas, nelec[0], 2 * ncas
print('%s R=%.2f OBDF(%de,%do) integrals  [%.0fs]' % (name, R, nelecas, n, T()), flush=True)
m = spa.SPAOO.from_obdf(obdf)
m.verbose = 0
e_spa = m.kernel() - m.e_core
hs1, hs2, theta_spa, perm = np.array(m.h1), np.array(m.h2), np.array(m.theta, float), np.arange(n)
for kk, (i, a) in enumerate(m.pairs):
    if np.sin(theta_spa[kk] / 2) ** 2 > 0.5:
        perm[[i, a]] = perm[[a, i]]
        theta_spa[kk] = np.pi - theta_spa[kk]
        print('  pair (%d, %d): orbital labels exchanged' % (i, a))
hs1, hs2 = hs1[np.ix_(perm, perm)], hs2[np.ix_(perm, perm, perm, perm)]
INTS = {'HF': (np.asarray(h1), np.asarray(h2)), 'SPA': (hs1, hs2)}
print(
    '  SPA-OO done, pairs %s, pair weights %s  [%.0fs]'
    % (m.pairs, np.round(np.sin(theta_spa / 2) ** 2, 3), T()),
    flush=True,
)

# ---- determinant sector
strs = np.asarray(cistring.make_strings(range(n), K))
ns = len(strs)
d = ns * ns
occ = (strs[:, None] >> np.arange(n)) & 1  # (string, orbital)
wa = (occ * (1 << (N - 1 - 2 * np.arange(n)))).sum(1)
wb = (occ * (1 << (N - 2 - 2 * np.arange(n)))).sum(1)
IDX = (wa[:, None] + wb[None, :]).ravel()  # qubit basis index of determinant (ia, ib)
below = np.cumsum(occ, axis=1) - occ  # number of occupied orbitals p < q of each string
SGN = (1 - 2 * ((occ[:, None, :] * below[None, :, :]).sum(2) % 2)).ravel().astype(float)


def dense_h(g1, g2):
    h2e = direct_spin1.absorb_h1e(g1, g2, n, nelec, 0.5)
    Hd = np.empty((d, d))
    e = np.zeros(d)
    for j in range(d):
        e[j] = 1.0
        Hd[:, j] = direct_spin1.contract_2e(h2e, e.reshape(ns, ns), n, nelec).ravel()
        e[j] = 0.0
    assert np.abs(Hd - Hd.T).max() < 1e-9
    return Hd


HS, GS = {}, {}
for b in INTS:
    if b == 'SPA' and CTRL in ('mp2no', 'fcino'):  # natural orbitals replace the SPA-OO orbitals
        g1, g2 = INTS['HF']
        if CTRL == 'mp2no':  # unrelaxed MP2 density, occupied and virtual blocks diagonalised separately
            t2m = active_mp2_t2(g1, g2, K).transpose(0, 2, 1, 3)  # t[i,a,j,b] -> t[i,j,a,b]
            tt = 2 * t2m - t2m.transpose(0, 1, 3, 2)
            doo = 2 * np.eye(K) - 2 * np.einsum('ikab,jkab->ij', t2m, tt)
            dvv = 2 * np.einsum('ijac,ijbc->ab', t2m, tt)
            U = np.zeros((n, n))
            wo, vo = np.linalg.eigh(doo)
            wv, vv = np.linalg.eigh(dvv)
            U[:K, :K], U[K:, K:] = vo[:, ::-1], vv[:, ::-1]
            occn = np.concatenate([wo[::-1], wv[::-1]])
        else:  # natural orbitals of the exact ground state (oracle)
            dm = direct_spin1.make_rdm1(GS['HF'][1].reshape(ns, ns), n, nelec)
            occn, U = np.linalg.eigh(dm)
            occn, U = occn[::-1], U[:, ::-1]
        assert np.abs(U.T @ U - np.eye(n)).max() < 1e-10
        print('  %s occupations %s' % (CTRL, np.round(occn, 3)), flush=True)
        INTS['SPA'] = (U.T @ g1 @ U, np.einsum('pqrs,pi,qj,rk,sl->ijkl', g2, U, U, U, U, optimize=True))
    HS[b] = dense_h(*INTS[b])
    w, v = eigsh(HS[b], k=4, which='SA', tol=1e-11)
    for j in np.argsort(w):
        if spin_op.spin_square(v[:, j].reshape(ns, ns), n, nelec)[0] < 1e-6:
            GS[b] = (float(w[j]), v[:, j])
            break
    assert b in GS, 'no singlet among the lowest states'
e_fci = GS['HF'][0]
assert abs(GS['SPA'][0] - e_fci) < 1e-7
print('  dim %d, strings %d, E_FCI %.8f  [%.0fs]' % (d, ns, e_fci + ec, T()), flush=True)


def sector(v):
    """Qubit statevector -> determinant vector in PySCF order."""
    x = SGN * np.asarray(v)[IDX]
    assert abs(np.vdot(x, x).real - np.vdot(v, v).real) < 1e-8, 'state leaves the particle sector'
    return x


def info(x, b):
    nrm = float(np.vdot(x, x).real)
    e = float(np.real(np.vdot(x, HS[b] @ x)) / nrm)
    return dict(state_err_mHa=1e3 * (e - e_fci), overlap=float(abs(np.vdot(GS[b][1], x)) ** 2 / nrm))


def qvec(circ):
    # decomposed: the state of the circuit itself (product of Pauli rotations),
    # not exact exponentials of the gates
    return Statevector(circ.decompose(reps=3)).reverse_qargs().data  # qubit 0 = most significant bit


def e_sub(b, A):
    A = np.asarray(A)
    sel = (A[:, None] * ns + A[None, :]).ravel()
    sub = HS[b][np.ix_(sel, sel)]
    if len(sel) <= 900:
        return float(np.linalg.eigvalsh(sub)[0])
    return float(eigsh(sub, k=1, which='SA', tol=1e-9)[0][0])


rows = []


def sqd_row(label, b, p, extra=None):
    p = np.asarray(p, float).ravel()
    p = p / p.sum()
    P = p.reshape(ns, ns)
    w = P.sum(1) + P.sum(0)
    order = np.argsort(-w)
    curve = [1e3 * (e_sub(b, order[:M]) - e_fci) for M in range(1, ns + 1)]
    m16 = next((M + 1 for M, e in enumerate(curve) if e < 1.6), None)
    rng = np.random.default_rng([2026, zlib.crc32((label + '|' + b).encode())])
    sh = []
    for Ns in SHOTS:
        r = []
        for _ in range(NREP):
            idx = rng.choice(d, size=Ns, p=p)
            A = np.unique(np.concatenate([idx // ns, idx % ns]))
            r.append((len(A), 1e3 * (e_sub(b, A) - e_fci)))
        sh.append([Ns, float(np.mean([x[0] for x in r])), float(np.mean([x[1] for x in r]))])
    row = dict(source=label, basis=b, support=int((w > 1e-12).sum()), M16=m16, curve=curve, shots=sh)
    row.update(extra or {})
    rows.append(row)
    print(
        '    %-34s %-4s  M16 %s  %s  [%.0fs]'
        % (label, b, m16, ' '.join('%.0f:%.2f' % (x[1], x[2]) for x in sh), T()),
        flush=True,
    )
    return row


def rotation_gate(G, theta):
    q = jordan_wigner(G)
    terms = [(''.join(x for _, x in t), [j for j, _ in t], (1j * c)) for t, c in q.terms.items() if t]
    assert max(abs(np.imag(c)) for _, _, c in terms) < 1e-12
    H = SparsePauliOp.from_sparse_list([(p, qs, np.real(c)) for p, qs, c in terms], num_qubits=N)
    return PauliEvolutionGate(H, time=float(theta)), len(H)


def commuting(G):
    P = SparsePauliOp.from_list(
        [(''.join(dict(t).get(q, 'I') for q in range(N)), 1.0) for t in jordan_wigner(G).terms if t]
    ).paulis
    return all(P[i].commutes(P[j]) for i in range(len(P)) for j in range(i))


def pair_generator(i, a):
    up = FermionOperator(((2 * a, 1), (2 * a + 1, 1), (2 * i + 1, 0), (2 * i, 0)))
    dn = FermionOperator(((2 * i, 1), (2 * i + 1, 1), (2 * a + 1, 0), (2 * a, 0)))
    return up - dn


def hf_circuit():
    c = QuantumCircuit(N)
    c.x(range(2 * K))
    return c


def spa_circuit(signs, theta=None):
    c = QuantumCircuit(N)
    for (i, a), th, sg in zip(m.pairs, theta_spa if theta is None else theta, signs):
        c.ry(sg * th, 2 * a)
        c.cx(2 * a, 2 * a + 1)
        c.cx(2 * a, 2 * i)
        c.cx(2 * a, 2 * i + 1)
        c.x([2 * i, 2 * i + 1])
    return c


def counts(circ, coupling):
    if 'nogates' in OPTS:
        return None
    kw = dict(optimization_level=3, seed_transpiler=1234)
    if coupling == 'ladder':
        pm = generate_preset_pass_manager(backend=lucj.ladder_backend(n, 1234), **kw)
    else:
        pm = generate_preset_pass_manager(basis_gates=lucj.BASIS_GATES, **kw)
    t = pm.run(circ)
    return [lucj.two_qubit_count(t), t.depth(lambda ins: len(ins.qubits) == 2)]


# ---- references
x_hf = sector(qvec(hf_circuit()))
inf_hf = info(x_hf, 'HF')
e_hf = e_fci + 1e-3 * inf_hf['state_err_mHa']
print(
    '  HF: err %.3f mHa, overlap %.3f;  SPA-OO err %.3f mHa'
    % (inf_hf['state_err_mHa'], inf_hf['overlap'], 1e3 * (e_spa - e_fci))
)
if CTRL is None:
    sqd_row('FCI (oracle)', 'HF', np.abs(GS['HF'][1]) ** 2, dict(kind='FCI'))
if CTRL != 'spaorb':
    sqd_row('FCI (oracle)', 'SPA', np.abs(GS['SPA'][1]) ** 2, dict(kind='FCI'))

gsd = sv.singlet_gsd_pool(n)
pair_ops = [pair_generator(int(i), int(a)) for i, a in m.pairs]
# sign convention: one pool operator applied to HF, circuit against the sparse simulator
ad0 = SparseADAPT(h1, h2, 0.0, n, nelec, gsd, trunc=1e-10)
chk = []
for j in range(len(gsd) - 1, -1, -1):
    es = ad0.energy(np.array([0.3]), [j])
    if abs(es - e_hf) < 1e-4 or not commuting(gsd[j]):
        continue
    c = hf_circuit()
    c.append(rotation_gate(gsd[j], 0.3)[0], range(N))
    chk.append(
        (
            j,
            len(jordan_wigner(gsd[j]).terms),
            1e3 * (e_fci + 1e-3 * info(sector(qvec(c)), 'HF')['state_err_mHa'] - es),
        )
    )
    if len(chk) == 4:
        break
print(
    '  sign check (operator, Pauli terms, E(circuit) - E(sparse simulator) / mHa):',
    ['%d %d %.1e' % x for x in chk],
    '[%.0fs]' % T(),
    flush=True,
)
assert chk and max(abs(x[2]) for x in chk) < 1e-5, 'determinant sign convention'

t1, t2, e_cc, conv = lucj.active_ccsd(h1, h2, nelec)
print(
    '  CCSD: converged %s, E_CCSD - E_FCI = %.3f mHa  [%.0fs]' % (conv, 1e3 * (e_hf + e_cc - e_fci), T()),
    flush=True,
)
vl = ffsim.apply_unitary(
    ffsim.hartree_fock_state(n, nelec), lucj.lucj_operator(t1, t2, n), norb=n, nelec=nelec
)
ex = dict(kind='LUCJ')
if 'nogates' not in OPTS:
    tl = lucj.transpile_lucj(lucj.lucj_circuit(lucj.lucj_operator(t1, t2, n), n, nelec), n)
    ex['ladder'] = [lucj.two_qubit_count(tl), 0]
if CTRL is None:
    sqd_row('LUCJ(CCSD)', 'HF', np.abs(vl) ** 2, ex)

key = '%s_%.2f_%d' % (name, R, ncas)
scc = {}


def dump():
    out = dict(
        key=key,
        k=K_REF,
        dim=d,
        nstrings=ns,
        e_fci=e_fci + ec,
        hf_mHa=inf_hf['state_err_mHa'],
        spa_oo_mHa=1e3 * (e_spa - e_fci),
        pairs=[list(map(int, p)) for p in m.pairs],
        theta=theta_spa.tolist(),
        ccsd_converged=bool(conv),
        ccsd_err_mHa=1e3 * (e_hf + e_cc - e_fci),
        shots=SHOTS,
        rows=rows,
    )
    if CTRL is None:
        out['scc'] = scc
    tag = {None: 'large', 'spaorb': 'ctrl'}.get(CTRL, CTRL)
    json.dump(out, open('adaspa_%s_%s.json' % (tag, key), 'w'), indent=1)


# ---- ADAPT branches
if CTRL is None:
    START = {
        'HF': (gsd, [], np.zeros(0)),
        'SPA': (gsd + pair_ops, list(range(len(gsd), len(gsd) + K)), 0.5 * theta_spa),
    }
else:  # closed-shell determinant + ADAPT in the SPA-OO orbitals (spaorb) or in natural orbitals
    if CTRL == 'spaorb':
        assert sorted(int(i) for i, a in m.pairs) == list(range(K))
    START = {'HFS': (gsd, [], np.zeros(0))}
    K_REF['HFS'] = K_REF['HF']
LABEL = {'SPA': 'SPA-OO', 'HF': 'HF', 'HFS': 'HF/' + ('SPAorb' if CTRL == 'spaorb' else str(CTRL))}
for ref, (pool, ops0, th0) in START.items():
    bas = 'SPA' if ref in ('SPA', 'HFS') else 'HF'
    g1, g2 = INTS[bas]
    ad = SparseADAPT(g1, g2, 0.0, n, nelec, pool, trunc=1e-8)
    ad.set_t2_screen(sv.t2_operator(active_mp2_t2(g1, g2, K), K), frac=0.3)
    ad.ops, ad.theta = list(ops0), np.array(th0, float)
    if ref != 'SPA':
        base = hf_circuit()
    else:
        ok = [
            s
            for s in itertools.product((1, -1), repeat=K)
            if abs(info(sector(qvec(spa_circuit(s))), 'SPA')['state_err_mHa'] - 1e3 * (e_spa - e_fci)) < 1e-5
        ]
        assert ok, 'pair circuit does not give the SPA-OO state'
    done = 0
    for kk in (0,) + CHECKPOINTS:
        if kk > K_REF[ref]:
            break
        if kk:
            ad.kernel(max_ops=kk - done, gtol=1e-4, verbose=False)
            done = len(ad.ops) - len(ops0)
            if done < kk:
                break
        sel, ang = list(ad.ops)[len(ops0) :], np.asarray(ad.theta)[len(ops0) :]
        name_ = '%s + %d ADAPT' % (LABEL[ref], done)
        pair_theta = 2 * np.asarray(ad.theta)[:K] if ref == 'SPA' else np.zeros(0)  # re-optimised by ADAPT
        c = base.copy() if ref != 'SPA' else spa_circuit(ok[0], pair_theta)
        for j, th in zip(sel, ang):
            c.append(rotation_gate(pool[j], th)[0], range(N))
        x = sector(qvec(c))
        ex = dict(
            info(x, bas),
            kind=ref,
            k=done,
            n_grad=int(ad.stats['n_grad']) if kk else 0,
            all=counts(c, 'all'),
            ladder=counts(c, 'ladder'),
            pair_theta=pair_theta.tolist(),
        )
        if kk:
            ex['sim_err_mHa'] = 1e3 * (ad.e_tot - e_fci)
            ex['ndet_sim'] = int(len(ad.k))
        print(
            '  %s: sim err %.3f, circuit err %.3f mHa, overlap %.3f, 2q gates all %s ladder %s  [%.0fs]'
            % (
                name_,
                ex.get('sim_err_mHa', float('nan')),
                ex['state_err_mHa'],
                ex['overlap'],
                ex['all'],
                ex['ladder'],
                T(),
            ),
            flush=True,
        )
        sqd_row(name_ + ' (circuit)', bas, np.abs(x) ** 2, ex)
        dump()

# ---- sCC-ref
if CTRL is None and 'noscc' not in OPTS:
    E = lambda p_, q_: (
        FermionOperator(((2 * p_, 1), (2 * q_, 0))) + FermionOperator(((2 * p_ + 1, 1), (2 * q_ + 1, 0)))
    )
    nv = n - K
    fac = [(t1[i, a], E(K + a, i)) for i in range(K) for a in range(nv)]
    ph = [(i, a) for i in range(K) for a in range(nv)]
    for x_, (i, a) in enumerate(ph):
        for j, b_ in ph[x_:]:
            fac.append((t2[i, j, a, b_] * (0.5 if (i, a) == (j, b_) else 1.0), E(K + a, i) * E(K + b_, j)))
    fac = [(float(c), tau - hermitian_conjugated(tau)) for c, tau in fac if abs(c) > 1e-10]
    fac.sort(key=lambda z: -abs(z[0]))
    KM = [get_sparse_operator(g, n_qubits=N).real.tocsc() for _, g in fac]
    Amat = sum(c * k for (c, _), k in zip(fac, KM))
    hfq = np.zeros(2**N)
    hfq[int(''.join('1' if q < 2 * K else '0' for q in range(N)), 2)] = 1.0
    Lam = float(np.linalg.norm(Amat @ hfq))
    Lam_f = math.sqrt(2 * (t1**2).sum() + np.einsum('ijab,ijab->', t2, 2 * t2 - t2.transpose(0, 1, 3, 2)))
    assert abs(Lam - Lam_f) < 1e-6, (Lam, Lam_f)
    s_ct = math.atan(Lam) / Lam
    en = lambda v: e_fci + 1e-3 * info(sector(v), 'HF')['state_err_mHa']
    s_star = float(
        minimize_scalar(
            lambda s: en(expm_multiply(s * Amat, hfq)),
            bounds=(0.0, 1.5),
            method='bounded',
            options=dict(xatol=1e-3),
        ).x
    )
    scc.update(nfac=len(fac), Lambda=Lam, s_ct=s_ct, s_star=s_star)
    print(
        '  sCC-ref: %d factors, Lambda %.3f, s_ct %.3f, s* %.3f  [%.0fs]'
        % (len(fac), Lam, s_ct, s_star, T()),
        flush=True,
    )
    for lab, s in (('sCC s=1', 1.0), ('sCC s_ct', s_ct), ('sCC s*', s_star)):
        x = sector(expm_multiply(s * Amat, hfq))
        sqd_row(lab, 'HF', np.abs(x) ** 2, dict(info(x, 'HF'), kind='sCC exact'))
        dump()
    for fr in FRACS:
        nk = max(1, int(round(fr * len(fac))))
        v = hfq.copy()
        c = hf_circuit()
        npaul = 0
        for (cc_, g), k in list(zip(fac, KM))[:nk]:
            v = expm_multiply(s_ct * cc_ * k, v)
            gate, nt = rotation_gate(g, s_ct * cc_)
            c.append(gate, range(N))
            npaul += nt
        x = sector(v)
        xc = sector(qvec(c))
        ex = dict(
            info(xc, 'HF'),
            kind='sCC',
            frac=fr,
            nfac=nk,
            n_pauli=npaul,
            all=counts(c, 'all'),
            product_err_mHa=info(x, 'HF')['state_err_mHa'],
        )
        print(
            '  sCC top %d%%: %d factors, %d Pauli rotations, 2q gates %s, '
            'E(circuit) - E(factor product) = %.2e mHa  [%.0fs]'
            % (round(100 * fr), nk, npaul, ex['all'], ex['state_err_mHa'] - ex['product_err_mHa'], T()),
            flush=True,
        )
        sqd_row('sCC s_ct, 1 step, top %d%% (circuit)' % round(100 * fr), 'HF', np.abs(xc) ** 2, ex)
        dump()

dump()
print('done %s in %.0f s' % (key, T()))
