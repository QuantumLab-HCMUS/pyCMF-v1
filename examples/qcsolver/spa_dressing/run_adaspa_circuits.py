"""AdaSPA circuits: gate counts, ground-state overlap and SQD from the compiled circuit.

    python run_adaspa_circuits.py SYSTEM R NCAS K_HF K_SPA     (SYSTEM: H4, H6, N2; H_OBDF, cc-pVDZ)

AdaSPA = SPA-OO state + k ADAPT operators; the control is HF + k ADAPT. K_HF, K_SPA: largest number of
operators of the two branches (SparseADAPT with the T2 screen at 30%, as in run_fixed_m_sqd.py; every
checkpoint k = 0, 2, 4, 8, 12, 16, 24 up to that number is reported). Needs numba, qiskit, ffsim, openfermion.

Circuits (Jordan-Wigner, qubit 2p = alpha, 2p+1 = beta spin orbital of orbital p), each in its own orbitals:
  HF + k ADAPT     X gates, then every selected singlet generator as one product of its Pauli rotations
  SPA-OO + k ADAPT one RY and 3 CNOT per pair, then the same; the pair angles are the ones ADAPT re-optimises
                   together with the angles of the added operators (at k = 0 they are the SPA-OO angles)
  LUCJ(CCSD)       pycmf.qcsolver.lucj (ffsim, 1 layer) on its ladder coupling map, for reference
The state is that of the circuit decomposed into Pauli rotations. For a spin-adapted generator with
non-commuting Pauli terms this product is not the exact exponential that the sparse simulation applies; both
energies are stored (state_err_mHa of the circuit, sim_err_mHa of the simulation) and differ by ~0.01-0.1 mHa.
Compilation: qiskit preset pass manager, optimisation level 3, basis of pycmf.qcsolver.lucj; 'all' =
all-to-all connectivity, 'ladder' = coupling map of LUCJ with routing (best of 3 seeds).
SQD: N determinants sampled from the state of the circuit, all distinct alpha and beta strings, product
space; mean of 20 repetitions. Errors are against FCI of H_OBDF.
"""

import itertools
import zlib
import json
import sys
import time

import numpy as np
from openfermion import FermionOperator, get_sparse_operator, jordan_wigner
from pyscf import gto, scf
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import generate_preset_pass_manager

import ffsim
import pycmf
from pycmf.qcsolver import adapt as sv
from pycmf.qcsolver import lucj, spa
from pycmf.qcsolver.mapping import obdf_integrals
from pycmf.qcsolver.sparse_adapt.adapt import SparseADAPT, active_mp2_t2

name, R, ncas = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
K_REF = {'HF': int(sys.argv[4]), 'SPA': int(sys.argv[5])}
CHECKPOINTS = (2, 4, 8, 12, 16, 24)
t0 = time.time()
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
n, K, N = ncas, nelec[0], 2 * ncas
m = spa.SPAOO.from_obdf(obdf)
m.verbose = 0
e_spa = m.kernel() - m.e_core
hs1, hs2, theta_spa, perm = np.array(m.h1), np.array(m.h2), np.array(m.theta, float), np.arange(n)
for kk, (i, a) in enumerate(m.pairs):  # inverted pair labels, as in run_fixed_m_sqd.py
    if np.sin(theta_spa[kk] / 2) ** 2 > 0.5:
        perm[[i, a]] = perm[[a, i]]
        theta_spa[kk] = np.pi - theta_spa[kk]
hs1, hs2 = hs1[np.ix_(perm, perm)], hs2[np.ix_(perm, perm, perm, perm)]
INTS = {'HF': (h1, h2), 'SPA': (hs1, hs2)}


def qubit_hamiltonian(g1, g2):
    op = FermionOperator()
    for p, q in itertools.product(range(n), repeat=2):
        for s in (0, 1):
            op += FermionOperator(((2 * p + s, 1), (2 * q + s, 0)), g1[p, q])
    for p, q, r, s_ in itertools.product(range(n), repeat=4):
        v = 0.5 * g2[p, q, r, s_]
        if abs(v) < 1e-12:
            continue
        for s, t in itertools.product((0, 1), repeat=2):
            op += FermionOperator(((2 * p + s, 1), (2 * r + t, 1), (2 * s_ + t, 0), (2 * q + s, 0)), v)
    return get_sparse_operator(op, n_qubits=N)


def energy(circ, Hq):
    v = Statevector(circ).reverse_qargs().data  # openfermion: qubit 0 is the most significant bit
    return float(np.real(np.vdot(v, Hq @ v)))


def rotation_gate(G, theta):
    """exp(theta G), G anti-Hermitian, as one Pauli-evolution gate; True if its Pauli terms commute."""
    q = jordan_wigner(G)
    terms = [(''.join(x for _, x in t), [j for j, _ in t], (1j * c)) for t, c in q.terms.items() if t]
    assert max(abs(np.imag(c)) for _, _, c in terms) < 1e-12
    H = SparsePauliOp.from_sparse_list([(p, qs, np.real(c)) for p, qs, c in terms], num_qubits=N)
    comm = all(H.paulis[i].commutes(H.paulis[j]) for i in range(len(H)) for j in range(i))
    return PauliEvolutionGate(H, time=float(theta)), comm, len(H)


def pair_generator(i, a):
    up = FermionOperator(((2 * a, 1), (2 * a + 1, 1), (2 * i + 1, 0), (2 * i, 0)))
    dn = FermionOperator(((2 * i, 1), (2 * i + 1, 1), (2 * a + 1, 0), (2 * a, 0)))
    return up - dn


def hf_circuit():
    c = QuantumCircuit(N)
    c.x(range(2 * K))
    return c


def spa_circuit(signs, theta=None):
    """cos(t/2)|ii> + sin(t/2)|aa> for every pair: RY and 3 CNOT."""
    c = QuantumCircuit(N)
    for (i, a), th, sg in zip(m.pairs, theta_spa if theta is None else theta, signs):
        c.ry(sg * th, 2 * a)
        c.cx(2 * a, 2 * a + 1)
        c.cx(2 * a, 2 * i)
        c.cx(2 * a, 2 * i + 1)
        c.x([2 * i, 2 * i + 1])
    return c


def counts(circ, coupling, seeds=(1234,)):
    best = None
    for sd in seeds:
        kw = dict(optimization_level=3, seed_transpiler=sd)
        if coupling == 'ladder':
            pm = generate_preset_pass_manager(backend=lucj.ladder_backend(n, 1234), **kw)
        else:
            pm = generate_preset_pass_manager(basis_gates=lucj.BASIS_GATES, **kw)
        t = pm.run(circ)
        r = (lucj.two_qubit_count(t), t.depth(lambda ins: len(ins.qubits) == 2))
        best = r if best is None or r < best else best
    return best


SHOTS, NREP = (100, 1000, 10000), 20
Hq = {b: qubit_hamiltonian(*INTS[b]) for b in INTS}
# ---- determinants of the (K alpha, K beta) sector; alpha orbital p = qubit 2p, beta = qubit 2p+1
bits = (np.arange(2**N)[:, None] >> (N - 1 - np.arange(N))) & 1
sec = np.where((bits[:, 0::2].sum(1) == K) & (bits[:, 1::2].sum(1) == K))[0]
sa = (bits[sec][:, 0::2] << np.arange(n)).sum(1)
sb = (bits[sec][:, 1::2] << np.arange(n)).sum(1)
strs = np.unique(sa)
ia, ib = np.searchsorted(strs, sa), np.searchsorted(strs, sb)
ns = len(strs)
HS = {b: Hq[b][sec][:, sec].toarray().real for b in INTS}
EV = {b: np.linalg.eigh(HS[b]) for b in INTS}
e_fci = EV['HF'][0][0]
assert abs(EV['SPA'][0][0] - e_fci) < 1e-8
hf_vec = np.zeros(2**N)
hf_vec[int(''.join('1' if q < 2 * K else '0' for q in range(N)), 2)] = 1.0


def e_sub(b, A):
    msk = np.isin(ia, A) & np.isin(ib, A)
    return float(np.linalg.eigvalsh(HS[b][np.ix_(msk, msk)])[0])


def sqd_row(label, b, p, extra=None):
    """p: probabilities of the sector determinants (basis b)."""
    p = p / p.sum()
    w = np.bincount(ia, p, ns) + np.bincount(ib, p, ns)
    order = np.argsort(-w)
    curve = [1e3 * (e_sub(b, order[:M]) - e_fci) for M in range(1, ns + 1)]
    m16 = next((M + 1 for M, e in enumerate(curve) if e < 1.6), None)
    rng = np.random.default_rng([2026, zlib.crc32((label + '|' + b).encode())])
    sh = []
    for Ns in SHOTS:
        r = []
        for _ in range(NREP):
            idx = rng.choice(len(p), size=Ns, p=p)
            A = np.unique(np.concatenate([ia[idx], ib[idx]]))
            r.append((len(A), 1e3 * (e_sub(b, A) - e_fci)))
        sh.append([Ns, float(np.mean([x[0] for x in r])), float(np.mean([x[1] for x in r]))])
    row = dict(source=label, basis=b, support=int((w > 1e-12).sum()), M16=m16, curve=curve, shots=sh)
    row.update(extra or {})
    rows.append(row)
    return row


def vec_info(v, b):
    x = v[sec]
    nrm = float(np.vdot(x, x).real)
    assert abs(nrm - np.vdot(v, v).real) < 1e-9, 'state leaves the particle sector'
    e = float(np.real(np.vdot(x, HS[b] @ x)) / nrm)
    return dict(
        state_err_mHa=1e3 * (e - e_fci), overlap=float(abs(np.vdot(EV[b][1][:, 0], x)) ** 2 / nrm)
    ), np.abs(x) ** 2


rows = []
print(
    '%s R=%.2f OBDF(%de,%do)  E_FCI %.8f  strings %d  [%.0fs]'
    % (name, R, nelecas, n, e_fci + ec, ns, time.time() - t0)
)
inf, p = vec_info(hf_vec, 'HF')
print('  HF: err %.3f mHa, overlap %.3f' % (inf['state_err_mHa'], inf['overlap']))

t1, t2, _, _ = lucj.active_ccsd(h1, h2, nelec)
# ---- LUCJ(CCSD), statevector from ffsim, for reference
vl = ffsim.apply_unitary(
    ffsim.hartree_fock_state(n, nelec), lucj.lucj_operator(t1, t2, n), norb=n, nelec=nelec
)
Cl = np.abs(vl.reshape(ns, ns)) ** 2  # ffsim: (alpha string, beta string), strings ordered as integers
assert np.array_equal(strs, np.sort(strs))
tl = lucj.transpile_lucj(lucj.lucj_circuit(lucj.lucj_operator(t1, t2, n), n, nelec), n)
sqd_row('LUCJ(CCSD)', 'HF', Cl[ia, ib], dict(kind='LUCJ', ladder=[lucj.two_qubit_count(tl), 0]))

# ---- ADAPT branches: simulated state and the circuit (product of Pauli rotations)
gsd = sv.singlet_gsd_pool(n)
pair_ops = [pair_generator(int(i), int(a)) for i, a in m.pairs]
START = {
    'HF': (gsd, [], np.zeros(0)),
    'SPA': (gsd + pair_ops, list(range(len(gsd), len(gsd) + K)), 0.5 * theta_spa),
}
for ref, (pool, ops0, th0) in START.items():
    g1, g2 = INTS[ref]
    ad = SparseADAPT(g1, g2, 0.0, n, nelec, pool, trunc=1e-8)
    ad.set_t2_screen(sv.t2_operator(active_mp2_t2(g1, g2, K), K), frac=0.3)
    ad.ops, ad.theta = list(ops0), np.array(th0, float)
    if ref == 'HF':
        base = hf_circuit()
    else:
        ok = [
            s
            for s in itertools.product((1, -1), repeat=K)
            if abs(energy(spa_circuit(s), Hq[ref]) - e_spa) < 1e-8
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
        name_ = '%s + %d ADAPT' % ('SPA-OO' if ref == 'SPA' else 'HF', done)
        pair_theta = 2 * np.asarray(ad.theta)[:K] if ref == 'SPA' else np.zeros(0)  # re-optimised by ADAPT
        c = base.copy() if ref == 'HF' else spa_circuit(ok[0], pair_theta)
        for j, th in zip(sel, ang):
            c.append(rotation_gate(pool[j], th)[0], range(N))
        # decompose: the state of the circuit itself, not of the exact exponentials of the high-level gates
        inf, p = vec_info(Statevector(c.decompose(reps=3)).reverse_qargs().data, ref)
        g = dict(all=list(counts(c, 'all')), ladder=list(counts(c, 'ladder', seeds=(1234, 1, 2))))
        ex = dict(inf, kind=ref, k=done, n_grad=int(ad.stats['n_grad']) if kk else 0, **g)
        ex['pair_theta'] = pair_theta.tolist()
        if kk:
            ex['sim_err_mHa'] = 1e3 * (ad.e_tot - e_fci)
        sqd_row(name_ + ' (circuit)', ref, p, ex)
        print(
            '  %s: 2q gates all %d, ladder %d, circuit - simulation %.3f mHa  [%.0fs]'
            % (
                name_,
                g['all'][0],
                g['ladder'][0],
                inf['state_err_mHa'] - ex.get('sim_err_mHa', np.nan),
                time.time() - t0,
            ),
            flush=True,
        )

print(
    '  source                              basis  state/mHa overlap  supp  M(1.6)  2q all  ladder'
    ' | shots: M, err/mHa at N = 100, 1000, 10000'
)
for r in rows:
    print(
        '  %-35s %-5s %9.3f  %6s  %4d  %5s  %6s  %6s | %s'
        % (
            r['source'],
            r['basis'],
            r.get('state_err_mHa', float('nan')),
            '%.3f' % r['overlap'] if 'overlap' in r else '  -  ',
            r['support'],
            r['M16'],
            r['all'][0] if 'all' in r else '-',
            r['ladder'][0] if 'ladder' in r else '-',
            '  '.join('%4.1f %8.3f' % (x[1], x[2]) for x in r['shots']),
        ),
        flush=True,
    )
key = '%s_%.2f_%d' % (name, R, ncas)
json.dump(
    dict(
        key=key,
        k=K_REF,
        e_fci=e_fci + ec,
        spa_oo_mHa=1e3 * (e_spa - e_fci),
        pairs=[list(map(int, p)) for p in m.pairs],
        theta=theta_spa.tolist(),
        rows=rows,
    ),
    open('adaspa_circuits_%s.json' % key, 'w'),
    indent=1,
)
print('done %s in %.0f s' % (key, time.time() - t0))
