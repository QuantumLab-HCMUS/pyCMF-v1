"""
OBDF-Guide SQD (pyCMF, qcsolver/sqd.py) fed with samples from different circuits on the same H_OBDF.

    python run_obdf_guide_spa.py SYSTEM R NCAS [SHOTS] [SEEDS] [full]

SYSTEM  H6 (linear chain, cc-pVDZ, 6 active electrons) or H2O (cc-pVDZ, 8 active electrons)
Data sets (all sampled noiselessly in the OBDF active-orbital basis, the basis of the OBMP2 reference):
  uniform      random bitstrings (no circuit)
  LUCJ(CCSD)   HF -> LUCJ with CCSD amplitudes (ffsim), as in examples/qcsolver/obdf_guide_sqd.py
  HF+locJ      HF reference, variationally optimised one-layer local Jastrow circuit
  SPA-OO       SPA state with optimised orbitals (final rotation in the circuit)
  SPA+locJ     SPA reference, same dressing as HF+locJ
  with 'full': HF+uCJ and SPA+uCJ (all-pairs Jastrow)
Methods on every data set and seed: original SQD (sqd_baseline), OBDF-Guide 2-phase 'pt1',
and 'pt1np' (no OBMP2 reference).  Errors are against FCI of H_OBDF.
pyCMF is imported read-only from the user's working tree; nothing there is modified.
"""

import sys
import json
import time
import numpy as np
from pyscf import gto, scf
from qiskit.primitives import BitArray
import pycmf
from pycmf.qcsolver import lucj, sqd
import dressing as dr
import fastsim as fs
from run_sqd_study import optimise

name, R, ncas = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
shots = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
seeds = [int(s) for s in sys.argv[5].split(',')] if len(sys.argv) > 5 else [95, 96, 97]
full = len(sys.argv) > 6 and sys.argv[6] == 'full'
key = '%s_%.2f_%d' % (name, R, ncas)
t0 = time.time()

if name == 'H6':
    atoms, nelecas = [['H', (0, 0, R * i)] for i in range(6)], 6
else:
    th = np.radians(104.5) / 2
    atoms = [
        ['O', (0, 0, 0)],
        ['H', (R * np.sin(th), 0, R * np.cos(th))],
        ['H', (-R * np.sin(th), 0, R * np.cos(th))],
    ]
    nelecas = 8
mol = gto.M(atom=atoms, basis='cc-pvdz', verbose=0)
mp = pycmf.OBMP2(scf.RHF(mol).run(conv_tol=1e-12), verbose=0).run()
inp = sqd.obdf_sqd_inputs(pycmf.OBDF(mp, ncas=ncas, nelecas=nelecas).build())
h1, h2 = np.asarray(inp['h1']).real, np.asarray(inp['h2']).real
n, nelec = inp['norb'], tuple(inp['nelec'])
K = nelec[0]
sp = fs.FSpace(n, K)
H = fs.Hop(h1, h2, n, nelec)
e_fci, c_fci = fs.fci_singlet(h1, h2, n, nelec)
C0 = sp.hf()


def energy(C):
    return float(np.real(np.vdot(C.reshape(-1), H @ C.reshape(-1))))


print(
    '%s R=%.2f cc-pVDZ OBDF(%de,%do): dim=%d strings=%d  E_FCI(OBDF)=%.8f  HF err %.2f mHa  |h1-h1^T|=%.1e'
    % (
        name,
        R,
        2 * K,
        n,
        sp.d,
        sp.ds,
        e_fci + inp['e_core'],
        (energy(C0) - e_fci) * 1e3,
        np.abs(h1 - h1.T).max(),
    ),
    flush=True,
)


def to_bit_array(C, nshots, seed):
    """Sample |C|^2; row layout of qiskit-addon-sqd: [beta | alpha], column c = orbital n-1-c."""
    rng = np.random.default_rng(seed)
    P = np.abs(C.reshape(-1)) ** 2
    idx = rng.choice(sp.d, size=nshots, p=P / P.sum())
    ia, ib = np.divmod(idx, sp.ds)
    a, b = sp.strs[ia], sp.strs[ib]
    cols = np.arange(n - 1, -1, -1)
    mat = np.concatenate([(b[:, None] >> cols) & 1, (a[:, None] >> cols) & 1], axis=1).astype(bool)
    bits = BitArray.from_bool_array(mat, order='big')
    if hasattr(sqd, 'bit_array_rows'):  # reader not in every pyCMF version: check the layout when it is there
        ra, rb, _ = sqd.bit_array_rows(bits, n)
        assert set(zip(ra.tolist(), rb.tolist())) == set(zip(a.tolist(), b.tolist()))
    return bits, len(np.unique(np.concatenate([a, b])))


data = {}  # name -> (bit_array, state error mHa or None, distinct strings)
bits = sqd.uniform_bit_array(shots, 2 * n, seed=86)
data['uniform'] = (bits, None, None)

t1, t2, _, conv = lucj.active_ccsd(h1, h2, nelec)
import ffsim  # noqa: E402  (optional dependency, needed only from here on)

op = lucj.lucj_operator(t1, t2, n)
vec = ffsim.apply_unitary(ffsim.hartree_fock_state(n, nelec), op, norb=n, nelec=nelec)
C = np.asarray(vec).reshape(sp.ds, sp.ds)
b_, ns = to_bit_array(C, shots, 86)
data['LUCJ(CCSD)'] = (b_, (energy(C) - e_fci) * 1e3, ns)
print('  CCSD converged %s; LUCJ(CCSD) state err %.3f mHa' % (conv, data['LUCJ(CCSD)'][1]), flush=True)

rot, rotc = fs.block_rot(sp), fs.block_rotc(sp)
jloc, jfull = fs.block_j_local(sp), fs.block_j_full(sp)
npair = min(K, n - K)
pairs = [(K - npair + j, K + j) for j in range(npair)]
px = fs.block_px(sp, pairs)


def add(label, ans, x):
    C = dr.prepare(ans.gens, x, C0)  # full circuit including the final rotation: orbital basis of H_OBDF
    b_, ns = to_bit_array(C, shots, 86)
    data[label] = (b_, (energy(C) - e_fci) * 1e3, ns)
    print(
        '  %-11s state err %9.3f mHa  <S2> %7.4f  params %3d  distinct strings in %d shots: %d  [%.0fs]'
        % (label, data[label][1], fs.s2_value(sp, C), ans.nparam, shots, ns, time.time() - t0),
        flush=True,
    )


a = dr.Ansatz('SPA', [('px', px)])
e0, x0 = optimise(a, C0, H, n_starts=6, seed=1)
a = dr.Ansatz('SPA-OO', [('px', px), ('rot', rot)])
e1, x1 = optimise(a, C0, H, warm={'px': x0}, n_starts=8, seed=2)
base = a.split(x1)
add('SPA-OO', a, x1)
variants = [('locJ', jloc)] + ([('uCJ', jfull)] if full else [])
for jn, jb in variants:
    for ref in ('SPA', 'HF'):
        blocks = ([('px', px)] if ref == 'SPA' else []) + [
            ('rot_in', rot),
            ('rotc_in', rotc),
            ('j', jb),
            ('rot', rot),
        ]
        a = dr.Ansatz(ref + jn, blocks)
        e, x = optimise(a, C0, H, warm=dict(base) if ref == 'SPA' else None, n_starts=3, seed=40)
        add('%s+%s' % (ref, jn), a, x)

runs = {'sqd': None, '2pha_pt1': dict(phase2='pt1'), '2pha_pt1np': dict(phase2='pt1', prior_trust=0.0)}
rows = []
e_ref = e_fci + inp['e_core']
print('  %-11s %-10s %5s %10s %8s %8s' % ('data', 'method', 'seed', 'err/mHa', 'D', 'D/D_FCI'), flush=True)
for dname, (bits, st_err, ns) in data.items():
    for seed in seeds:
        for m, opts in runs.items():
            t = time.time()
            try:
                if opts is None:
                    e, d, _ = sqd.sqd_baseline(inp, bits, samples_per_batch=50, seed=seed)
                else:
                    obj = sqd.OBDFGuideSQD.from_inputs(inp, samples_per_batch=50, **opts)
                    e = obj.kernel(bits, seed=seed)
                    d = obj.dim[0] * obj.dim[1]
            except Exception as exc:  # report, do not hide
                print(
                    '  %-11s %-10s %5d FAILED %s: %s' % (dname, m, seed, type(exc).__name__, exc), flush=True
                )
                continue
            rows.append(
                dict(data=dname, method=m, seed=seed, err_mHa=(e - e_ref) * 1e3, D=int(d), t=time.time() - t)
            )
            print(
                '  %-11s %-10s %5d %10.4f %8d %8.3f   [%.0fs]'
                % (dname, m, seed, rows[-1]['err_mHa'], d, d / sp.d, time.time() - t0),
                flush=True,
            )
json.dump(
    dict(
        key=key,
        dim=sp.d,
        e_fci=e_ref,
        shots=shots,
        states={k: dict(state_err_mHa=v[1], distinct_strings=v[2]) for k, v in data.items()},
        rows=rows,
    ),
    open('obdfguide_%s.json' % key, 'w'),
    indent=1,
)
print('done %s in %.0f s' % (key, time.time() - t0), flush=True)
