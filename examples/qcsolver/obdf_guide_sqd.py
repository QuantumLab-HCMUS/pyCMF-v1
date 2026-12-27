"""OBDF-Guide SQD against its baselines on one geometry (same H_OBDF, data and seeds).

    python obdf_guide_sqd.py SYSTEM R NCAS DATA [SEEDS]

SYSTEM   H6 (linear chain, R = H-H distance) or H2O (R = O-H distance, 104.5 deg)
NCAS     active orbitals of OBDF (cc-pVDZ; H6: 6 electrons, H2O: 8 electrons)
DATA     uniform | ideal (LUCJ from CCSD, ffsim) | noisy (LUCJ, Aer MPS, p1 1e-4, p2 5e-3, readout 2e-2)
SEEDS    comma-separated subsampling seeds (default 95,96,97)

For every seed prints E - E(OBDF-FCI) in mHa, the dimension D, D / D_FCI and the
wall time of: 2-phase (pt1), 2-phase prior, 2-phase pt1 without the OBMP2
reference (pt1np), original SQD and Hamstring (CIPSI-EN-SQD); then the pyscf
selected-CI curve and the SCI energy at the D of each method.  E(OBDF-FCI) is
computed only when D_FCI <= 5e6; otherwise errors are given against the
lowest energy found.
"""

import sys
import time

import numpy
from pyscf import fci, gto, scf

import pycmf
from pycmf.qcsolver import lucj, sqd

name, R, ncas, kind = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
seeds = [int(s) for s in sys.argv[5].split(',')] if len(sys.argv) > 5 else [95, 96, 97]

if name == 'H6':
    atoms, nelecas = [['H', (0, 0, R * i)] for i in range(6)], 6
else:
    th = numpy.radians(104.5) / 2
    atoms = [
        ['O', (0, 0, 0)],
        ['H', (R * numpy.sin(th), 0, R * numpy.cos(th))],
        ['H', (-R * numpy.sin(th), 0, R * numpy.cos(th))],
    ]
    nelecas = 8
mol = gto.M(atom=atoms, basis='cc-pvdz', verbose=0)
mp = pycmf.OBMP2(scf.RHF(mol).run(conv_tol=1e-12), verbose=0).run()
inp = sqd.obdf_sqd_inputs(pycmf.OBDF(mp, ncas=ncas, nelecas=nelecas).build())
n, ne = inp['norb'], inp['nelec']
d_fci = sqd.full_space_dim(n, ne)
e_ref = None
if d_fci <= 5e6:
    e_ref = fci.direct_spin1.FCI().kernel(inp['h1'], inp['h2'], n, ne, max_cycle=300)[0] + inp['e_core']

if kind == 'uniform':
    bits = sqd.uniform_bit_array(10000, 2 * n, seed=86)
else:
    t1, t2, _, _ = lucj.active_ccsd(inp['h1'], inp['h2'], ne)
    op = lucj.lucj_operator(t1, t2, n)
    if kind == 'ideal':
        bits = lucj.sample_ffsim(op, n, ne, 10000, seed=86)
    else:
        isa = lucj.transpile_lucj(lucj.lucj_circuit(op, n, ne), n)
        bits = lucj.sample_aer(isa, 10000, 1.0, seed=86, method='matrix_product_state')

runs = {
    '2pha': dict(phase2='pt1'),
    '2pha_prior': dict(phase2='prior'),
    '2pha_pt1np': dict(phase2='pt1', prior_trust=0.0),
}
rows = []
for seed in seeds:
    for label, opts in runs.items():
        t = time.perf_counter()
        obj = sqd.OBDFGuideSQD.from_inputs(inp, samples_per_batch=50, **opts)
        e = obj.kernel(bits, seed=seed)
        rows.append((seed, label, e, obj.dim[0] * obj.dim[1], time.perf_counter() - t))
    t = time.perf_counter()
    e, d, _ = sqd.sqd_baseline(inp, bits, samples_per_batch=50, seed=seed)
    rows.append((seed, 'sqd_goc', e, d, time.perf_counter() - t))
    t = time.perf_counter()
    ham = sqd.hamstring_sqd(inp, bits, samples_per_batch=50, seed=seed)
    rows.append((seed, 'hamstring', ham['e_tot'], ham['D'], time.perf_counter() - t))

cuts = [1e-2, 5e-3, 3e-3, 2e-3, 1e-3, 7e-4, 5e-4, 3e-4, 2e-4, 1e-4, 5e-5, 3e-5, 2e-5, 1e-5]
t = time.perf_counter()
sci = sqd.sci_scan(inp, cuts, d_stop=max(r[3] for r in rows))
t_sci = time.perf_counter() - t
e_ref = e_ref if e_ref is not None else min(min(r[2] for r in rows), min(s['E'] for s in sci))

print(
    f'{name} R = {R} cc-pVDZ, {n} orbitals {ne}, data {kind}, D_FCI = {d_fci}, '
    f'E_ref = {e_ref:.10f} ({"OBDF-FCI" if d_fci <= 5e6 else "lowest found"})'
)
print(
    f'{"seed":>5} {"method":<11} {"err/mHa":>10} {"D":>10} {"D/D_FCI":>8} {"E_SCI(D)-E_ref":>15} {"t/s":>8}'
)
for seed, label, e, d, dt in rows:
    same = sqd.compare_same_d(sci, d, e).get('e_sci_same_d')
    s_same = f'{1e3 * (same - e_ref):15.4f}' if same is not None else f'{"-":>15}'
    print(f'{seed:>5} {label:<11} {1e3 * (e - e_ref):10.4f} {d:>10} {d / d_fci:8.3f} {s_same} {dt:8.1f}')
print(f'SCI pyscf ({t_sci:.1f} s): ' + ', '.join(f'D={s["D"]} {1e3 * (s["E"] - e_ref):.4f}' for s in sci))
