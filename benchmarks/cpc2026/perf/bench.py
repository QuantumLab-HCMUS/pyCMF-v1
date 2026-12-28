'''Timing and peak memory of one OBMP2-family calculation, cc-pVDZ, density fitting
(RI-C for the correlation part, JKFIT for the mean field), two threads.

Variants: dfmp2 (PySCF DF-MP2 energy at the RHF orbitals, the floor), obmp2, fc
(frozen='auto'), fc_fno / fc_fno4 (frozen core + FNO 1e-5 / 1e-4), o2b (O2BMP2, c_os 1.2), o2b_lap
(O2BMP2 with Laplace denominators), o2b_fc_fno, o2b[_fc]_thcC (THC-Laplace with C
interpolation points per basis function).

Usage: python bench.py MOLECULE VARIANT [BASIS] -> results/MOLECULE_VARIANT[_BASIS].json
($BENCH_DIR instead of results/ if set; $BENCH_TAG is appended to the file name).
Wall and CPU times (process time, all threads) are both recorded; $BENCH_MAXMEM (MB, default
800) sets max_memory.
A suffix _r4 on an FNO variant rebuilds the natural virtuals every 4 cycles.
'''
import io
import json
import os
import re
import resource
import sys
import time

from pyscf import gto, lib, scf
from pyscf.mp import dfmp2

import pycmf

here = os.path.dirname(os.path.abspath(__file__))
name, var = sys.argv[1], sys.argv[2]
basis = sys.argv[3] if len(sys.argv) > 3 else 'cc-pvdz'
tag = ('' if basis == 'cc-pvdz' else '_' + basis) + os.environ.get('BENCH_TAG', '')
out = os.path.join(here, os.environ.get('BENCH_DIR', 'results'), '%s_%s%s.json' % (name, var, tag))
if os.path.exists(out):
    sys.exit()
if os.environ.get('BENCH_DIR', '').startswith('results_idle') and os.environ.get('T2_OK') != '2':
    sys.exit()          # lane_t2.sh and lane_t2b.sh are superseded by lane_t2c.sh (02:00)
mol = gto.M(atom=os.path.join(here, 'geom', name + '.xyz'), basis=basis, verbose=0,
            max_memory=int(os.environ.get('BENCH_MAXMEM', 800)))
t0, c0 = time.time(), time.process_time()
mf = scf.RHF(mol).density_fit()
mf.conv_tol = 1e-10
mf.kernel()
t_hf, t_hf_cpu = time.time() - t0, time.process_time() - c0
row = {'molecule': name, 'variant': var, 'basis': basis, 'load1_start': os.getloadavg()[0],
       'nao': mol.nao, 'nocc': mol.nelectron // 2,
       'threads': lib.num_threads(), 't_hf': t_hf, 't_hf_cpu': t_hf_cpu, 'e_hf': mf.e_tot}
t1, c1 = time.time(), time.process_time()
if var == 'dfmp2':
    pt = dfmp2.DFMP2(mf)
    pt.verbose = 0
    e = pt.kernel(with_t2=False)[0]
    row.update(e_tot=mf.e_tot + e, cycles=1)
else:
    if var.startswith('o2b'):
        mp = pycmf.O2BMP2(mf, c_os=1.2)
    else:
        mp = pycmf.OBMP2(mf)
    mp.density_fit()
    if 'fc' in var:
        mp.frozen = 'auto'
    if 'fno4' in var:
        mp.fno_thresh = 1e-4
    elif 'fno' in var:
        mp.fno_thresh = 1e-5
    if var.endswith('_r4'):
        mp.fno_rebuild = 4
    if 'lap' in var:
        mp.laplace = True
    thc = re.search(r'thc(\d+)', var)
    if thc:
        mp.laplace, mp.laplace_thc_c = 'thc', float(thc.group(1))
    mp.conv_tol, mp.conv_tol_grad, mp.max_memory = 1e-8, 1e-5, mol.max_memory
    buf = io.StringIO()
    mp.stdout, mp.verbose = buf, 4
    mp.kernel()
    ncyc = len(re.findall(r'cycle= \d+', buf.getvalue()))
    row.update(e_tot=mp.e_tot, converged=bool(mp.converged), cycles=ncyc)
row['t_corr'], row['t_corr_cpu'] = time.time() - t1, time.process_time() - c1
row['t_per_cycle'] = row['t_corr'] / max(1, row['cycles'])
row['t_cpu_per_cycle'] = row['t_corr_cpu'] / max(1, row['cycles'])
row['load1_end'] = os.getloadavg()[0]
row['maxrss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
json.dump(row, open(out, 'w'), indent=1)
print(json.dumps(row))
