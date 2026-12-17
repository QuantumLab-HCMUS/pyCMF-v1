"""Absolute-energy split of the psi excitation-energy bias on H2O/cc-pVDZ (peer review follow-up).

From the frozen noci_pt report (Docs/TDMs/noci_pt/report/frozen-2026-12-16). Integrated
style-only: imports adapted to pycmf.mol.noci_pt, not re-executed here.

usage: python h2o_absolute.py RUN_DIR CONFIG MATCHING OUT.json
RUN_DIR has matrices_wick.npz from run_noci_pt.py (full QQ). Reference: CCSD(T) ground state (all-electron
and frozen-core) and absolute excited energies E_GS(CCSD(T)) + dE_CC3. Error split:
dE_exc(model) = [E_exc(model) - E_exc(ref)] - [E_GS(model) - E_GS(ref)].
Caveat: CCSD(T) stands in for the CC3 ground state; CC3 dE frozen-core status inherited from the benchmark.
"""
import json
import sys
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf

from pycmf.mol.noci_pt import driver

EV = driver.HARTREE2EV
run, config, matching, out = sys.argv[1:5]
cfg = json.loads(Path(config).read_text())
mol = gto.M(**cfg['molecule'], verbose=0)
mf = scf.RHF(mol)
mf.conv_tol = 1e-11
mf.kernel()
ref = {'e_hf': mf.e_tot}
for tag, fz in (('ae', None), ('fc', 1)):
    c = cc.CCSD(mf, frozen=fz)
    c.conv_tol = 1e-9
    c.kernel()
    ref[f'ccsd_{tag}'] = c.e_tot
    ref[f'ccsd_t_{tag}'] = c.e_tot + c.ccsd_t()
z = np.load(Path(run) / 'matrices_wick.npz')
S, H, M, en = z['S'], z['H'], z['M'], z['energies']
groups = driver.cc3_groups(matching)
rows = driver.compare_cc3(S, H, M, en, cfg.get('lindep', 1e-7), groups, ['ovl_sym', 'psi'])
res = {'reference': ref, 'models': {}}
for nm in ['ovl_sym', 'psi']:
    e, _, _ = driver.model_roots(nm, S, H, M, en, cfg.get('lindep', 1e-7))
    out_rows = []
    for tag in ('ae', 'fc'):
        egs = ref[f'ccsd_t_{tag}']
        gs_err = (e[0] - egs) * EV
        for r in rows:
            ks = r['models'][nm]['roots']
            eabs = np.mean([e[k] for k in ks])
            exc_err = (eabs - (egs + r['cc3_e'] / EV)) * EV
            out_rows.append({'ref': tag, 'states': r['states'], 'gs_err_eV': gs_err,
                             'exc_abs_err_eV': exc_err, 'd_exc_eV': exc_err - gs_err})
    res['models'][nm] = out_rows
    for tag in ('ae', 'fc'):
        rr = [x for x in out_rows if x['ref'] == tag]
        print(f"{nm:8s} {tag}: GS abs err {rr[0]['gs_err_eV']:+.3f} eV; excited abs err "
              + ' '.join(f"{x['exc_abs_err_eV']:+.3f}" for x in rr), flush=True)
print('ref', ref)
Path(out).write_text(json.dumps(res, indent=1, default=float))
