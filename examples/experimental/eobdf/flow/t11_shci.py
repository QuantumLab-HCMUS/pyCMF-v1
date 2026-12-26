'''SHCI (Dice) reference for the H6 chain (model system; no core, so all-electron = the eOBDF target).
RHF canonical orbitals, c1, singlet; eps1 schedule, semistochastic PT2, linear extrapolation in
E_PT2 (dice_run.extrapolate).  Reported: E_extrap, spread = |E_extrap - E_tot(last eps1)| + PT2 error.
cc-pVDZ: cross-check against FCI (t7_dz.fci_table); cc-pVTZ: the reference of t11_tz.py.
    python t11_shci.py out.json basis R1,R2,... [eps1,eps1,...]'''
import json
import os
import resource
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get('DICE_RUN_DIR', '.'))   # dir of dice_run.py (Dice SHCI helper)
from dice_run import extrapolate, shci  # noqa: E402
from hchain import chain  # noqa: E402
from t7_dz import fci_table  # noqa: E402

warnings.simplefilter('ignore')
N = 6
SCR = os.environ.get('DICE_SCR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dice_scr'))

if __name__ == '__main__':
    out_path, basis = sys.argv[1], sys.argv[2]
    Rs = [float(x) for x in sys.argv[3].split(',')]
    eps = tuple(float(x) for x in sys.argv[4].split(',')) if len(sys.argv) > 4 else \
        (1e-4, 5e-5, 2e-5, 1e-5)
    ref = fci_table() if basis == 'cc-pvdz' else {}
    nproc = int(os.environ.get('OMP_NUM_THREADS', 2))
    out = json.load(open(out_path)) if os.path.exists(out_path) else []
    done = {(x['basis'], x['R']) for x in out}
    for R in Rs:
        if (basis, R) in done:
            continue
        t0 = time.time()
        mol, hf = chain(N, R, basis)
        runs = shci(hf, (N // 2, N // 2), 1, 0, eps_list=eps, nproc=nproc,
                    workdir='%s/%s_%.4f' % (SCR, basis, R), label='%s R=%.2f' % (basis, R))
        e0, slope = extrapolate(runs)
        spread = abs(e0 - runs[-1][2]) + runs[-1][3]
        res = {'basis': basis, 'R': R, 'nmo': mol.nao, 'RHF': hf.e_tot, 'runs': runs,
               'E_extrap': e0, 'slope': slope, 'spread': spread, 't': time.time() - t0}
        msg = '%s R=%.2f nmo %d E_extrap %.8f +- %.2e mEh-spread %.3f  last E_tot %.8f' % (
            basis, R, mol.nao, e0, spread, spread * 1e3, runs[-1][2])
        if round(R, 4) in ref:
            res['FCI'] = ref[round(R, 4)]
            msg += '  vs FCI: extrap %+.3f last %+.3f mEh' % (
                (e0 - res['FCI']) * 1e3, (runs[-1][2] - res['FCI']) * 1e3)
        res['maxrss_mb'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
        print(msg + '  %.0fs  Dice maxrss %.0f MB/rank' % (res['t'], res['maxrss_mb']), flush=True)
        out.append(res)
        json.dump(out, open(out_path, 'w'), indent=1)
