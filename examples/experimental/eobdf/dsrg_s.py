'''Spin-adapted DSRG-MRPT3 (one-step reference relaxation) at another flow parameter s, for the
s-dependence of the singlet-triplet comparison (requested by commit, 15/12/2026).  Same inputs as
dsrg_run.py, which is not modified; results in <dir>/res_sa_s<S>.json.
    python dsrg_s.py S dsrg/CH2_1A1 [...]'''
import sys

import dsrg_run

if __name__ == '__main__':
    s, dirs = float(sys.argv[1]), sys.argv[2:]
    old = '  dsrg_s               0.5\n'
    assert old in dsrg_run.INPUT
    dsrg_run.INPUT = dsrg_run.INPUT.replace(old, '  dsrg_s               %.4f\n' % s)
    key = 'sa_s%g' % s
    dsrg_run.SOLVER[key] = dsrg_run.SOLVER['sa']
    for d in dirs:
        dsrg_run.run(d, key)
