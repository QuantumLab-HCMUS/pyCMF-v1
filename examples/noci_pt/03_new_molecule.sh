#!/bin/bash
# Example 3: a new molecule from scratch (H2O/6-31G, small enough for the exact FCI oracle).
#   make_basis.py  -> state-specific O2BMP2 determinants (ground state + 5 channels x 2 spins)
#   oracle_fci.py  -> exact S, H, mu in FCI space and FCI roots (minutes; skip for larger molecules)
#   run_noci_pt.py -> Wick-engine matrices, element-wise check against the oracle, all NOCI models vs FCI
set -e
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
OUT=${1:-/tmp/noci_pt_example3}
python examples/noci_pt/make_basis.py $OUT --atom "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692" \
       --basis 6-31g --method O2B --nchannels 5
python -m pycmf.mol.noci_pt.oracle_fci $OUT $OUT/input.json $OUT --c-os 1.2 --c-ss 0 --fci-cache $OUT/fci.npz
python examples/noci_pt/run_noci_pt.py $OUT $OUT/input.json $OUT/noci_pt --oracle $OUT
