#!/bin/bash
# Example 4: a benchmark molecule (H2O/cc-pVDZ, 69 O2BMP2 determinants) against CC3.
# --no-qq: only the first-order blocks -> models bare, ovl_sym, pt2_half, pt2_ovl (a few minutes).
# Drop --no-qq for psi/ext (second-order block, longer).
set -e
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
python examples/noci_pt/run_noci_pt.py data/H2O-VDZ/O2B data/H2O-VDZ/input.json ${1:-/tmp/noci_pt_example4} \
       --no-qq --matching data/H2O-VDZ/O2B/matching.json
