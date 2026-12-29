# scaled_cc: scaled coupled-cluster reference states (sCC-ref)

This directory holds the code and the raw results behind the sCC-ref manuscript: the state
e^{s(T - T†)}|HF⟩ with RCCSD amplitudes and a global scale s, used as a reference state for phase
estimation and quantum Krylov methods. The manuscript is not in this repository.

- `code/`: experiment scripts `expNN_*.py`, their results `results_expNN_*.json` and logs `log_expNN_*.txt`.
  Run the scripts from inside `code/`.
- `tools/make_tables.py`: regenerates every table and figure of the manuscript from the JSON files in
  `code/`. Run it as `mkdir -p tables figs && python3 make_tables.py`.
- `NOTE_P500.md`: handoff note in Vietnamese. It covers the state of the work, the open tasks, the rules for
  this project and the known pitfalls.

The main scripts are listed below. The note maps every manuscript section to its scripts.

| script | content |
|---|---|
| `exp38_p2.py` | overlap versus system size (H4–H12), HF / UCC s=1 / s* / BCH4 |
| `exp42_molecules.py` | 12-orbital cc-pVDZ active spaces (N2, C2, H2O) |
| `exp45_qiskit.py`, `exp45c_recount.py`, `exp45b_mps.py` | compiled CNOT counts for sCC-ref, LUCJ and MPS |
| `exp46_e2e.py` | end-to-end noisy QKSD at 20–24 qubits |
| `exp48_spa.py`, `exp50_spa_circuit.py` | SPA-OO reference, QCELS phase estimation (needs `pycmf.qcsolver.spa`) |
| `exp52_local.py`, `exp53_e2e_local.py` | pruned sCC-ref in Pipek–Mezey orbitals |
| `exp54_rustiq.py` | CNOT counts with rustiq Pauli-network synthesis |

The CCSD-based results were produced with the system Python (PySCF, Qiskit 2.6.3, ffsim), and SPA-OO with the
pyCMF environment. See section 6 of the note before mixing the two.
