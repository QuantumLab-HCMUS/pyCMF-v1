# Calculations of the pyCMF CPC paper (molecular part)

Input scripts, results (JSON) and logs of every calculation reported in the paper, run with
the code of the `molecules` branch (commits up to 8ec09b8) on a shared workstation.  The
analysis scripts use paths relative to their own location (`python analyze_geom.py` from any
directory); the `pycmf` path stored in some JSON files is a record of the machine used.  The last commit
that changed `src/` before these files is 8ec09b8; an independent driver reproduced the
CH2 OBDH energies on 8ec09b8 and on main 451f3b9 to 3e-11 Eh.  Logs are verbatim except that the machine-specific path prefixes are
replaced by <ROOT> and <TMP>.

| Directory | Paper |
|---|---|
| `geom/` | Table `tab:geom` (bond lengths, cc-pVDZ) |
| `geom_tz/`, `geom_cct2/` | Table `tab:geomtz` (cc-pVTZ, frozen core; CCSD(T)/cc-pVTZ references) |
| `ch2/` | Table `tab:ch2` (geometries in `<METHOD>.json`; tabulated gaps in `ch2_exact.json`, exact mean field) |
| `h2o_fci/` | Figure `fig:h2o` (OBDF along the water stretch, 6-31G); `obdf_cross*`: v[T] - v[T_act] vs v[T_ext] (Section One-body downfolding) |
| `water/` | Table `tab:water` (excited states of water, aug-cc-pVDZ) |
| `acetone/` | Solvatochromic shift (SSPCM) |
| `embed/` | Table `tab:embed` (proton affinity of n-butylamine, projection embedding); `embed_jk.*`: effect of the JK fitting on the whole-molecule affinities |
| `perf/` | Table `tab:perf` and the THC paragraph (n-alkanes); `perf/geom/` holds the structures |
| `logs/` | Logs of the runs above |
| `analyze_*.py` | Scripts that build the tables from the JSON files |
| `ref_prototype/` | Reference data from the separate benchmark with the independent prototype OBMP2 gradient (exact integrals, JAX automatic differentiation): CCSD(T), MP2, OO-MP2 and OBMP2 structures in cc-pVDZ (`results/`), and its drivers `bench_geom.py`, `obmp2_grad.py`; read by `analyze_*.py` |
| `acetone/formaldehyde_1.xyz` | QUEST geometry of formaldehyde (Loos et al.), used by `acetone/df_check.py` |
