# Changelog

All notable changes to the `pyCMF` project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to Semantic Versioning.

## [1.0.0] - unreleased

Rewrite of the molecular methods on a common core, prepared for publication.

### Changed (OBDH default, 27/12/2026)
* `pycmf.OBDH` / `O2BDH` (and `ROOBDH`, `EmbeddedOBDH`, the excited-state RO
  classes): the default functional is now (a_x, a_c) = (0.5, 0.4) with B88 exchange
  and LYP correlation instead of B2PLYP (0.53, 0.27).  cc-pVTZ bond lengths of 12
  molecules against CCSD(T)/cc-pVTZ (16 bonds): MAE 3.1 mÅ instead of 9.1 mÅ.
  This changes the default results: to reproduce earlier OBDH/O2BDH numbers, pass
  `xc='B2PLYP'`.  `OODH` and the periodic `KOBDH` keep B2PLYP as their default.

### Added (sparse-wavefunction ADAPT-VQE; 27/12/2026, experimental)
* `pycmf.qcsolver.sparse_adapt` (needs numba, optional extra `sparse`): ADAPT-VQE with the state
  stored as a sparse determinant vector (int64 keys, norb <= 31), numba kernels for the ladder
  operators, exp(theta A) by a Taylor series and Slater-Condon H psi (target-driven `sigma_at`).
  Same singlet GSD/SD pools as `qcsolver.adapt`; energies, parameter gradients, pool gradients
  and the OBMP2 (T2) screen importance agree with the state-vector code to 1e-13-1e-15.
  OBDF in three roles: H_OBDF, the T2 operator screen, and the determinant space V selected
  from exp(T2)|HF> (`T2SparseADAPT`, `SpaceADAPT` with space rules t2 / heat-bath / PT2 / proj;
  the state is projected on V after every exponential, so energies stay variational).
  `FastADAPT` adds the T2 screen inside V, local re-optimisation of the last parameters and
  several additions per iteration; `SPARSE_MAX_DET` caps every intermediate vector
  (`TooManyDeterminants`).  Examples in examples/qcsolver/sparse_adapt.

### Changed (qcsolver OBDF-Guide SQD; 27/12/2026)
* `qcsolver/sqd.py` rewritten in vectorised form.  The recovery draws every repaired half
  from P(t|h) = lam1 P_occ + lam2 P_ref computed for all wrong halves and all target strings
  at once (log flip probabilities by matrix products; the reference term depends on t only),
  data rows are integer pairs (alpha, beta), the T.Psi reference is walked with XOR masks and
  the subspace is diagonalised without the 2-RDM, warm-started from the previous Psi together
  with the default lowest-H_DD guess (a warm vector alone can stay in an excited symmetry
  sector).  Same distributions as the loop implementation (checked in the tests); the random
  stream differs, so single runs agree with the reference script only statistically.
  Defaults follow the December 2026 production runs (`ref0='hf'`).
* `prior_trust=0` removes the reference from both phases ('pt1np': recovery by the
  occupancies only).
* `hamstring_sqd`: CIPSI-EN-SQD of Ham et al. (seed by original SQD, broad expansion,
  EN selection with forced singles; optional scan of decreasing EN cut-offs).
* Example `examples/qcsolver/obdf_guide_sqd.py`: 2-phase variants, original SQD, Hamstring
  and SCI on the same H_OBDF, data and seeds, with D/D_FCI and E_SCI at the same D.

### Added (RO excited-state gradients, THC-Laplace; 26/12/2026, experimental)
* `pycmf.grad.roexcited`: analytic nuclear gradients (density fitting, all electrons) of
  high-spin RO-OBMP2 / RO-O2BMP2 and ES-RO-OBMP2 / ES-RO-OBDH (`ROGradients`, also
  `ROOBMP2.nuc_grad_method()`), and of the open-shell singlet ROSS-OBMP2 / ROSS-OBDH
  (`ROSSGradients`, `ROSSOBMP2.nuc_grad_method()`): the Lagrangian of `pycmf.grad.Gradients`
  with the RO (Roothaan effective Fock) and ROSS (E_S = 2 E_M - E_T on common orbitals)
  orbital conditions.  Checked against central finite differences (1e-9-1e-8 Eh/Bohr for
  CH2 3B1, H2O triplet and ROSS singlets, OB and O2B; double hybrids on a fixed DFT grid) and
  the ROHF limit against PySCF (5e-9).  Not supported: frozen core, freeze_pairs/freeze_virt,
  Laplace, DFT grid response.  `_Correlation(internal=...)` holds one opposite-spin amplitude
  at zero (the internal amplitude of the ROSS mixed determinant).
* `ROSSOBMP2(pq_condition='fbar')`: the p-q rotation fixed by Fbar_pq = 0.  With the default
  (`'frozen'`) only the p-q element of each Roothaan step is dropped; where symmetry allows
  p-q mixing, p and q still mix through the other orbitals and the result depends on the start
  orbitals (HCHO S1 at a C1 geometry, cc-pVDZ: E_S spread 5.5e-4 Eh over start rotations of
  +-0.05 rad; 6e-12 Eh with 'fbar'), so E_S(R) is not smooth and geometry optimizations stall.
  'fbar' equals 'frozen' where symmetry forbids the mixing and is the setting for gradients.
* `examples/experimental/excited_geomopt.py`: excited-state geometry optimization (geomeTRIC)
  with ROSS ('fbar') / ES-RO, the particle followed by projection from step to step.
* `laplace='thc'` (`mol/thc_laplace.py`): O2BMP2 (c_ss = 0) correlation potential with
  Laplace denominators and tensor-hypercontracted integrals (`thc.THC`, `laplace_thc_c`
  points per basis function, default 8): O(n_q^2 (N_P^3 + N_P^2 N)) per cycle, no array of size
  o*v times a rank.  Equal to the DF-Laplace code run with the three-index tensor the factors
  represent (tests/test_thc_laplace.py); the THC error is that of the integrals (nitroaniline
  1A1 CT, aug-cc-pVDZ, c = 6: excitation energy within 0.003 eV of the amplitude path).
  Slower than the amplitude path for small systems (about 3x at 284 basis functions).
  Example `examples/experimental/thc_laplace_energy.py`.

### Changed (speed, 26/12/2026)
* `qcsolver.adapt`: the pool and its sector matrices are built once per (pool, norb,
  nelec) and reused (`pool_matrices`; OO-ADAPT rebuilt them at every CASSCF call), all
  pool gradients come from one stacked sparse product, and the ansatz exponentials use
  `expmv` (scaled Taylor series with a cached 1-norm and a direct CSR product) instead of
  `expm_multiply`.  Same algorithm and measurement counts; CH2/cc-pVDZ (6e,6o) OO-ADAPT +
  OBDF in 182 s instead of 1308 s (both timed under cProfile), energies equal to
  round-off.
* `qcsolver.oo_adapt.OOADAPTOBDF`: `oo_check` runs CASSCF with the exact solver from the
  same orbitals and warns when the ADAPT orbital step ends on a different solution or
  above it; `oo_converged` records the convergence of the orbital step.
* `bch.second_order`: for opposite-spin blocks (tbar = t: O2BMP2, O2BDH and their
  restricted forms) with a symmetric Fock matrix, the F_vv transform of the amplitudes is
  computed once instead of twice per block, and the symmetric products r_occ, r_vir and
  `_right_oo(t, t)` use dsyrk (half the GEMM work, one transposed copy instead of two).
  Same results (tests/test_bch_fast.py against the einsum form, 1e-12; O2BDH S0 of a
  16-atom molecule/cc-pVDZ unchanged to 1e-10 Eh), 8-12 % less time per O2BDH cycle.

### Added (analytic gradients, 25/12/2026)
* `nuc_grad_method()` (`pycmf.grad.Gradients`): analytic nuclear gradient of R/U OBMP2,
  O2BMP2, OBDH and O2BDH with density fitting in the correlation part.  Lagrangian of the
  non-variational equations (fbar diagonal, its diagonal equal to the orbital energies of the
  amplitudes), Z-vector equations by GMRES; the derivatives of the correlation potential with
  respect to the DF tensor, the HF Fock matrix and the orbital energies are the hand-written
  adjoint of the BCH working equations (no automatic differentiation).  `as_scanner()` for the
  PySCF geometry optimisers.  Checked: adjoint against automatic differentiation (1e-14),
  gradient against finite differences (1e-9 Eh/Bohr; double hybrids on a fixed grid), HF and
  hybrid-DFT limits against PySCF (1e-8).  Example `examples/09-gradient.py`, tests
  `tests/test_grad.py`.
* `OBMP2Base.reset(mol)` drops the cached integrals and intermediates.

### Changed (speed and memory, 24/12/2026)
* OBMP2 family: the amplitudes of the previous cycle are released before the next build;
  restricted c_ss = c_os shares one array for the same- and opposite-spin blocks; the
  second-order BCH term works in chunks of the first occupied index (200 MB temporaries)
  instead of full-size Fock-transformed copies; the DF first-order term reads the AO
  three-index tensor once for both spin channels.  Energies unchanged to 1e-10 Eh;
  C4H10/cc-pVDZ DF peak 350 -> 280 MB (RHF), 395 -> 339 MB (UHF).
* OBDF: v[T_act] of the default active space from the sliced active amplitudes (one
  full-space potential per build instead of two).
* OO-DH: the naux v^2 B_vv factors are no longer stored (AO-driven contraction).
* NOCI: the same-spin two-electron term of a determinant pair from one density
  M = sum_i Q_i / sigma_i (n_occ-fold fewer J/K builds); small and zero singular values
  are treated without division.
* FNO: active-space first-order term, rotated DF factors, `fno_dv`, `fno_final_full`.

### Fixed (24/12/2026)
* MOM-UHF determinants (`excited.mom_excitation`, `mom_triplet`, `mom_configuration`) and
  the `make_basis` workers dropped the density fitting of the reference: a DF ground state
  was combined with exact-integral excited states.  They now share the DF object.
* `roexcited.build_roobdf`, `build_ross_obdf`: core potential and (tu|vw) from exact AO
  integrals and hcore without ECP, also on DF runs.  They now use the integrals of the
  dressing (DF closed-shell RO-OBDF = OBDF to 1e-12 Eh).
* KOBDF: the active-space potential follows the little-group rule of the full potential
  when the frozen set or the active window cuts a degenerate level.
* CI: the Python 3.9 job runs on ubuntu-24.04.

### Added (NOCI configurations)
* Multi-configuration NOCI bases: doubles, Ms = 1 triplets, core and charge-transfer
  channels (`excited.mom_configuration`, `double_configurations`, `select_core_channels`,
  `select_ct_channels`; `make_basis(configurations=..., include_gs=...)`).

### Added (excited states: SGM solver, state-specific PCM, Laplace for non-Aufbau states)
* `solver='sgm'` (OBMP2 family, experimental; `pycmf.core.sgm`): Newton-Krylov solution of the
  correlated Fock equations R = (Fbar_pq, Fbar_pp - e_p) = 0 with a backtracking line search on
  1/2 |R|^2, the square-gradient idea of Hait and Head-Gordon (JCTC 16, 1699 (2020)) for
  equations that are not the gradient of an energy.  J v by forward differences (one build per
  Krylov vector), right-preconditioned GMRES with the diagonal model e_p - e_q.  The occupied
  space of the start is kept; no MOM/IMOM reassignment.  Same energies as DIIS to 1e-11 Ha
  (R/U OBMP2, OBDH, valence, Rydberg and O1s-hole determinants of H2O); 2-3 times the time of
  DIIS where DIIS converges.  It needs a start close to the solution and does not repair a
  wrong starting determinant.  H2S 1A2 (n->3p)/aug-cc-pVTZ of QUEST, broken-symmetry
  UOBMP2: from the MOM-UHF start DIIS does not converge and SGM converges to a
  state at 9.9 eV; from a start built from the converged triplet (alpha loses, beta gains the
  hole orbital) DIIS/IMOM converges (Yamaguchi 6.26 eV, TBE 6.18) while SGM wanders to
  13.7 eV.  Use it as a finisher near convergence, not as a robust start.
* `pycmf.mol.solvation.SSPCM` (experimental): state-specific PCM (C-PCM, IEF-PCM, COSMO,
  SS(V)PE of PySCF) for all `OBMP2Base` methods, `mp.with_solvent = SSPCM(mol, ...)`.  The
  reaction field of the determinant density is a one-body operator in every Fock matrix,
  including that of the amplitude equations.  Modes: `equilibrium`; `nonequilibrium` (vertical
  transitions: slow charges frozen at the reference state, fast charges with eps_optical,
  Marcus/Pekar partition); `frozen` plus `ptss()` (perturbative state-specific).  Checked: HF
  and hybrid limits equal PySCF's RHF/RKS-PCM to 1e-14 Ha; v_sol is the derivative of the
  solvation energy (finite differences, 1e-13); non-equilibrium = equilibrium at the reference
  density and for eps_optical = eps.
* Laplace-DF (`laplace=True`) for non-Aufbau determinants with denominators of either sign
  (core holes): `laplace_split` (default: automatic when min |D| < 0.01 Eh).  The amplitudes
  that contain a "special" orbital (virtual below the highest occupied, or occupied above the
  lowest virtual, whichever touches fewer pairs; `laplace.special_pairs`) are built explicitly
  and enter the factorised contractions as extra points of weight 1; the quadrature covers the
  other pairs, which all have negative denominators.  Exact: H2O O1s->LUMO, HOMO->LUMO with the
  amplitude path to 2e-10 Ha (BCH 1 and 2, natural auxiliary functions, frozen core).
  Unrestricted references only.

### Fixed (frozen natural virtuals, OBMP2 family)
* The frozen-virtual energy (`fno_correct=True`) used c E2(MP2) for amplitudes scaled by c.
  Through the second-order BCH term the OBMP2 functional gives c (2 - c) E2(MP2), so for
  O2BMP2/O2BDH the correction was 1/(2 - c) too large: 1.25 at c_os = 1.2, 3.3 at 1.7.
  At fixed orbitals the correction is now exactly the energy lost by the truncation, for any
  c_os, c_ss and frozen core (`tests/test_active.py`).  Results with c = 1 (OBMP2, OBDH) and
  OO-DH are unchanged.

### Added (frozen natural virtuals built once)
* `fno_rebuild` (OBMP2 family; default 1 = rebuild in every cycle, as before): 0 builds the
  natural virtuals only in the first cycle, k > 1 every k-th cycle.  Between rebuilds, the kept
  NOs (AO coefficients) are projected onto the current virtual space, and the full-space
  density pass is skipped.  The frozen-virtual energy is recomputed once at the final orbitals.
  A rebuild is triggered when the projection keeps less than `1 - fno_proj_tol` (1e-2).
  Error against rebuilding in every cycle is 1e-5 Ha (C2H6, C4H10, C8H18).
  Measured speedups over the full space (RHF O2BMP2 c_os 1.2):
  * C8H18/cc-pVDZ, 1e-3 (71/169 virtuals): 1.51 (rebuild every cycle 0.86);
  * C4H10/cc-pVTZ, 1e-4 (109 kept): 1.32;
  * at 1e-4 (cc-pVDZ) and 1e-5 (cc-pVTZ), where about 88 % of the virtuals are kept, the
    speedup is 0.8-0.9.
  The cost floor per cycle is the HF exchange and the full-row first-order term, which FNO does
  not reduce.

### Added (OO-DH / SOS-OOMP2: frozen core and frozen natural virtuals)
* `OODH(..., frozen=n)`: the frozen core is defined by the constraint that the core-active block
  of the Kohn-Sham Fock matrix vanishes.  Its multiplier (z-vector, closed form in the
  semicanonical core and active blocks) enters gamma, so the orbital gradient is exact.  This
  is checked against finite differences for exact and DF integrals, and for the amplitude and
  Laplace paths.  The Laplace path (`laplace=True`) supports the frozen core.
* `OODH(..., fno_thresh=... | fno_nvir=...)` on the amplitude path: the virtual natural orbitals
  are rebuilt in every cycle from the full-space MP2 density, one occupied orbital at a time.
  The kept count is fixed in the first cycle, and E2 is corrected by dE2.  For H2O/cc-pVDZ
  keeping 9 of 19 virtuals, the error is 5e-6 Ha (7e-3 Ha uncorrected).  The NO partition is
  not differentiated, so the orbital gradient is that of the fixed partition.
  The amplitude path now builds the gradient intermediates through DF factors, so no
  o v^3 array is formed.
  Not available: FNO with laplace=True (the natural orbitals would cost as much as the full
  Laplace Lagrangian), and solver='gdm' with frozen core or FNO.

### Added (frozen core and frozen natural virtuals)
* Real frozen core: with `frozen` set, the amplitudes are stored only over the active
  occupied orbitals (`mol/active.py`), so memory and time now drop.  The correlation
  potential is rebuilt in the full space; it equals the previous masked result to 1e-10.
* Frozen natural virtuals (`fno_thresh`, `fno_nvir`, `fno_correct`): virtual NOs of
  the unrelaxed second-order density, batched over the occupied orbitals.  The number
  kept is fixed in the first cycle, and the dropped part is corrected by
  dE2 = E2(full) - E2(active).  This covers R/U OBMP2, O2BMP2, OBDH, O2BDH and MOM
  excited states, ROOBMP2/ROOBDH and ES-RO, and ROSS.  For RO, one virtual space is
  shared by both spins and the open orbitals are kept active.  For ROSS, the virtuals
  of the excluded internal amplitude are kept active.
  Not available: the Laplace path and the W/LCCD amplitudes (these raise
  NotImplementedError).  For OO-DH see the section above.
* Examples: `examples/07-frozen_fno.py` (CH2 singlet-triplet gap with OBMP2, O2BMP2, OBDH
  and O2BDH; frozen core changes the cc-pVTZ gap by 0.1-0.4 kcal/mol, FNO 1e-5 by at most
  0.04 kcal/mol) and `examples/experimental/oodh_frozen_fno.py` (SOS-OOMP2).

### Added (RO-OBLCCD, experimental)
* `ROOBLCCD` (high-spin ground state), `ESROOBLCCD` (high-spin non-Aufbau configurations)
  and `ROSSOBLCCD` (open-shell singlet, E_S = 2E_M - E_T): stationary (LCCD) amplitudes on
  common restricted open-shell orbitals.  In ROSS the internal amplitude
  (p_a, q_b) -> (q_a, p_b) of the mixed determinant is kept at zero inside the LCCD
  solver (`lccd.solve(exclude=...)`).  Without the exclusion the internal amplitude grows
  to about 2.4 and the singlet does not converge; with it, water HOMO -> LUMO 8.27 eV
  (EOM-CCSD 8.18 eV, cc-pVDZ).
  Closed-shell `ROOBLCCD` equals `OBLCCD`.  The W term is enabled per class (`_w_ok`), not
  for subclasses (double hybrids).  Tests `test_lccd_restricted_open_shell`, `test_lccd`.

### Fixed (k-point quasiparticle step)
* `pbc.kqp.self_energy` refuses a reference without a gap between the occupied and the
  virtual orbital energies (ValueError before any integrals), instead of failing inside the
  spline of a reversed frequency grid; the pole-free window of the dynamic equation also
  assumed a positive gap.  Seen on an unconverged LiF reference.  Test
  `test_self_energy_needs_a_gap`.

### Added (spin-pure RO excited states, `pycmf.mol.roexcited`, experimental)
* `ROSSOBMP2` / `ROSSOBDH`: restricted open-shell singlet (ROKS sum rule E_S = 2E_M - E_T on
  common orbitals, internal amplitude excluded, IMOM block assignment, DIIS; restart from
  given orbitals with `kernel(C0)`).
* `ESROOBMP2` / `ESROOBDH`: high-spin RO-OBMP2/OBDH for non-Aufbau configurations with IMOM
  occupations (triplets; closed-shell doubles with `freeze_pairs`); `configuration()`.
* RO-OBDF for these states: `build_roobdf`, `build_ross_obdf` (spin-free dressing),
  `solve_cas`, `pick_root`; second-order spin-polarization corrections `es_correction`,
  `ross_correction`.
* Unrestricted counterparts: `uobdf_state` (U-OBDF on a state-specific UOBMP2/UOBDH
  solution), `triplet_starts` (RHF and broken-symmetry starts of the M_S = 1 triplet),
  `bs_pair_overlap`, `yamaguchi`.
* Taken from the QUEST benchmark scripts (reproduced to 1e-12 Ha); tests
  `tests/test_roexcited.py`, example `examples/experimental/ro_excited.py`, manual section
  "Experimental: spin-pure excited states with restricted open-shell orbitals".

### Added (OBLCCD, experimental)
* `pycmf.mol.obmp2.OBLCCD(mf)` (`amplitudes='lccd'`, `c_w=1`): OBMP2+W with amplitudes that
  make the energy functional stationary in the amplitudes. It is not stationary in the
  orbitals: they satisfy fbar_ia = 0, a Brueckner-like condition.
  Energies lie above orbital-optimized LCCD (OLCCD), by 0.01 mEh on average for 30 neutral
  near-equilibrium cases and by up to 0.10 mEh for open shells in 79 cases (docs/theory.md).
* O(N^5) evaluation of the W terms with DF and one-sided THC (`w_alg='thc'`, `c_thc`).
* `ip_2h1p()`: ionization potentials in the 1h + 2h1p space, O(N^5) per iteration.

### Added (OBMP2+W, experimental)
* `pycmf.mol.obmp2.OBMP2W(mf, c_w=1.)`, attribute `c_w` (default 0: OBMP2 unchanged):
  1/2 [[W,A],A]_1 in the correlation potential (`pycmf.mol.bch_w`), restricted and
  unrestricted, exact or DF integrals.  First cycle from HF = MP3.  Checked against the
  operators in Fock space (`tests/test_obmp2w.py`).  O(N^6), small systems only.

### Added (NOCI with first-order T2 states, `pycmf.mol.noci_pt`, transition-dipoles project)
* NOCI over the basis Psi_I = Phi_I + T_I Phi_I, T_I the first-order OBMP2/O2BMP2 amplitude
  of each state.  Exact S/H/mu over the 2N x 2N [P | Q] space through a generalized Wick
  engine; zero-overlap pairs by analytic continuation on a circle.  Models bare, ovl_sym
  (= current `noci`), pt2_half, pt2_ovl, psi_mu1, psi, ext, psi_norm; `exp_fci` checks
  against exact e^{T - T^dag} Phi in the FCI space.  59 tests on BH/cc-pVDZ and H2O/6-31G
  against an FCI oracle (`tests/noci_pt`), examples and analysis scripts in
  `examples/noci_pt`, theory note in `docs/noci_pt`.
### Added (qcsolver OO-ADAPT + OBDF, branch qcsolver-oo-adapt-obdf)
* `qcsolver/oo_adapt.py`: orbital-optimised ADAPT-VQE on the bare Hamiltonian, then one
  OBDF downfolding at the OO orbitals and ADAPT-VQE on H_OBDF (`OOADAPTOBDF`).
  `ADAPTCASSolver` is a PySCF CASSCF active-space solver that runs ADAPT-VQE (RDMs of the
  ADAPT state; no classical CI response in the micro iterations).  `obdf_at_orbitals`
  canonicalises given orbitals with the OBMP2 F-bar inside [core | act-occ | act-vir | ext]
  per spin and builds OBDF once (ROBDF for closed shells, UOBDF for ROHF/UHF);
  `active_integrals` expresses an unrestricted OBDF active Hamiltonian in common active
  orbitals (spin-dependent h1, bare h2).  H4/6-31G CAS(4,4): OO-ADAPT = CASSCF to 2e-9 Ha.
* `ADAPTVQE`: high-spin open shells (n_alpha > n_beta) with the GSD pool and gradient
  selection, and spin-dependent h1 of shape (2, n, n) (state kept spin pure; `e_fci` is the
  unconstrained exact energy).  `sector_to_civec`; the final state is saved as `psi`.
* Examples `examples/qcsolver/oo_adapt_obdf_h4.py` (OBDF screening on H_OBDF) and
  `examples/qcsolver/st_gap_oo_adapt_obdf.py` (AH2 singlet-triplet gaps, cc-pVDZ CAS(6,6);
  CH2 gap 11.80 kcal/mol with OO-ADAPT + OBDF vs 11.68 frozen-core FCI, 13.15 NEVPT2).

### Added (qcsolver ADAPT-VQE, branch adapt-symorb)
* `ADAPTVQE(orbitals='sym'|'nosym')`: solve the OBDF Hamiltonian in the symmetry-adapted
  OBMP2 orbitals (Loewdin projection; OBMP2 mixes degenerate pairs such as the pi orbitals
  of N2) or in the symmetry-adapted OBMP2 natural orbitals.  `orbsym='auto'` then takes the
  point-group labels of the rotated orbitals, and the OBDF screening state is rotated
  exactly (`rotate_sector_state`).  New helpers `symmetrize_active`,
  `active_orbital_rotation`.  Matches the research code (obdf/adapt_select) on N2/cc-pVDZ
  CAS(6,6) to 1e-13 in the integrals.

### Changed (performance and convergence of OBMP2/OBDH, branch perf-obdh)
* `bch.second_order`/`first_order`: every contraction is a GEMM on the stored amplitude
  arrays.  The (beta, alpha) partner of an opposite-spin block is no longer transposed in
  memory, and the same- and opposite-spin blocks of a restricted reference are contracted in
  one pass (all terms are bilinear: tbar_eff = (1 + r^2) t_os - r^2 t_os^T, r = c_ss/c_os).
  `amplitudes.Block` records these relations; plain 4-tuples (e.g. `restrict_to_active`) take
  the generic path.  Identical to the einsum form to 1e-12 (tests/test_bch_fast.py).
* `DFInts.first_order_from_m`: the general-index terms go through the AO basis, one GEMM per
  auxiliary chunk, instead of two AO->MO transformations per cycle.
* OBDH/O2BDH/ROOBDH: J and K are computed once per cycle and shared by the HF and the
  Kohn-Sham parts (global hybrids without NLC and the standard PySCF potentials; otherwise
  PySCF's `get_veff` is called as before).
* Amplitude denominators are divided in place (no O(o^2 v^2) denominator array).
* One cycle, n-alkanes/cc-pVTZ, DF, 8 threads: R-OBDH 2.0-2.5x, U-OBDH 1.6-2.2x faster.

### Added
* `fock_shift` (level shift of the virtual orbitals in the orbital update, applied in the
  cycles without DIIS) and `diis_start_grad` (DIIS starts once |f_ov| is below it).  The
  converged solution does not depend on them.  `fock_shift=0.3, diis_start_grad=1e-2` on the
  SIE4x4 R_DL points (OBDH, aug-cc-pVDZ/TZ): 13-23 cycles instead of 58-352, same solution;
  on ordinary molecules about the same number of cycles as DIIS.  Defaults unchanged.
  Note: the OBDH equations can have several solutions close in energy; which one DIIS
  reaches depends on its settings (H2+...He R_DL/aug-cc-pVDZ: -3.43840, -3.39080 or
  -3.38948 Eh for DIIS spaces 8, 16 and start cycle 5).  Several starting points are still
  needed to find the lowest one.
* `solver='gdm'` (`pycmf.core.gdm`): geometric direct minimisation (Van Voorhis and
  Head-Gordon, Mol. Phys. 100, 1713 (2002)) for methods whose energy is variational in the
  orbitals, i.e. OO-DH: geodesic steps exp(K), L-BFGS with the history transported to the
  new orbital frame, preconditioner 2(e_a - e_i), trust radius and backtracking on E.
  HF at 2.1 A (aug-cc-pVDZ, OO-DH(0.5,0.4)): 16 steps, where DIIS did not converge.
  Refused for OBMP2/OBDH: their energy is not stationary at the solution (finite-difference
  dE/dkappa ~ 1e-3 where |f_ov| ~ 1e-8), so a minimiser of E converges elsewhere.
* `docs/solvers.md`: which solver to use, multiple OBDH solutions, the open He2+ OO-DH case.

### Added
* Ziegler sum rule for open-shell singlets (`pycmf.mol.excited`, experimental):
  `mom_triplet` (MOM-UHF Ms = 1 determinant: beta electron removed from the hole, alpha
  electron added to the particle), `ziegler_singlet` (E_S = 2 E_mix - E_T) and the driver
  `ziegler(mf_gs, channels, method=None)`, which optimizes the Ms = 0 and Ms = 1
  determinants of every channel state-specifically. Water/6-31G, 4 channels: triplets and
  singlets within 0.11-0.25 eV of spin- and symmetry-resolved full CI; H2O, CH2 and BH
  (14 states): mean absolute error 0.19 eV. Equal to an independent script with
  symmetry-adapted orbitals to 1e-4 eV.
* OBDF-VQE experiments in `examples/experimental/` (need openfermion, `pip install pycmf[qc]`;
  import them with that folder on `sys.path`): `obdf_vqe_scf.py` (OBDF-VQE fed back into the
  OBMP2 correlated Fock matrix through the VQE cumulant), `oo_obdf.py` + `oo_obdf_vqe.py`
  (orbital-optimised OBDF with a UCCSD-VQE active solver, `frozen` and `full` levels) and
  `sc_obdf_vqe.py` (SC-OBDF: CASSCF on h + v_ext with a VQE fcisolver; B1 frozen v_ext,
  B2 dressing rebuilt at the current orbitals with F-bar orbital energies and a fixed gauge).
  Checks: single-shot = `OBDF` (4e-16 Ha), no dressing = CASSCF (3e-10 Ha), full active = FCI.
  E_OBDF is not variational: away from the OBMP2 orbitals (OO, B1, B2) it can fall below FCI
  (H4/cc-pVDZ CAS(4,4), B2: -2 to -8 mHa for 1.4-3.0 A; B1 below FCI at every distance).
* `pycmf.pbc.KOBDH`, `KO2BDH` (experimental): periodic one-body double hybrids,
  fbar = f_KS + a_c v_OBMP2 with the k-point correlation potential; KS part from PySCF's
  KNumInt, HF exchange from the integral pass. `self_energy()` is scaled by a_c for
  IPEA-KOBDH. KOBMP2.build has a `get_reference` hook (HF Fock, energy, weight 1).
* k-point OBMP2: the sum over kb is reduced by the little group of kj (`little_group`,
  default True; exact to the symmetry of the integrals); AO→MO transformations of
  `KDFInts` as matrix products. Diamond gth-dzvp 3×3×3, converged: 111 s → 63 s.
* `pycmf.qcsolver` (optional, `pip install pycmf[qc]`: openfermion, qiskit, qiskit-aer;
  qiskit-ibm-runtime for TREX + ZNE): Jordan-Wigner mapping of a restricted OBDF active
  space, particle-conserving A-gate HEA (paired and brick-layer), CASCI-guided qubit
  ordering, ideal/noisy/TREX+ZNE estimators and a `VQE` driver.  The ideal VQE reproduces
  the OBDF CASCI energy for H2/6-31G; the A gates between alpha and beta qubits conserve
  the particle number but not S_z.
* `pycmf.qcsolver.pair`, `pycmf.qcsolver.spa`: separable pair approximation (SPA) for
  OBDF active spaces.  Pair (hard-core boson) encoding of the seniority-zero Hamiltonian
  (one qubit per orbital, three measurement groups), SPA circuits in the pair encoding
  (one CNOT per pair) and in Jordan-Wigner form (three CNOTs per pair), pair RDMs from Pauli
  expectation values, active-space orbital optimisation by alternating VQE and orbital steps
  (`SPAOO`, multistart because the symmetric natural orbitals are a stationary point), OBDF on
  OBMP2 natural orbitals with symmetry-adapted active-space selection (`obdf_active_space`).
  `estimator.PauliEstimator`: ideal or density-matrix expectation values of Pauli lists with
  readout correction and CNOT-folding ZNE.  Checks: pair Hamiltonian = seniority-zero block of
  FCI, pair and JW circuits give the same energy, analytic orbital gradient, SPA-OO of H4/6-31G
  equal to a joint (angles + rotations) minimisation, one pair (HF, CAS(2,2)) exact.
  `examples/qcsolver/`: ideal and noisy dissociation curves of H4, H2O and HF, noise-strength scan.
* `qcsolver.spa.pair_orbitals`: OBMP2 natural orbitals of the active occupied and virtual
  blocks and their Boys-localized form (LNO) as fixed SPA orbitals or as the start of SPA-OO
  (one start instead of twelve; the pairs are chosen in the starting orbitals).
  `qcsolver.spa.bare_integrals`: undressed active-space Hamiltonian in the OBDF orbitals, to
  separate the OBDF (external correlation) shift from the ansatz error.
  `PauliEstimator.ncircuits` / `SPAOO.ncircuits`: circuit executions.
  `qcsolver.pair.spa_energy`: classical SPA energy (the SPA state is a product of two-qubit
  states in the pair encoding); `spa_pairing(method='best')` / `SPAOO.pairing = 'best'`:
  lowest SPA energy over all pair assignments (the perturbative weights pick wrong pi pairs
  in stretched N2).  SPA in LNOs is within 0.1-6 mHa of SPA-OO for H4, H6, H2O and BeH2
  near equilibrium; LNOs fail for N2 and for stretched BeH2, where SPA-OO from one start
  also stops in a local minimum.
  `examples/qcsolver/spa_lno_oo.py`, `plot_lno_oo.py`: SPA(NO), SPA(LNO), SPA-OO, ideal and
  noisy (exact probabilities and finite shots), for H4, H6, LiH, HF, BeH2, H2O and N2.
* `pycmf.qcsolver.ADAPTVQE` (`qcsolver/adapt.py`): ADAPT-VQE on a closed-shell OBDF active
  space with singlet spin-adapted SD and GSD pools, all matrices restricted to the
  (n_alpha, n_beta) sector, and operator selection by gradient (`grad`), by the two-level
  model with exact H_kk (`exact`) or H_kk ~ 2 N d_eps from the active Fock matrix (`fock`),
  or by the legacy g^2/|d_eps| score (`proj1`); optional Spearman rank diagnostics.
  Port of the ADAPT_VQE scripts of the group: H6/6-31G, r = 1.0 A, CAS(6,6) reproduces their
  operator sequence, gradient norms and energies (6e-9 Ha, the OBMP2 convergence of the old
  run), about 10x faster.  Example: `examples/experimental/adapt_vqe_hkk.py`.
* OBDF-Guide SQD (`qcsolver/sqd.py`, needs `qiskit-addon-sqd`): two-phase sample-based
  quantum diagonalisation with configuration recovery guided by the OBMP2 amplitudes of the
  OBDF Hamiltonian (T1/T2 reference rebuilt on Psi) and a phase-II stir channel with
  certainty from the reference (`phase2='prior'`) or a 2x2 first-order estimate on the
  selected-CI candidate space (`'pt1'`); also the original SQD baseline (`sqd_baseline`),
  a selected-CI scan and same-D comparison.  Port of the reference script of the group
  (`make_two_phase_inferred_sqd`): identical energies and subspace dimensions at every
  iteration with the same data and seed (H6/cc-pVDZ, 10 and 14 active orbitals).
  `qcsolver/lucj.py` (needs `ffsim`): HF + LUCJ circuit from CCSD amplitudes of the active
  Hamiltonian, ladder layout, depolarising + readout noise model and Aer sampling.
  ffsim needs Python >= 3.9.8 (3.9.7 breaks its dataclass/Protocol classes).
* Electronic g-tensor (`OBMP2.g_tensor`, `pycmf.properties.gtensor`): RMC, one-electron
  DSO and coupled-perturbed PSO with 1e or SOMF spin-orbit operators; rotationally
  covariant, Breit limit for the H atom, coupled PSO checked against complex GHF.
* `pycmf.properties.cpobmp2` (experimental): coupled-perturbed OBMP2 for imaginary
  perturbations, level (B) (HF exchange kernel with the correlated Fock matrices) for UOBMP2
  and RO-OBMP2 (one rotation for both spins on the closed/open/virtual blocks, Roothaan
  conditions). `g_tensor` uses it for both references and accepts UHF/ROHF objects (HF limit).
  Checks: interchange theorem at the HF limit (UHF and ROHF), CP-ROHF = complex-ROHF finite
  field (2e-4), UHF = ROHF without beta electrons, rotation covariance of RO-OBMP2, UHF/cc-pVDZ
  H2O+ PSO and RMC against ORCA 4.1 (2 ppm after the g_e/2 factor of ORCA). Level (C)
  (response of the correlation potential and amplitudes) is not implemented.
* `noci.make_basis`: `nproc` runs the excited branches in separate Python processes
  (returned as `Determinant`; no `__main__` guard needed); `accept_grad` (default 1e-5) keeps branches that stall at
  |F_ov| just above `conv_tol_grad` (1e-5 changes the NOCI excitation energies of H2O and
  CH2O/cc-pVDZ by at most 3e-5 eV); `make_basis.report` gives status, |F_ov| and drift from
  the channel of every branch. `NOCI.build` warns about nearly identical determinants
  (`duplicate_overlap`).
* `ROO2BMP2` in `pycmf.mol.roobmp2` (experimental): spin-opposite-scaled RO-OBMP2
  (`ROO2BMP2(mf, c_os=...)` returns an `ROOBMP2`, like `O2BMP2`; only opposite-spin
  amplitudes); the determinant stays a spin eigenfunction. For a closed shell it reproduces O2BMP2 (1e-11 Ha, BCH orders 1 and 2, with
  and without frozen core); the open-shell regression values (OH, CH2, NH2; 6-31G,
  c_os = 1.2) agree to 4e-14 Ha with the separate implementation of the optimize/memory-speed
  branch.
* Frozen core for molecules (OBMP2, O2BMP2, OBDH, RO-OBMP2): `frozen=n` removes the n lowest
  occupied orbitals of each spin channel from the amplitudes; as in `KOBMP2` they are still
  relaxed by the correlated Fock operator. Checks: first cycle = PySCF frozen-core MP2 (RHF,
  UHF, DF-UHF); first OBDH cycle = B2PLYP with frozen-core MP2; converged energies equal
  Gamma-point KOBMP2 with the same frozen set. Frozen core changes the model, not the cost.
  OO-DH and OBDF raise `NotImplementedError`. `frozen='auto'` takes PySCF's chemical core
  (`pyscf.data.elements.chemcore`, ECPs included).
* `pycmf.mol.laplace` (experimental): Laplace-transformed DF opposite-spin energy E_OS for fixed
  orbitals, without the (ia|jb) tensor (N_aux x N_aux intermediates); with the default 10 points
  it equals PySCF DF-MP2 `e_corr_os` to 1e-7 Ha (H2O, OH).
* `laplace.laplace_quadrature` is a minimax quadrature: the exponents are fitted by variable
  projection (weights from linear least squares) from the best of a few logarithmically spaced
  starts, then a Remez exchange makes the relative error equioscillate at 2n+1 points. On
  [1, 42] the max relative error with 6, 8 and 10 points is 9e-5, 2e-6 and 5e-8, against 2e-4,
  3e-5 and 8e-6 for the least-squares fit of the optimize/memory-speed branch, which also
  depended on the SciPy version. For six waters/cc-pVDZ, 8 points give the O2BMP2 energy to
  1e-7 Ha (the former 10 points: 1.6e-7 Ha) and 10 points to 1e-8 Ha.
* O2BMP2 `laplace=True` (experimental; DF and `c_ss=0` only; `laplace_nquad`, default 8):
  the self-consistent loop builds the correlation potential from Laplace-transformed
  denominators (`laplace.correlation_potential`) without forming the amplitudes,
  O(n_q^2 N_aux^2 o v) per cycle instead of O(N_aux o^2 v^2 + o^2 v^3). RHF, UHF, ROO2BMP2,
  O2BDH, frozen core, level shift and BCH order 1 give the amplitude-based results to 1e-7 Ha
  (energies, orbital energies and correlated 1-RDM). It is not faster than the amplitudes for
  the sizes tested: the n_q^2 comes from the second-order terms, which contract two amplitudes
  through the HF Fock matrix, and that matrix is not diagonal in the orbitals whose energies
  enter the denominators. The FLOP ratio to the amplitude path is about 4 n_q^2 N_aux / (o v),
  26 for twelve waters/cc-pVDZ. Water clusters/cc-pVDZ, one evaluation: 6 waters 5.5 s
  (amplitudes 1.9 s; the first version 11.6 s against 3.0 s), 12 waters 70 s (amplitudes
  26 s). `laplace_naf` (default None) uses natural auxiliary functions (Kallay 2014) in the
  Laplace factors: 1e-5 keeps 72% of the basis, changes the energy by 4e-8 Ha (6 waters) and
  gives 4.0 s and 46 s. The factors of all points are kept in memory when they fit, and the
  constant is taken from the same intermediate as the oo potential (one product less). OBDF
  after a Laplace loop builds the amplitudes once on the converged orbitals. OBDH and OBMP2
  (`c_ss != 0`) raise `NotImplementedError`: the same-spin exchange does not factorise over the
  auxiliary index.
* OO-DH `laplace=True` (experimental; DF and `c_ss=0`; default 10 points): `laplace.os_lagrangian`
  gives E_os, gamma and the integral part of the orbital gradient in O(n_q N_aux^2 o v), linear
  in n_q: the orbitals are semicanonical, so gamma is the exact derivative of the Laplace energy
  with respect to F_oo and F_vv (divided differences of exp(e t)). The gradient is that of the
  Laplace energy (finite differences to 1e-7); converged OH/6-31G energies equal the amplitude
  path to 1e-8 Ha. Water clusters/cc-pVDZ, second-order part: 6 waters 2.5 s (amplitudes
  4.7 s), 12 waters 19.6 s (amplitudes 103 s; 60 occupied orbitals per spin); E_os to 3e-8 Ha
  for 6 waters. B B^T products use the symmetric BLAS routine (half the work).
* The Laplace quadrature of a self-consistent loop (`laplace.cached_quadrature`) is fitted on a
  range widened by 15% on each side and kept while the gaps stay inside it; refitting at every
  cycle made the energy a non-smooth function of the orbitals (OO-DH gradient off by 1e-5).

### Changed
* `noci.NOCI`: the default Hamiltonian is now `'overlap_symmetric'` (was
  `'state_specific_fock'`). The alpha and beta determinants of a channel differ by two spin
  orbitals; their singlet-triplet splitting is a two-electron exchange term that the
  one-body `'state_specific_fock'` model cannot give (known issue 8), so its roots are spin
  mixtures. That model now prints a warning when the basis holds alpha/beta pairs
  (`noci.spin_partners`). Scripts that relied on the old default must pass
  `hamiltonian='state_specific_fock'`.
* Amplitude blocks are `(x, y, t, same_spin)`; the antisymmetrised same-spin amplitude is built
  on demand by `amplitudes.get_tbar` (from the optimize/memory-speed branch). Peak memory of
  OBMP2 for benzene/cc-pVDZ: RHF 316 -> 285 MB, UHF 449 -> 357 MB; same energies and time.
* `mol/integrals.py`: `DFInts` stores only B^Q_ia; the general-index three-index tensors of the
  first-order term are rebuilt per auxiliary batch (C2H4/cc-pVTZ: 30 MB -> 2 MB of MO
  three-index tensors, same energy and time).
* `mol/bch.py`: the two Fock-amplitude products of the second-order term are written as
  (batched) GEMMs; identical results, 1.1-1.5x faster for that function.

* `pbc/kqp.py` (from the pbc branch, corrected): the self-energy sums over the orbits of the
  k-point pairs under the little group of the target k-point (`symmetry=True`, default;
  `kqp.pair_orbits`) and averages over complete degenerate levels. The pbc branch weighted
  individual bands of a degenerate level by the orbit sizes, which is wrong by up to 0.25 eV
  for diamond (only the level average is invariant). The tables equal the full sum to 1e-8 Ha
  at the band energies; 1.7-2 times faster for diamond 3x3x3. The frequency grid is looped
  over instead of building a (bands x grid x i x a x b) array.

### Fixed
* CI: the workflow ran on pushes to `master`, which does not exist in this repository; it now
  runs on `main`. Two lint errors that made `ruff check` fail were removed.

### Added (rewrite)
* `pycmf.OODH` (experimental): orbital-optimized double hybrids (B2PLYP, PBE0-DH, ...,
  OO-MP2 as the limit, spin-component scaling), variational in the orbitals with the exact
  orbital gradient; relaxed density. Replaces `oo_dh.py`, whose orbital gradient was not the
  derivative of its energy (missing response of the Kohn-Sham potential to the MP2 density and
  the f-gamma commutator, wrong factors in the 2-RDM terms, MP2 on non-canonical orbitals with
  diagonal energies, DIIS set up but not used): its energy rose above the non-optimized double
  hybrid and did not converge.
* `pycmf.properties.transition` (experimental): transition dipole moment and oscillator
  strength between two separately optimized determinants (generalized Slater-Condon rules,
  symmetric orthogonalization, optional sqrt(2) singlet factor). Port of
  `calc_ob_o2b_transition.py` of the OB-O2B-simple scripts.
* `pycmf.mol.noci` (experimental): NOCI in a basis of state-specific OBMP2/O2BMP2
  determinants with the bare, overlap-symmetric and state-specific-Fock Hamiltonians,
  transition moments, <S^2> and channel weights of the roots; `pycmf.mol.excited`:
  MOM-UHF excited starting points and channel selection. Port of `calc_noci_ob_o2b.py`
  without the private `uobmp2_mom_conv` library.
* `pycmf.core`: one self-consistent driver (DIIS, convergence on the energy and on the
  occupied-virtual block of the correlated Fock matrix), occupation schemes
  (Aufbau, MOM, IMOM), spin-block amplitudes.
* `pycmf.mol`: one implementation of the correlation potential for restricted and
  unrestricted references with exact or density-fitted integrals;
  `OBMP2`, `O2BMP2`, `OBDH`, `O2BDH`.
* `pycmf.downfold.OBDF`: one-body downfolding from a converged OBMP2 object, with
  FCIDUMP export and a replaceable active-space solver.
* `pycmf.properties`: HF-like and MP2-like densities, dipole moments, <S^2>,
  isotropic hyperfine couplings.
* Test suite (`pytest`), continuous integration, runnable examples with reference
  output, documentation in `docs/`.
* `pycmf.pbc.KOBMP2`, `KO2BMP2`: k-point OBMP2 rewritten on the common driver
  (experimental). Three-index density-fitted integrals instead of one four-index
  transformation per k-point triple, no Nk^2 o^2 v^2 array, k-point symmetry
  (space group and time reversal), DIIS, frozen bands, k-dependent occupations,
  amplitude scaling, optional MPI over k-points. See `docs/kpoints.md`.
* `KOBMP2.ipea()`: second-order IP/EA corrections for all k-points and band edges
  (IPEA-KOBMP2), from three-index integrals.
* `pycmf.pbc.kqp`, `KOBMP2.self_energy()`, `KOBMP2.quasiparticle_gap()`: diagonal
  second-order self-energy on a frequency grid; static (IPEA), linearized and
  dynamic quasiparticle energies on the OBMP2 or the Hartree-Fock reference;
  `scaling='hylleraas'` for the spin-component factors of the potential.
* `KOBMP2.single_precision` (storage of the three-index tensors) and restart from
  given orbitals.
* `pycmf.pbc.kpeom`, `KOBMP2.peom_mp2()`: partitioned EOM-MP2 for the band edges
  (second-order self-energy with amplitude-dressed integrals) on the orbitals
  of the KOBMP2 object, from three-index integrals, with the symmetry of the
  target k-point; validated against the EOM-KCCSD code of PySCF.
* `KOBMP2.direct_exchange`: Hartree-Fock exchange from the same pass over the
  three-index integrals as the amplitudes (one pass over the integral file less
  per cycle).
* `pycmf.core.mpi`: optional mpi4py helpers.
* `OBDH(mf, xc=...)`: double hybrids by name (B2PLYP, mPW2PLYP, B2T-PLYP, B2GP-PLYP,
  B2K-PLYP, PBE0-DH, PBE-QIDH, PBE0-2), besides the four parameters or a PySCF
  functional string; `set_functional()`, `pycmf.mol.obdh.FUNCTIONALS`.
* `pycmf.pbc.KOBDF`, `KOBMP2.downfold()`: k-point downfolding rewritten on the
  three-index integrals and the correlation potential of KOBMP2 (experimental):
  `get_h1eff`, `get_cderi`, `get_h2eff`; mean field (`scf`) and second-order
  quasiparticle energies (`self_energy`, `quasiparticle`) of the active-space
  Hamiltonian; real supercell Hamiltonian for many-body solvers (`supercell`,
  `as_scf`, `kernel`). Consistent Madelung term with `exxdiv='ewald'`.
* `pycmf.pbc.kqp.tabulate`: the self-energy tabulation shared by KOBMP2 and KOBDF.
* Molecular integral backend accepts mean-field objects with user-defined integrals
  (`mf._eri`).

### Changed
* Package layout by kind of system (`mol`, `pbc`) instead of by method name; algorithm
  variants (slow, einsum, DF, MOM, DIIS, SCS) are attributes, not modules.
* `bch_order=2` is the default for all methods.
* Spin scaling acts on the amplitudes.
* Calculations no longer modify the mean-field object.
* License changed to Apache-2.0.
* RO-OBMP2 and the projection embedding were re-implemented on the new core and
  reproduce the previous energies; the unrestricted k-point OBMP2 was moved to
  `pycmf.pbc` unchanged apart from shared helpers. All are marked experimental.
* k-point OBMP2 no longer overwrites the orbitals of the mean-field object, uses
  PySCF-style attribute names (`max_cycle`, `conv_tol`, `level_shift`, `e_tot`; the
  old names remain as aliases), and `kernel()` returns the energy. The debugging
  output and the ionization/affinity routine with hard-coded band indices are gone.
* Embedding: the subsystem and the environment have separate functionals
  (`xc`/`ax`/`ac` and `xc_env`), as in wave-function-in-DFT embedding; a converged
  Kohn-Sham object of the full system is used as the low level; `make_rdm1` and
  `dip_moment` refer to the full system. `pycmf.embed.partition` holds the SPADE
  partition.

### Removed
* `*_slow`, `*_einsum`, `*_mom`, `*_mom_diis`, `*_scs`, `*_cas` modules and the empty
  `OBCC` package. See `docs/status.md` and `docs/migration.md`.

## [0.1.0] - 2026-03-15 (Major Architectural Refactoring)

This release marks a massive architectural overhaul of the `pyCMF` library. The codebase has been transitioned from a basic two-folder structure into a highly modular, professional package conforming to `pySCF` standards.

### Changed
* **Directory Restructuring:** Completely refactored the original `OBMP2` and `UOBMP2` directories into 5 topic-specific research modules:
  * `OBMP`: Standard Orbital-Optimized MP2 algorithms (incore, restricted, unrestricted, MOM, CAS, Downfolding).
  * `OBDF`: Density Fitting approximations for RAM-reduced OBMP2 calculations.
  * `OBDH`: Orbital-Optimized Double Hybrid DFT methods (e.g., B2PLYP).
  * `KOBMP`: Periodic boundary condition (k-point) OBMP2 calculations.
  * `OBCC`: Orbital-Optimized Coupled Cluster module.
* **File Naming Conventions:** Standardized file names to strictly follow academic and `pySCF` naming conventions. 
  * Removed subjective, ambiguous suffixes (e.g., `_faster`, `_slower`, `_new`, `_mod`, `_ram_reduced`).
  * Adopted clear, descriptive suffixes: `_slow` (pedagogical loops), `_einsum` (vectorized), `_cas` (Complete Active Space), `_mom` (Maximum Overlap Method), `_diis` (SCF convergence), and `_downfold` (Quantum Downfolding).
  * Corrected the misnomer `dfold` to `_downfold` to accurately reflect its quantum downfolding nature rather than density fitting.

### Added
* **Centralized Facade API:** Created a unified `src/pycmf/__init__.py` to handle all user-facing imports. Users can now call state-of-the-art algorithms directly (e.g., `from pycmf import OBMP2, DFUOBMP2`) without needing to know internal file paths.
* **Public APIs (`__all__`):** Implemented strict `__init__.py` files inside each of the 5 modules to define clear public APIs and prevent namespace collisions.
* **Modern Tooling Configurations:** Integrated `ruff` (linter/formatter) and `coverage` configurations directly into `pyproject.toml`. The configurations are specifically tailored to ignore math-heavy whitespace rules and pedagogical `_slow.py` scripts.
* **Project Documentation:** Added standard contribution guidelines (`CONTRIBUTING.md`) outlining the 90/10 Python/C and Functional/OOP philosophies.