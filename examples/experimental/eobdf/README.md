# eOBDF: ensemble one-body downfolding for strong correlation (experimental)

Prototype of eOBDF2 / eOBDF3, the extension of OBDF to strongly correlated systems.
This is research code that runs dense spin orbitals on small molecules. It is not
part of the `pycmf` package API. `sadf.py` is the spin-adapted, block-sparse, density-fitted
implementation of the same eOBDF3 algebra (see "Spin-adapted builder" below); it is still
experimental and lives here, not in `pycmf`.

## Method in brief

* The Hamiltonian is normal ordered with respect to the quasi-free ensemble defined
  by the active one-body density matrix γ:
  * core orbitals have occupation 1;
  * active natural orbitals have occupation n_p/2 per spin;
  * virtual orbitals have occupation 0.

  Only γ is needed, from a one-shot CASCI on SCF orbitals. No higher-order RDMs or
  cumulants are needed.
* The first-order amplitudes `A1` (singles and doubles) exclude excitations with all
  indices active. The denominators are regularised as
  `t = R (1 - exp(-s Δ²)) / Δ`, with `s = 1` in production (chosen on N2, which is
  therefore a training curve; `s_scan.py` gives the s-dependence).
* **eOBDF2:** `H_eff = P [H + [H, A1] + 1/2 [[F0, A1], A1]] P`
* **eOBDF3:** `A = A1 + A2`, and
  `H_eff = P [H + [H, A] + 1/2 [[H, A], A] + 1/6 [[[F0, A], A], A]] P`.
  * Intermediates are truncated to two-body operators.
  * eOBDF3 needs only γ and is the method. The active three-body part `W3` serves as an
    estimate of the truncation error:
    * `⟨W3⟩₀` is evaluated with the CASCI state whose γ defines the ensemble
      (`w3_zero.py`; the paper's eOBDF3+⟨W3⟩₀);
    * `⟨Ψ3|W3|Ψ3⟩` is evaluated with the eOBDF3 state (`st_gap.py`, `w3_order.py`);
    * `run_k3.py` and `run_wact.py` include `W3` in the diagonalisation.
* `P` is the exact projection onto the active space. The resulting `H_eff` is
  solved in one of two ways:
  * with a determinant solver that includes S² targeting (`obdf3.ActiveSpace`);
  * with DMRG via block2 (`dmrg_eff.solve`). Here `H_eff` is spin free, but its
    two-body integrals have only 4-fold symmetry.

## Files

| file | content |
|---|---|
| `ncomm.py` | normal ordering for a quasi-free ensemble, plus one- and two-body commutators |
| `obdf2.py` | `Downfold`: spin-orbital integrals, amplitudes, eOBDF2 Hamiltonian |
| `obdf3.py` | exact three-body commutator (`comm3`), `bare3`, `build_exact`, determinant solver `ActiveSpace` |
| `oodf.py` | eOBDF3 Hamiltonian `build3`, doubles, inter-space orbital rotations |
| `lam2.py` | `delta1`, the one-body λ2 (cumulant) piece of the three-body part of a commutator; used by `oodf` |
| `dmrg_eff.py` | block2 SU(2) DMRG for spin-free `H_eff` with 4-fold-symmetric integrals; `solve_track`: lowest roots with root following by the 1-RDM |
| `run3.py` | systems (N2fc, HFdz, F2fc, …), setup/orbitals, eOBDF2 curves |
| `run_k3.py` | eOBDF3 and eOBDF3+⟨W3⟩ curves (N2), including OB-optimised orbitals |
| `run_wact.py` | eOBDF3 and eOBDF3+⟨W3⟩ curves (HF, F2); `wact = 1` gives plain eOBDF3 |
| `run_ch2.py` | CH2 singlet–triplet gap with state-specific ensembles |
| `large_cas.py` | N2 with CAS(10,20) solved by DMRG |
| `sizecons.py` | size consistency for HF···HF at large separation |
| `st_gap.py` | singlet–triplet gaps: CH2, NH2+, SiH2, PH2+, NH, OH+, NF, O2, C2 |
| `st_tm.py` | ScH (X¹Σ⁺ / a³Δ): per-irrep AVAS active space, frozen core folded into `h` |
| `dipole.py` | dipole moments: finite field (relaxed) and transformed operator contracted with the solver RDMs (unrelaxed) |
| `dmrg_n2fc.py`, `dmrg_f2.py` | frozen-core DMRG reference energies for N2 and F2 (M = 1500) |
| `dmrg_check.py` | convergence of those references: M = 2000, then a zero-noise reverse schedule and a linear fit of E in the discarded weight |
| `w3_order.py` | first-order ⟨Ψ3\|W3\|Ψ3⟩ on the curves, next to `W3` in the diagonalisation |
| `w3_zero.py` | ⟨W3⟩₀ (CASCI state) on the curves (`pes`) and the singlet–triplet set (`st`) |
| `dip_w3z.py` | finite-field dipoles of eOBDF3+⟨W3⟩₀ |
| `w3z_summary.py` | summary of the ⟨W3⟩₀ results: curve MAX/NPE, gap errors, dipole errors |
| `s_scan.py` | eOBDF3 and eOBDF3+⟨W3⟩₀ on the full N2 and F2 curves at another s |
| `nevpt_fc.py` | frozen-core SC-NEVPT2 for result files written before the fix of 2026-12-12 (pyscf `NEVPT` ignores `nv.frozen`); `mc_st` redoes the CASSCF of `st_gap`/`st_tm` |
| `dsrg_dump.py` | FCIDUMP files of the frozen-core CASSCF Hamiltonians behind the SC-NEVPT2 numbers |
| `dsrg_run.py` | DSRG-MRPT3 in Forte on those dumps (s = 0.5, one-step reference relaxation as in Li & Evangelista, JCP 146, 124132 (2017)) |
| `dsrg_s.py` | the same at another flow parameter s |
| `screen.py` | variants on small sets (unrelaxed active state, all-active third-order term, IPEA, spin-resolved ensemble, self-consistent γ, `wact`) |
| `ekt.py`, `screen_ekt.py`, `ekt_report.py` | extended-Koopmans zeroth order: module, runs on the screening sets, summary |
| `oo_full.py`, `st_oo.py` | orbital-optimised eOBDF with the full orbital gradient; OB variants on the singlet–triplet set |
| `ect.py`, `run_ect.py` | non-perturbative ensemble canonical transformation (diagnostic) |
| `run_lam.py` | λ2 (generalised-normal-order) recovery in the three-body intermediates (diagnostic) |
| `run_dec.py` | decomposition of the eOBDF3 correction (with and without A2) |
| `run_h6.py`, `exact_h6.py`, `n2small.py` | H6 and the N2/6-31G model space: exact Fock-space projections with the eOBDF3 amplitudes |
| `run_ch2_w.py` | CH2 gap of eOBDF3 with and without the active three-body part, s scan |
| `check_*.py` | consistency checks (see below) |

## Excited states and large active spaces (2026-12)

| file | content |
|---|---|
| `es_bench.py` | excited-state benchmark (CH2, O2, C2, H4, LiF against frozen-core FCI): CASCI, FCI, eOBDF2, eOBDF3 and eOBDF3+⟨W3⟩₀ in the SS, SA and GS variants, SC-NEVPT2 on SS-CASSCF and on SA-CASSCF orbitals, EOM-EE-CCSD. The protocol was fixed before the runs; the preregistration stays with the manuscript |
| `es_tools.py` | solver for spin-free `H_eff` beyond the dense limit (PySCF `direct_nosym` projected onto one irrep, with a spin shift), root following by overlap with CASCI, averaged γ |
| `es_dsrg.py` | SA-CASSCF orbitals and FCIDUMP of the SA sets (`dump`, PySCF), SA-DSRG-MRPT2/3 in Forte (`run`) |
| `es_dev.py` | development systems outside the benchmark (NH2+, SiH2, PH2+, NH, OH+, CH+) with a choice of orbitals (RHF, ROHF, IVO, SA-CASSCF, SS-CASSCF, OB) |
| `es_ob.py` | OB orbitals of a state-specific or state-averaged γ (OBMP2 condition, γ only) |
| `w3delta.py` | ⟨W3⟩₀ with λ3 = 0: the δ = γ_Ψ − n terms of the normal-ordered three-body expectation (development) |
| `lam3_diag.py` | ‖λ2‖ and ‖λ3‖ of the CASCI states next to the ⟨W3⟩₀ shift and the eOBDF3 error of an `es_dev.py` run |
| `check_lif_fci.py` | independent FCI check of a LiF reference point (6 roots, larger Davidson space) |
| `pes_oo.py` | orbital choices for eOBDF on the HF/cc-pVDZ curve (RHF, CASSCF, OBMP2 natural orbitals, OO-eOBDF2) |
| `large_cas2.py` | F2/cc-pVDZ, CAS(14,8), (14,16) and (14,20) solved by DMRG, γ-only eOBDF3 |
| `large_cas_nf.py` | NF X³Σ⁻ and a¹Δ, CAS(12,8), (12,16) and (12,20) by DMRG, γ-only eOBDF3; orbitals and frozen core of `st_gap.py` |

In `large_cas2.py` and `large_cas_nf.py` only the 1-RDM of the CASCI state enters `H_eff`.
With the valence π orbitals active, the lowest root of the F2 `H_eff` can be an intruder: from 2.0 Å in
CAS(14,8), the π-hole Ag singlets of F(²P)+F(²P) fall below the state that γ describes. `large_cas2.py`
therefore stores the lowest root (`eOBDF3`) and its 1-RDM deviation from γ (`dev0`). When `dev0` > 0.2 it
also stores the root closest to γ among the lowest four (`eOBDF3_trk`, from `dmrg_eff.solve_track`), with
each root's overlap with the bare CASCI state and its ⟨L_z²⟩ (0 for Σ⁺, 4 for Δ).
SC-NEVPT2 or CASPT2 with exact RDMs would need the 4-RDM of the active space: 2.6·10¹⁰ elements
for 20 orbitals.

```
# excited states; stages are merged into the json; @sa = SA-CASSCF orbitals of es_dsrg.py
python es_bench.py H4:1.00 cas,fci,eobdf,dense,nevpt2,eom es_H4_1.00.json
python es_dsrg.py dump LiF:1.6
PSI4=/path/to/psi4 python es_dsrg.py run es_dsrg/LiF_1.6      # psi4 + forte environment
python es_bench.py LiF:1.6@sa eobdf,nevpt2sa es_LiF_1.6_sa.json
python check_lif_fci.py 6.0

# development systems and diagnostics
python es_dev.py NH@rhf cas,fci,eobdf es_dev/NH_rhf.json
python es_ob.py NH 'a 1D'
python lam3_diag.py NH_rhf
python pes_oo.py 0.917,1.5,2.5 rhf,cas,obmp2no hf_oo.json

# large active spaces (DMRG, M = 1000)
python large_cas2.py 20 1.412,2.0 f2_cas20.json 1000
python large_cas_nf.py 20 3Sigma-,1Delta nf_cas20.json 1000
```

## Spin-adapted builder, OBMP2 γ and multi-space eOBDF (2026-12-24 to 26)

| file | content |
|---|---|
| `sadf.py` | eOBDF3 `H_eff` (`build3`) with spin-free operators (two-body part stored as its αβ block), blocks labelled core/active/virtual and only the blocks the active projection needs (dry run), exact or DF integrals; equals `oodf.build3` (singles on) to ≤ 1e-11 Eh. The AO integrals are held once in memory when they fit; blocks above `block_mb` ((vv\|vv)) are contracted in slices and never stored. Solvers: `fci_state` (PySCF `direct_nosym`, any 2S; singlets in the transposition-symmetric subspace), `solve` (FCI or block2 DMRG). Driver `kernel(mf, ncas, nelecas, gamma='casci'\|'obmp2'\|array, sc=, diis=)`: γ from a bare CASCI, from the OBMP2 correlated 1-RDM (pyCMF), or given; optionally γ ← γ(H_eff) to self-consistency (DIIS, CI warm start) |
| `check_sadf.py` | `sadf.comm` against `ncomm.comm` on random operators; `sadf.build3` against `oodf.build3` (H2O, N2, H6; singles variants, frozen core); lowest triplets; sliced vs stored (vv\|vv). `python check_sadf.py big` adds cc-pVDZ cases |
| `check_sadf_df.py`, `check_sadf_df2.py` | DF error against exact integrals (RI vs JK-fit, aux basis size, along a PES). Use the RI basis one cardinal number above the orbital basis (cc-pVDZ → cc-pVTZ-RI): ≤ 0.1 mEh absolute and along the PES |
| `flow/mflow.py` | eOBDF over several active spaces (fragment masks, block-γ ensemble, product and incremental/MBE forms). Includes the 2026-12-25 fix (`DEDUP`) of the double counting of all-active excitations outside one fragment and their reverses |
| `flow/hchain.py`, `flow/n2setup.py` | H-chain model systems (IAO valence space, unit localisation) and the N2 geometries of the Li–Evangelista grid |
| `flow/t2_mbe.py`, `flow/t3_hchain.py`, `flow/t4_pes.py` | per-space MBE (N2 around CAS(10,8), H chains), product and incremental eOBDF over units, FCI reference curves |
| `flow/t5_gmbe.py`, `flow/t6_dedup.py` | MBE with one global γ; the exact check of the `DEDUP` fix (integer occupations: global e0 = per-space MBE(0)) |
| `flow/t7_dz.py` – `flow/t10_proto.py` | H6/cc-pVDZ CAS(6,6) diagnostics: CASSCF orbitals, s, NEVPT2 (`t7`); AO-projected correlating 2s/2pz orbitals, CAS(6,12)/(6,18) (`t8`); ⟨W3⟩, keep3, λ2 (`t9`); basis vs orbital protocol (`t10`) |
| `flow/t11_tz.py`, `flow/t11_shci.py` | H6/cc-pVTZ (84 MO) vs active-space size up to (6,30) with DMRG; Dice SHCI reference (needs `dice_run.py` on `DICE_RUN_DIR`) |
| `flow/t12_obmp2.py`, `flow/t13_sc.py`, `flow/t14_sc_shell.py`, `flow/t15_tz.py` | γ from OBMP2 instead of a bare CASCI: one shot, one γ update, self-consistent; on OBMP2 natural orbitals and on the AO-shell spaces of `t8`; cc-pVTZ |

Validity: product (direction-1) and global-γ MBE numbers computed before the `DEDUP` fix of
2026-12-25 are wrong (the reverse pair cancels the second-order energy); the code here is the
fixed one and those runs must be redone. Per-space MBE, union eOBDF3 and the paper code are
not affected. `t1_*` (pre-fix product runs) is not included.

`H_eff` from `sadf` is Hermitian but lacks the (pr\|qs) = (rp\|qs) symmetry: solve it with
`sadf.fci_state`/`direct_nosym` or block2, never with `direct_spin0/1` (their `restore(4)` is
wrong by mEh) or with an FCIDUMP-based solver that assumes 8-fold symmetry (dropping the
non-8-fold part shifts H6/cc-pVDZ CAS(6,12) energies by 0.06–0.27 mEh).

```
# protocol driver: gamma from OBMP2, one gamma update (two H_eff solves, no bare CASCI)
python -c "from pyscf import gto, scf; import sadf; \
  mf = scf.RHF(gto.M(atom='N 0 0 0; N 0 0 1.12', basis='cc-pvdz')).run(); \
  print(sadf.kernel(mf, 6, 6, gamma='obmp2', sc=True, maxit=2, frozen=(0, 1))['e_tot'])"
# H6 scans (flow/; FCI references from t4_pes.py, written next to the scripts)
python flow/t13_sc.py t13_sc.json 1.0,2.0,3.0 6,12
python flow/t14_sc_shell.py t14.json 1.0,2.0,3.0 s,sz
```

## Which script gives which table

The paper is the JCP Communication and its SM; Tables I–II are in the paper, Tables S* in the SM.
Every script writes a JSON file. The tables were assembled from those files; the assembly
scripts stay with the manuscript and are not included here. Scripts that read earlier results
(`w3_zero`, `s_scan`, `screen`, `st_oo`, `dsrg_dump`, …) look for them in this directory.

| table | content | scripts |
|---|---|---|
| I; S3 (HF), S4 (N2), S5 (F2) | dissociation curves, MAX/NPE | `run3.py` (CASSCF, SC-NEVPT2, eOBDF2), `run_k3.py` (N2) and `run_wact.py` (HF, F2) (eOBDF3), `w3_zero.py pes` (⟨W3⟩₀), `w3_order.py`, `dsrg_dump.py pes` + `dsrg_run.py` (DSRG-MRPT3); references: N2 built-in FCI and `dmrg_n2fc.py`, F2 `dmrg_f2.py`, HF FCI on the fly |
| S2 | DMRG references and their convergence | `dmrg_f2.py`, `dmrg_n2fc.py`, `dmrg_check.py` |
| S6 | CH2 states and gap | eOBDF and SC-NEVPT2: `st_gap.py CH2`, `w3_zero.py st`, `run_ch2.py` and `run_ch2_w.py` (s = 0.5); DSRG as in S8 |
| S7 | s-dependence | upper part `s_scan.py`; lower part `run_k3.py`/`run_wact.py` with their s argument, `run_ch2_w.py` |
| II; S8 | singlet–triplet set: gaps and state errors | `st_gap.py` (main group), `st_tm.py` (ScH), `w3_zero.py st`, `dsrg_dump.py st` + `dsrg_run.py` (s = 0.5), `dsrg_s.py 1.0` (s = 1) |
| S9 | dipole moments | `dipole.py`, `dip_w3z.py` |
| S10 | hypotheses for the N2 slope | `run_k3.py` (OB orbitals), `run3.py` (`cas:` orbital variants), `run_lam.py`, `run_ect.py`, `screen_ekt.py`, `exact_h6.py`, `n2small.py` |
| S11 | decomposition of the N2 error | `run_dec.py`, `w3_zero.py pes`, `screen.py n2 wact` |
| S12 | exact Fock-space checks | `exact_h6.py`, `n2small.py` |
| S13 | size consistency | `sizecons.py` |
| S14, Fig. S1 | CAS(10,20) with DMRG | `large_cas.py` (`dmrg_eff.py`) |
| S16 | extended-Koopmans zeroth order | `screen_ekt.py`, `ekt_report.py` |
| SM Sec. S11 | orbital optimisation | `oodf.py`, `oo_full.py`, `st_oo.py` |

`w3z_summary.py` prints the ⟨W3⟩₀ numbers quoted in the text.

## Usage

The scripts import each other, so run them from this directory.

```
# eOBDF2 (exact3/drop3 variants), one-shot gamma
python run3.py N2fc rhf:drop3:1.0::it1,rhf:exact3:1.0::it1 0.9525,1.0679,1.1208 edf2_n2.json

# eOBDF3 and eOBDF3+<W3>
python run_k3.py N2fc 0.9525,1.0679,1.1208,1.1737,1.27,1.4288,1.5875,1.7463,1.905 n2fc_k3.json 1.0
python run_wact.py HFdz 0.917,1.2,1.5,2.0,2.5,3.0,4.0 hfdz.json 1.0 1.0
python run_wact.py F2fc 1.2,1.3,1.412,1.5,1.6,1.8,2.0,2.4,3.0 f2.json 1.0 1.0

# large active space (DMRG), size consistency
python large_cas.py 1.0679,1.4288 n2_cas1020.json 1000
python sizecons.py 100

# singlet-triplet gaps (reference: frozen-core FCI or DMRG; opt = FCI geometry)
python st_gap.py NH st_NH.json fci
python st_gap.py SiH2 st_SiH2.json fci opt
python st_gap.py O2 st_O2.json dmrg
python st_tm.py ScH st_ScH.json opt

# dipole moments (field along z, F = 5e-4 au)
python dipole.py HF 1Sigma+ 0.917,1.5,2.5 dip_HF.json
python dipole.py CH2 3B1 1.0753:133.93 dip_CH2_T.json

# <W3>_0 with the CASCI state; s-dependence; DMRG reference convergence
python w3_zero.py pes N2fc w3z_n2.json
python w3_zero.py st NH w3z_st_NH.json
python dip_w3z.py dip_w3z.json
python s_scan.py N2fc 0.5 s_n2fc_0.5.json
python dmrg_check.py F2 1.8 dmrg_check.json

# DSRG-MRPT3: dumps with pyscf, then Forte (psi4 + forte environment)
python dsrg_dump.py st st_CH2.json st_NH.json
python dsrg_dump.py pes F2fc f2_s1.0.json
python dsrg_run.py --methods sa dsrg/CH2_1A1 dsrg/CH2_3B1
python dsrg_s.py 1.0 dsrg/CH2_1A1 dsrg/CH2_3B1
```

Reference data:
* `run3.py` reads `dmrg_f2_ccpvdz.json` and `dmrg_n2fc_ccpvdz.json` from this
  directory. Generate them with `dmrg_f2.py` and `dmrg_n2fc.py`.
* `large_cas2.py` reads `dmrg_f2_ccpvdz.json`. `pes_oo.py` reads `hfdz_s1.0.json`,
  the HF curve of `run_wact.py HFdz ... 1.0 1.0`.
* The frozen-core FCI energies of N2/cc-pVDZ at the nine standard geometries are
  built in (Larsen et al. 2000).
* Everywhere else the frozen-core FCI reference is computed on the fly.

## Checks

| script | what it verifies |
|---|---|
| `check_ncomm.py` | commutators against exact Fock-space matrices for a random quasi-free state (~1e-14) |
| `check_comm1.py` | the two commutator implementations agree |
| `check_obdf3.py` | the three-body commutator and `bare3` against exact Fock space; `ActiveSpace` against PySCF CASCI |
| `check_lam2.py` | `delta1` against a brute-force contraction |
| `check_dmrg_eff.py` | DMRG on an eOBDF3 `H_eff` of N2 CAS(6,6) against exact diagonalisation (~1e-10 Eh; needs block2) |
| `check_sadf.py` | spin-adapted builder against the spin-orbital one (≤ 1e-11 Eh), triplets, sliced (vv\|vv) |
| `check_sadf_df.py`, `check_sadf_df2.py` | density-fitting error of `sadf` |

`python obdf2.py` runs a separate check: the OBMP2 limit for integer occupations.

The checks stay here and are not collected by pytest (`testpaths = tests`). Run them from this
directory, e.g. `python check_sadf.py` (about 40 s, < 1 GB); on a shared machine, through its job
gate. Two of them need block2, and the dense Fock-space checks take minutes.

## Requirements and limits

* **Software:** tested with PySCF 2.15, NumPy 1.26 and SciPy 1.13. block2
  (`pip install block2`) is needed only for the DMRG solver and the DMRG references.
  DMRG scratch goes under `$TMPDIR`. DMRG with M = 1500–2000 on 26 orbitals peaks at
  8–9 GB RSS, because block2 keeps operators outside `stack_mem`. `dmrg_eff.solve(lowmem=True)`
  lowers this.
* **DSRG-MRPT3:** Forte (github.com/evangelistalab/forte, main of 2026-12, commit a6fa5f02)
  with psi4 ≥ 1.10 and the ambit Python bindings. The FCIDUMP route needed two local patches:
  * `objects_factory_fcidump.py`: pass psi4 `Dimension` objects to `SCFInfo`;
  * `sadsrg.cc`: skip the JK object for custom integrals.

  Two missing includes also had to be added for the build.

  `es_dsrg.py run` needs a third patch: in `objects_factory_fcidump.py`, call
  `make_state_weights_map` as the psi4 route does, so that `AVG_STATE` is honoured.
  `forte_local_changes_a6fa5f02.diff` holds all local changes against that commit.
* **Memory:** two-body operators are dense spin-orbital tensors of size (2n)⁴ over the
  non-frozen orbitals. A run with about 28 orbitals peaks at about 1.7 GB, so in
  practice n ≲ 40. `sadf.py` has no spin-orbital tensors: H6/cc-pVTZ (84 orbitals) with
  CAS(6,18) builds `H_eff` in seconds within 1 GB.
* **Ensemble:** the ensemble is spin averaged (n_α = n_β). High-spin states need a
  spin-resolved ensemble, which is not implemented yet.
