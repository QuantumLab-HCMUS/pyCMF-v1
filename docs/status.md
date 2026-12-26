# Status of the methods and known issues

Version 1.0.0 is a rewrite of the molecular part of pyCMF 0.2 on a common
core. This page states what has been checked, what has not, and what changed
with respect to 0.2.

## Maturity

| Method | Module | Checked against | Open points |
| --- | --- | --- | --- |
| OBMP2 (R, U; exact and DF integrals) | `mol/obmp2.py` | MP2 at the first cycle (also frozen-core MP2 with `frozen=n`); 0.2 energies to 1e-10 Ha; Γ-point KOBMP2 (also frozen core) | analytic nuclear gradient (R/U, DF correlation part, also O2BMP2/OBDH/O2BDH): finite differences to 1e-9 Eh/Bohr, also with frozen core; no FNO or Laplace path in the gradient |
| O2BMP2 | `mol/obmp2.py` | 0.2 energies (amplitude scaling) | default: amplitude path; `laplace=True` (opt-in, experimental, DF only): O(N⁴) Laplace-DF correlation potential in the self-consistent loop; prefactor 4 n_q² N_aux², 2.7 times slower than the amplitudes for 12 waters/cc-pVDZ (1.8 times with `laplace_naf=1e-5`; see `mol/laplace.py`); no recommended `c_os` |
| state-specific (MOM, IMOM) | `core/occupation.py` | 0.2 energies | open-shell singlets are spin-mixed determinants |
| OBDF | `downfold/obdf.py` | FCI and OBMP2 limits; 0.2 energies | FCIDUMP for restricted references only |
| OBDH, O2BDH | `mol/obdh.py` | OBMP2 and hybrid-DFT limits; 0.2 energies | parameters of the published double hybrids, not re-optimised; no published benchmark |
| OO-DH (orbital-optimized double hybrid) | `mol/oodh.py` | orbital gradient = finite differences (1e-8); ORCA 4.1 OO-RI-MP2 (6e-8 Eh) and OO-RI-B2PLYP for H₂O and NH₂ (orbital-optimization lowering to 1e-8 Eh); hybrid-DFT limit; relaxed dipole = finite field | **experimental**: unrestricted only, four-index blocks in memory (no batching), no analytic nuclear gradients, no frozen core; `laplace=True` (opt-in; DF, `c_ss=0`): O(n_q N_aux² o v) without amplitudes, 5 times faster than the amplitudes for 12 waters/cc-pVDZ |
| RO-OBMP2 | `mol/roobmp2.py` | 0.2 energies to 1e-10 Ha | **experimental**: no formal derivation, no DIIS, no benchmark |
| RO / ES-RO / ROSS analytic gradients | `grad/roexcited.py` | central finite differences 1e-9-1e-8 Eh/Bohr (OB, O2B; DH on a fixed grid); ROHF limit = PySCF (5e-9) | **experimental**: DF, all electrons; no frozen core, freeze_pairs/freeze_virt, Laplace or DFT grid response; ROSS needs `pq_condition='fbar'` unless symmetry forbids p-q mixing; GMRES can fail for near-degenerate pi pairs (start from a bent geometry) |
| THC-Laplace (`laplace='thc'`) | `mol/thc_laplace.py` | equal to DF-Laplace with the THC-represented tensor (tests); excitation energies within 0.003 eV of the amplitudes at c = 6 | **experimental**: O2BMP2 (c_ss = 0) only, no special pairs (core holes), no gradient; the THC build (`thc.py`) dominates small systems |
| RO-O2BMP2 | `mol/roobmp2.py` (`ROO2BMP2`) | closed-shell limit = O2BMP2 (1e-11 Ha, BCH 1 and 2, with frozen core); ⟨S²⟩ = S(S+1); open-shell energies are regression values of this implementation | **experimental**: open shells not checked against an independent code |
| embedding + concentric localization | `embed/` | 0.2 energies to 1e-10 Ha; whole system = high-level method; DFT-in-DFT = Kohn–Sham | **experimental**: unrestricted formulation only; no published benchmark |
| k-point OBMP2 and O2BMP2 (closed shell) | `pbc/kobmp2.py`, `kbch.py`, `kintegrals.py`, `ksymm.py` | previous four-index implementation, cycle by cycle, to 1e-10 Ha; KMP2 at the first cycle; molecular code at the Γ point | **experimental**: rewritten (see [kpoints.md](kpoints.md)), no published benchmark yet |
| k-point OBMP2 (unrestricted, DF) | `pbc/kuobmp2_df.py`, `kubch.py`, `kuipea.py` | closed shell: KOBMP2 to 1e-12 Ha (BCH 1 and 2, SCS/SOS, k-point symmetry), bands and IPEA corrections to 1e-11 Ha; open shell (H₂+H chain, 2α/1β per cell): 3×1×1 k-mesh = Γ point of the supercell (correlation energy per cell 1e-11 Ha, total 2e-9 Ha from the HF density fitting), molecular UOBMP2 at the Γ point with the same integrals (1e-12 Ha), α↔β swap (1e-15) | **experimental**: exported as `pycmf.pbc.KUOBMP2`; no published benchmark; HF exchange not taken from the integral pass |
| k-point OBMP2 (unrestricted, 0.2 code) | `pbc/kuobmp2.py` | — | **deprecated** (`pycmf.pbc.KUOBMP2_v02`, DeprecationWarning): known inconsistency, see below |
| transition dipole between two state-specific determinants | `properties/transition.py`, `mol/excited.py` | full-CI expansion of the two determinants (Löwdin pair, 1e-9); unrelaxed single excitation = −⟨i\|r\|a⟩; OB-O2B-simple scripts with the 0.2 library (H₂O/cc-pVDZ, 1e-7) | **experimental**: determinant-level moment, no correlated transition density; `singlet=True` is the √2 approximation |
| NOCI of state-specific OBMP2/O2BMP2 determinants | `mol/noci.py` | S, H, dipole, S² against full CI (1e-9), also with a singular orbital overlap; OB-O2B-simple scripts with the 0.2 library (matrices 1e-13, bare NOCI energies 1e-7) | **experimental**: the effective Hamiltonians are model choices, see known issue 8 |
| Ziegler sum rule for open-shell singlets | `mol/excited.py` (`mom_triplet`, `ziegler`) | H₂O, CH₂, BH/6-31G against spin- and symmetry-resolved full CI: 14 states, mean absolute error 0.19 eV with UOBMP2; an independent script with symmetry-adapted orbitals to 1e-4 eV | **experimental**: energies only; one channel per state; too low by 0.16–0.36 eV when the ground state has static correlation (CH₂, BH) |
| SGM solver (`solver='sgm'`) | `core/sgm.py` | same solutions as DIIS to 1e-11 Ha (R/U OBMP2, OBDH; valence, Rydberg, O1s-hole determinants of H2O) | **experimental**: J v by finite differences (one build per Krylov vector), 2-3x DIIS time; real orbitals; not for RO-OBMP2, ES-RO/ROSS (own loops) or FNO; needs a start near the solution (it can wander from a far start: H2S 1A2, see CHANGELOG) |
| state-specific PCM | `mol/solvation.py` | HF and hybrid limits = PySCF RHF/RKS-PCM (1e-14 Ha); v_sol = dE/dgamma (FD); non-equilibrium identities | **experimental**: reaction field of the determinant density only (no amplitude/relaxed density); no benchmark against experiment |
| Laplace split for non-Aufbau determinants | `mol/laplace.py` (`laplace_split`) | amplitude path to 2e-10 Ha (O1s hole, HOMO->LUMO; BCH 1/2, NAF, frozen core) | unrestricted only; OO-DH Laplace (`os_lagrangian`) not split |
| OBMP2+W, OBLCCD (`c_w`, `amplitudes='lccd'`) | `mol/bch_w.py`, `bch_wthc.py`, `lccd.py` | see CHANGELOG | **experimental**: unpublished, no benchmark; OBMP2 only |
| IP in the 1h + 2h1p space | `mol/ip.py` | see CHANGELOG | **experimental**: unpublished, no benchmark |
| NOCI of first-order correlated states | `mol/noci_pt/` | matrix elements against FCI-space references | **experimental**: unpublished, research code |
| electronic g-tensor, CP-OBMP2 | `properties/gtensor.py`, `cpobmp2.py` | UHF: ORCA 4.1 (2 ppm); HF-limit interchange theorem; CP-ROHF = complex ROHF finite field | **experimental**: level (B) only (no response of the correlation potential or amplitudes) |
| k-point OBDF | `pbc/kobdf.py` | four-index KROBDF of the group (branch `thai`, 67a4494) to 1e-8 Ha; molecular OBDF at the Γ point; complete and empty active space; sum rule | **experimental**: rewritten on the integrals of KOBMP2 (see [kpoints.md](kpoints.md)); closed shell; the Wannier90, band and DOS tools of the branch are not ported |

"0.2 energies" means total energies of the previous implementation
(master branch, commit 29efd04) on small molecules; they are regression
values, not an independent validation. None of the published benchmark
numbers has been re-run with this version yet.

## Known issues

Issues 1–3 concern the deprecated four-index code `pbc/kuobmp2.py`
(`pycmf.pbc.KUOBMP2_v02`). The density-fitted rewrite, now exported as
`pycmf.pbc.KUOBMP2` (BCH order 2 by default, SCS, k-point
symmetry, IPEA corrections) does not have them: it reproduces KOBMP2 for
closed shells to 1e-12 Ha and has no fixed band indices.

1. **KUOBMP2_v02 does not reproduce KOBMP2 for a closed-shell cell.** For
   diamond (gth-szv, two k-points) KOBMP2 gives −10.6408 Ha and KUOBMP2
   −8.6381 Ha from the same Hartree–Fock energy (−10.5311 Ha). The moved
   code reproduces the 0.2 numbers exactly, so the discrepancy is in the
   method code, not in the restructuring.
2. **Hard-coded band indices in `kuobmp2.py`.** The ionization
   and affinity analysis addresses orbitals `nocc-3 … nocc+1`; cells with
   fewer than three occupied or two virtual bands per k-point raise
   `IndexError`. `KOBMP2` no longer has this code: it reports the band edges
   of the correlated Fock matrix (`ip_koopmans`, `ea_koopmans`, `band_gap`).
3. **KUOBMP2_v02 is the four-index code of 0.2.** It has the cost
   problems that `KOBMP2` had (see [kpoints.md](kpoints.md)) and should be
   rebuilt on `pbc/kbch.py` (done: `pycmf.pbc.KUOBMP2`).
4. **Embedding functional: the two levels are separate.** In 0.2 the
   functional of the environment (`xc_env`) was also used as the Kohn–Sham
   part of the embedded "OBDH", so `xc_env='pbe'` meant PBE plus `a_c` times
   the OBMP2 correlation, with full PBE correlation. In 1.0 the convention of
   wave-function-in-DFT embedding is used throughout: the environment and the
   embedding potential use `xc_env`, and the subsystem uses its own double
   hybrid (`xc`, or `ax`, `ac`, `xc_x`, `xc_c`; B2PLYP by default). The two
   conventions give very different energies (−152.5729 against −152.6107 Ha
   for the water dimer of the tests). The 0.2 numbers are reproduced with
   `xc=xc_env` and are kept as a regression test only.
5. **KROBDF with `exxdiv='ewald'`.** With `exxdiv=None` the rewritten
   `KOBDF` reproduces the constant, the one-body integrals and the mean-field
   bands of KROBDF. With `exxdiv='ewald'` the one-body integrals agree, but
   the constant of KROBDF is higher by $\xi N_{\rm act}$ ($\xi$ the Madelung
   constant of the k-mesh, $N_{\rm act}$ the active electrons per cell) than
   the value for which the reference determinant has the energy
   $E_{\rm KOBMP2}-E_c[T_{\rm act}]$, and its active Fock matrix has no
   shift of the occupied levels. `KOBDF` puts $-\xi N_{\rm act}/2$ in the
   constant and the shift in `get_fock`; both limits (complete and empty
   active space) then hold for either setting.
6. **Degenerate open shells with OBDH.** For states such as the ²Π state of
   OH the orientation of the open-shell orbital is fixed only by numerical
   noise of the DFT grid. Convergence then stalls at $|\bar f_{ia}|\sim10^{-6}$
   and total energies are reproducible to about 1e-7 Ha only.
7. **The energy is not variational**, so the error in the energy is first
   order in the residual $\bar f_{ia}$. Use a tight `conv_tol_grad` when
   energy differences below 1e-6 Ha matter.
8. **NOCI with `hamiltonian='state_specific_fock'` does not couple the α and β
   branches of a channel.** These two determinants differ by two spin
   orbitals, and the averaged Fock operator is a one-body operator. Their
   coupling is therefore only what the orbital non-orthogonality allows: the
   pairs stay (nearly) degenerate, singlet and triplet are not separated, and
   μ, f and ⟨S²⟩ of a degenerate pair depend on an arbitrary rotation.
   Example: H₂O/cc-pVDZ, 4→5, gives two roots at 8.0759 eV with ⟨S²⟩ ≈ 1.
   The `bare` and `overlap_symmetric` models keep the two-electron coupling
   (triplet 6.72/7.73 eV, singlet 7.42/8.42 eV). The original scripts show
   the same degeneracy. Since 03/12/2026 the default is `overlap_symmetric`,
   and `state_specific_fock` prints a warning when the basis holds α/β pairs.
   The couplings of `overlap_symmetric` are bare, so its singlet–triplet
   splittings carry no dynamic correlation: against full CI (H₂O, CH₂, BH,
   6-31G) they deviate by up to 0.45 and −0.71 eV, while the excitation
   energies have a mean absolute error of 0.20 eV (Ziegler sum rule with
   UOBMP2, `excited.ziegler`: 0.19 eV).
9. **The OB-O2B-simple scripts with the 0.2 library `uobmp2_mom_conv`.**
   These problems were found while porting the scripts; they are absent from
   `pycmf.properties.transition` and `pycmf.mol.noci`:
   - The 2025 copies of the library (`pyscf-ob-mp2-dft`, `Downloads/pyscf-ob-mp2`)
     never read `css`/`cos`, so "O2BMP2" there is OBMP2.
   - After convergence `mo_coeff` is replaced by one more diagonalization
     (energy order, no MOM), so `mo_occ > 0.5` can select a different
     determinant from the optimized one. For H₂O/cc-pVDZ, channel 3→6, the
     stored determinant has zero overlap with the optimized one while the
     energy is right. The Fock rebuild then fails (0.40 Eh) and the bare NOCI
     gets two spurious roots near 30 eV.
   - Convergence on the energy alone leaves |f_ov| ≈ 1e-5. This changes the
     NOCI couplings by about 1e-4 Eh and breaks symmetry-forbidden couplings.

## Changes with respect to 0.2

- One class per method; variants are attributes. The modules `*_slow`,
  `*_einsum`, `*_mom`, `*_mom_diis`, `*_scs`, `*_cas`, `df*` are gone.
- `bch_order=2` is the default everywhere. In 0.2 `OBMP2` defaulted to the
  first-order variant and `DFOBMP2` to second order.
- Spin scaling acts on the amplitudes, as in the O2BMP2 paper. The different
  scaling of `uobmp2_scs.py` was not carried over.
- The mean-field object is no longer modified by a calculation.
- Convergence is tested on the energy **and** on $\bar f_{ia}$.
- DIIS uses the commutator $[F,D]$ per spin; the history is limited to
  `diis_space` vectors.
- The integral transformation is restricted to the blocks that are needed.
- `frozen=n` or `frozen='auto'` (molecules): frozen core with the convention of `KOBMP2`; not available for OO-DH and OBDF.
- Not merged from the `optimize/memory-speed` branch: LPNO-O2BMP2 (`local.py`, `pno.py`,
  `lpno_bch.py`). Its second-order term keeps only diagonal occupied couplings and its pair
  amplitudes use the diagonal of the localized Fock matrix, so it does not reproduce O2BMP2
  when all PNOs are kept (the branch's own tests allow 30–60 mHa for H₂O); the first-order term
  rebuilds the full canonical amplitudes. The branch's frozen core (correlation potential set
  to zero on the frozen orbitals) differs from the KOBMP2 convention by 1.5e-4 Ha for the
  Γ-point test cell and was replaced by the convention above.
- Not merged from the k-point optimizations of the pbc branch (A2-A5, THC):
  the cache of momentum-diagonal amplitudes in `kpeom.py` (11% of the calls
  hit for diamond 2x2x2, no change in time, up to min(Nk², 2000) stored
  o²v² blocks); the LRU cache of AO tensors in `kintegrals.py` (with the cyclic
  access pattern of KOBMP2 it reads up to 5 times more tensors than the
  current policy when the cache holds 90% of them); `_triple_pair` in `kbch.py`
  (the same work in an extra function); the Fourier interpolation `kinterp.py`
  (its band energies omitted the overlap, 2.4 Ha off at the mesh points;
  with the overlap the AO-basis interpolation is still not converged from
  3³-4³ meshes, where even S(k) is off by 0.3-0.06, so a Wannier-type
  interpolation is needed); and `thc.py`, which its authors mark as not
  calibrated.
- Not carried over: the second-order correction to Koopmans ionization
  potentials and electron affinities (`make_IPEA`), the CAS variants
  (`obmp2_cas.py`, `uobmp2_cas.py`, `uobmp2_cas_scf.py`), the unused
  `dft_uobmp2.py` / `OBDH_CL_in_DFT.py` of the `kdfold` branch, and the
  `stabilize_scf` helper (PySCF's `mf.stability()` covers it).
- Not ported from the branch `thai`: the Wannier90 interface, the real-space
  Hamiltonian H(R), band-structure and DOS plotting of the KROBDF package.
  `KOBDF` provides what they start from: `get_h1eff()`, `get_fock()`, the
  mean-field and quasiparticle bands on the k-mesh, and the active orbitals.
- The 0.2 example inputs are kept in `benchmarks/legacy-0.2/`; they use the
  old interface and have to be ported before use.
