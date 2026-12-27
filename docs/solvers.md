# Solvers for OBMP2, OBDH and OO-DH: what to know

This note covers the solver options added on branch `perf-obdh` (December 2026) and the
points to keep in mind when you use them.

## 1. Which solver for which method

| method | energy stationary in the orbitals? | solvers |
|---|---|---|
| OBMP2, O2BMP2, OBDH, O2BDH, RO-OBMP2, RO-OBDH | **no** | `solver='diis'` (default), optionally `fock_shift` and `diis_start_grad` |
| OBMP2+W, OBLCCD (`pycmf.mol.obmp2`) | **no** | `solver='diis'` (default) |
| OO-DH (`pycmf.mol.oodh`) | yes | `solver='diis'` (default) or `solver='gdm'` |

The one-body methods solve fbar_ov = 0. At that solution the energy is **not** stationary.
A finite-difference check (H2O, OH; cc-pVDZ) gives dE/dkappa ~ 1e-3 Eh where
|fbar_ov| ~ 1e-8. So any energy minimiser (GDM, BFGS on E, line searches on E) converges
to a different point, not to the OBDH solution. `solver='gdm'` is refused for these methods.

This also means that their properties are not first derivatives of the energy. For example,
the determinant dipole of OBDH differs from the finite-field dipole by 0.01-0.07 D.

## 2. OBDH/OBMP2: several solutions

The OBDH equations can have **several solutions** close in energy, typically charge-delocalised
and (partly) localised ones in stretched cations. Which one plain DIIS reaches depends on
its settings. Example: H2+...He at R_DL, aug-cc-pVDZ, OBDH(0.5,0.4), from the same UHF:

| settings | E (Eh) | cycles |
|---|---|---|
| DIIS, space 8 (default) | -3.43840 | 75-135 |
| DIIS, space 16 | -3.39080 | 13 |
| DIIS from cycle 5 | -3.38948 | 11 |
| no DIIS | not converged | 400 |
| `fock_shift=0.3, diis_start_grad=1e-2` | -3.43840 | 23 |

These differ by about 30 kcal/mol. Always start from more than one guess (delocalised and
localised) and keep the lowest *converged* solution. Report which one you kept.

## 3. `fock_shift` and `diis_start_grad`

* `fock_shift` (Eh) raises the virtual orbitals in the orbital update, in the cycles without
  DIIS. This damps large occupied-virtual rotations. The converged solution does not depend
  on it, because the shift commutes with the Fock matrix when fbar_ov = 0.
  It is not the same as `level_shift`, which shifts the amplitude denominators and changes
  the method.
* `diis_start_grad`: DIIS starts once |f_ov| has dropped below this value.
* Recommended for hard cases (SIE, stretched bonds, near-degenerate HOMO/LUMO):
  `fock_shift=0.3, diis_start_grad=1e-2`. SIE4x4 R_DL points: 13-23 cycles instead of
  58-352, with the same solution. On ordinary molecules it is about as fast as DIIS
  (H2O, CO, N2O, OH: within ±2 cycles; HF at 2.1 A: 18 instead of 13). The defaults are
  unchanged.
* `diis=False` with `fock_shift` alone also converges, more slowly. DIIS alone without the
  shift can wander for 100+ cycles before it settles on a solution.

## 4. OO-DH and GDM

`OODH(..., solver='gdm')` uses geometric direct minimisation (Van Voorhis and Head-Gordon,
Mol. Phys. 100, 1713 (2002); `pycmf.core.gdm`):

* exponential rotations C exp(K) with only the virtual-occupied block free;
* each step is taken along the geodesic, and the new orbitals become the new reference;
* L-BFGS history, transported to the new frame (step unchanged, gradient
  G -> W^T G W, with W = C_old^T S C_new);
* diagonal preconditioner 2(e_a - e_i) from the semicanonical Fock blocks;
* trust radius (`gdm_trust`, default 0.5) and backtracking on the energy (Armijo);
* convergence on |dE| < conv_tol and |g| < conv_tol_grad.

The orbital gradient of OO-DH is exact; it agrees with finite differences to 2e-7
relative (OH/6-31G*). GDM results:

| case | DIIS | GDM |
|---|---|---|
| OH, H2O-like ordinary cases | 7-8 cycles | 5-7 steps, same E |
| HF at 2.1 A, aug-cc-pVDZ, OO-DH(0.5,0.4) | not converged (1000 cycles) | 16 steps |
| He2+ at R_DL, aug-cc-pVDZ, OO-DH(0.53,0.27), DF | not converged | not converged (see below) |

**He2+ R_DL.** The OO-DH energy surface here is not smooth at the 1e-6 Eh level. Along the
gradient direction, a rotation of 2e-6 changes |g| from 0.004 to 0.33. The cause is the
exchange-correlation potential on the grid. With the orbitals moved so little, J and K
change by about 1e-7, but V_xc changes by 3e-5, roughly 70 times the change of the
density matrix. Small densities in the diffuse functions, with one beta electron, are
amplified. Exact integrals in the MP2 part do not help: GDM with them shows the same jump,
with |g| going from 0.0027 to 0.137 after a step of 3e-4. Away from such points the analytic
gradient matches finite differences (slope -2.75e-3 against |g| = 2.74e-3 in a smooth
region), so the gradient code itself is correct.
No solver can meet `conv_tol_grad = 1e-5` on such a surface. Options to try:
a larger or pruned-differently grid, a density threshold in libxc, a looser gradient
threshold, or removing the most diffuse functions. This is still open.

GDM always lowers the energy. For OO-DH that is the right criterion, because the method is
variational. It can still stop at a saddle point if it starts on one; check stability for
symmetric starting orbitals.

## 5. Range-separated hybrids in OBDH

`OBDH(mf, xc=<PySCF string>, ac=...)` accepts range-separated strings, for example
`'0.5*SR_HF(0.3) + 1.0*LR_HF(0.3) + 0.5*ITYH, 0.6*LYP'`. Things to know:

* The omega in `SR_HF(omega)` is passed on to ITYH (short-range B88).
* The OBMP2 part still uses the full-range HF Fock matrix and full-range integrals.
* J/K sharing between the HF and Kohn-Sham parts is used only for global hybrids. For
  range-separated hybrids, PySCF's `get_veff` is called, which costs one extra
  long-range K per cycle.

See the student report `Docs/obdh_calc/report/rs_obdh/` for the theory and the steps.

## 6. Performance notes

* `bch.second_order`/`first_order` are written as GEMMs. Their cost is dominated by the
  O(o^2 v^3) Fock-amplitude products.
* The (beta, alpha) block is the transposed view of the (alpha, beta) block and is never
  copied.
* `amplitudes.Block` records how blocks relate to each other. Code that builds its own
  blocks as plain 4-tuples still works, through the generic, slower path.
* Memory per cycle: the amplitude blocks, plus at most two arrays of the same size for the
  Fock-amplitude products.
