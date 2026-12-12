# eOBDF: ensemble one-body downfolding for strong correlation (experimental)

Prototype of eOBDF2 / eOBDF3, the extension of OBDF to strongly correlated systems.
This is research code that runs dense spin orbitals on small molecules. It is not
part of the `pycmf` package API. A spin-adapted, density-fitted implementation inside
`pycmf` is planned.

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
  `t = R (1 - exp(-s Δ²)) / Δ`, with `s = 1` in production.
* **eOBDF2:** `H_eff = P [H + [H, A1] + 1/2 [[F0, A1], A1]] P`
* **eOBDF3:** `A = A1 + A2`, and
  `H_eff = P [H + [H, A] + 1/2 [[H, A], A] + 1/6 [[[F0, A], A], A]] P`.
  * Intermediates are truncated to two-body operators.
  * The active three-body part is added as the first-order correction `<W3>`, giving
    eOBDF3+⟨W3⟩.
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
| `dmrg_eff.py` | block2 SU(2) DMRG for spin-free `H_eff` with 4-fold-symmetric integrals |
| `run3.py` | systems (N2fc, HFdz, F2fc, …), setup/orbitals, eOBDF2 curves |
| `run_k3.py` | eOBDF3 and eOBDF3+⟨W3⟩ curves (N2), including OB-optimised orbitals |
| `run_wact.py` | eOBDF3 and eOBDF3+⟨W3⟩ curves (HF, F2); `wact = 1` gives plain eOBDF3 |
| `run_ch2.py` | CH2 singlet–triplet gap with state-specific ensembles |
| `large_cas.py` | N2 with CAS(10,20) solved by DMRG |
| `sizecons.py` | size consistency for HF···HF at large separation |
| `st_gap.py` | singlet–triplet gaps: CH2, NH2+, SiH2, PH2+, NH, OH+, NF, O2, C2 |
| `st_tm.py` | ScH (X¹Σ⁺ / a³Δ): per-irrep AVAS active space, frozen core folded into `h` |
| `dipole.py` | dipole moments: finite field (relaxed) and transformed operator contracted with the solver RDMs (unrelaxed) |
| `dmrg_n2fc.py`, `dmrg_f2.py` | frozen-core DMRG reference energies for N2 and F2 |
| `check_*.py` | consistency checks (see below) |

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
```

Reference data:
* `run3.py` reads `dmrg_f2_ccpvdz.json` and `dmrg_n2fc_ccpvdz.json` from this
  directory. Generate them with `dmrg_f2.py` and `dmrg_n2fc.py`.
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

`python obdf2.py` runs a separate check: the OBMP2 limit for integer occupations.

## Requirements and limits

* **Software:** tested with PySCF 2.15, NumPy 1.26 and SciPy 1.13. block2
  (`pip install block2`) is needed only for the DMRG solver and the DMRG references.
  DMRG scratch goes under `$TMPDIR`.
* **Memory:** two-body operators are dense spin-orbital tensors of size (2n)⁴ over the
  non-frozen orbitals. A run with about 28 orbitals peaks at about 1.7 GB, so in
  practice n ≲ 40.
* **Ensemble:** the ensemble is spin averaged (n_α = n_β). High-spin states need a
  spin-resolved ensemble, which is not implemented yet.
