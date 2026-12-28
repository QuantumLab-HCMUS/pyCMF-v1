# Usage

All stable methods follow PySCF conventions: build the object from a converged
mean-field object, set attributes, call `kernel()` (or `run()`), read results
from attributes.

## Choosing the method

| Call | Reference | Result |
| --- | --- | --- |
| `pycmf.OBMP2(mf)` | RHF/RKS → `ROBMP2`; UHF/ROHF → `UOBMP2` | OBMP2 |
| `pycmf.O2BMP2(mf, c_os=1.2)` | same | O2BMP2; `c_os` is mandatory |
| `pycmf.OBDH(mf, xc='B2PLYP')` | same → `ROBDH` / `UOBDH` | one-body double hybrid |
| `pycmf.O2BDH(mf, c_os=1.2)` | same | spin-opposite-scaled OBDH |
| `pycmf.OBDF(mp, ncas, nelecas)` | converged OBMP2/O2BMP2 | active-space Hamiltonian |

Keyword arguments of the factory functions are set as attributes, so
`pycmf.OBMP2(mf, conv_tol=1e-10, level_shift=0.1)` is the same as setting them
afterwards. A ROHF reference is converted to UHF form.

## Attributes

| Attribute | Default | Meaning |
| --- | --- | --- |
| `conv_tol` | `1e-8` | energy convergence |
| `conv_tol_grad` | `sqrt(conv_tol)` | threshold on the norm of $\bar f_{ia}$ |
| `max_cycle` | `100` | `max_cycle=1` from HF orbitals gives conventional MP2 |
| `bch_order` | `2` | `1` for the half-weighted first commutator |
| `c_w` | `0` | weight of $\tfrac12[[\hat W,\hat A],\hat A]_1$; `1` is OBMP2+W (experimental, see below) |
| `c_os`, `c_ss` | `1, 1` | scaling of opposite-spin / same-spin amplitudes |
| `level_shift` | `0` | added to the energy gap in the denominators |
| `occupation` | `'aufbau'` | `'mom'` or `'imom'` for state-specific calculations |
| `diis`, `diis_space`, `diis_start_cycle` | `True, 8, 1` | DIIS on the correlated Fock matrix |
| `with_df` | from `mf` | density-fitting object; `None` = exact integrals |
| `laplace`, `laplace_nquad` | `False`, 8 (OO-DH: 10) | off by default (amplitude path); `True` turns it on, DF and `c_ss=0` only (O2BMP2, ROO2BMP2, O2BDH, OO-DH): O(N⁴) Laplace-transformed loop without amplitudes, minimax quadrature (experimental) |
| `laplace_naf` | `None` | with `laplace=True`, O2BMP2 and O2BDH: threshold of the natural auxiliary functions in the Laplace factors (1e-5: 72% of the basis, 4e-8 Ha for 6 waters/cc-pVDZ) |
| OBDH: `xc`, `ax`, `ac`, `xc_x`, `xc_c`, `grids_level` | 0.5, 0.4, B88, LYP | functional definition, see below |

Results: `converged`, `e_tot`, `e_corr` (relative to the input mean field),
`e_ref` (HF or KS energy of the final determinant), `mo_energy`, `mo_coeff`,
`mo_occ`. Orbitals are ordered occupied first. The input `mf` is never
modified.

## Double-hybrid functionals

```python
pycmf.OBDH(mf)                                          # (0.5, 0.4), B88, LYP
pycmf.OBDH(mf, xc='B2GP-PLYP')                          # by name
pycmf.OBDH(mf, ax=0.6, ac=0.3, xc_x='PBE', xc_c='PBE')  # by parameters
pycmf.OBDH(mf, xc='0.5*HF + 0.5*B88, 0.75*LYP', ac=0.25)   # PySCF string + a_c
pycmf.O2BDH(mf, c_os=1.2, xc='PBE0-DH')
```

Names (case, hyphens and underscores are ignored): B2PLYP, mPW2PLYP,
B2T-PLYP, B2GP-PLYP, B2K-PLYP, PBE0-DH, PBE-QIDH, PBE0-2
(`pycmf.mol.obdh.FUNCTIONALS`). The semilocal parts are evaluated by PySCF
(libxc). `m.get_xc()` returns the functional string of the Kohn–Sham part,
`m.ax` and `m.ac` the two weights.

## Orbital-optimized double hybrids (experimental)

```python
m = pycmf.OODH(mol, xc='B2PLYP').run()      # Mole: KS of the hybrid part first
m.e_dh, m.e_tot                             # usual double hybrid, OO-DH
pycmf.OODH(mf, xc='PBE0-DH')                # any HF/KS object as the start
pycmf.OODH(mf, xc='HF', ac=1.)              # OO-MP2
pycmf.OODH(mol, c_os=1.3, c_ss=0.)          # spin-component-scaled
m.make_rdm1(correlated=True)                # relaxed density D + a_c gamma
```

OODH minimizes $E_{KS}[\text{hybrid part}] + a_c E_2$ over the orbitals,
with $E_2$ the MP2 energy on the semicanonical Kohn–Sham orbitals (OO-MP2
Lagrangian, as OO-RI-B2PLYP of ORCA). It differs from OBDH: OBDH adds the
OBMP2 correlation potential to the Kohn–Sham Fock matrix and is not
variational, OODH uses the exact orbital gradient, including the response of
the Kohn–Sham potential (Coulomb, exchange, XC kernel) to the MP2 density.
The calculation is unrestricted; functionals are chosen as for OBDH;
`occupation='imom'` works as for the other methods. Because the energy is
stationary in the orbitals, `make_rdm1(correlated=True)` is the relaxed
density and the dipole is the derivative of the energy.

## Density fitting

- `mf = scf.RHF(mol).density_fit()` → pyCMF reuses `mf.with_df` (JK-fit basis)
  for the correlation part, as PySCF's DF-MP2 does.
- `pycmf.OBMP2(mf).density_fit()` on an exact-integral reference fits only the
  correlation part with an RI-C basis; `density_fit(auxbasis='cc-pvtz-ri')`
  selects one.

Exact integrals need the AO integrals in memory. For more than a few hundred
basis functions use density fitting.

## Excited states

```python
mf_ex = scf.addons.mom_occ(scf.UHF(mol), mf_gs.mo_coeff, occ)   # non-Aufbau HF
mf_ex.kernel(mf_ex.make_rdm1(mf_gs.mo_coeff, occ))
ex = pycmf.O2BMP2(mf_ex, c_os=1.2, occupation='imom').run()
```

`mo_occ` of the mean-field object defines the starting determinant; orbitals
are reordered occupied-first internally. At `verbose >= 5` the number of
electrons that left the reference occupied space is printed every cycle, which
shows a collapse to another state.

Experimental helpers for excited states (see [status.md](status.md)):

```python
ex = pycmf.O2BMP2(mf_ex, c_os=1.2).set(solver='sgm').run()     # Newton-Krylov on |R|^2
ex = pycmf.O2BMP2(mf_ex, c_os=1.2, occupation='imom').density_fit()
ex.laplace = True                       # core holes too: explicit split of the special pairs

from pycmf.mol import solvation
sol = solvation.SSPCM(mol, method='IEF-PCM', solvent='water')
gs = pycmf.O2BMP2(mf_gs, c_os=1.2); gs.with_solvent = sol; gs.run()       # equilibrium
ex = pycmf.O2BMP2(mf_ex, c_os=1.2, occupation='imom')
ex.with_solvent = sol.nonequilibrium(gs.make_rdm1()); ex.run()           # vertical absorption
omega = ex.e_tot - gs.e_tot
```

`solver='sgm'` keeps the occupied space of the start and converges to the
nearest solution; it needs a start close to it and does not correct a wrong
starting determinant (use it as a finisher, e.g. from the orbitals of a DIIS
run that stalls). It costs 2-3 times DIIS when DIIS converges. The solvent acts through the determinant
density; the mean field must be a vacuum one.

## Downfolding

```python
ham = pycmf.OBDF(mp, ncas=6, nelecas=6)              # orbitals around the Fermi level
ham = pycmf.OBDF(mp, 4, (1, 1), cas_list=[0, 1, 4, 5])   # 0-based indices in mp.mo_coeff
e = ham.kernel()                 # FCI; ham.fcisolver can be replaced, ham.nroots for excited states
h1, e_core = ham.get_h1eff()     # dressed one-body integrals and constant
h2 = ham.get_h2eff()             # bare active-space integrals (chemists' notation)
ham.to_fcidump('active.fcidump') # restricted reference only
```

For an unrestricted reference `h1` is a pair and `h2` a triple
(αα, αβ, ββ). Do not cut through a set of degenerate orbitals with
`cas_list`: the result then depends on an arbitrary rotation.

## Properties

```python
mp.make_rdm1(ao_repr=True, correlated=False)   # HF-like; correlated=True: MP2-like
mp.dip_moment(correlated=True)
mp.spin_square(correlated=False)               # unrestricted only
mp.hfcc(atoms=None, correlated=False)          # isotropic hyperfine couplings, MHz
mp.ip_koopmans(); mp.ea_koopmans()
mp.get_fock(); mp.get_vcorr()                  # correlated Fock matrix, correlation potential (MO)
```

## Gradients and geometry optimisation

```python
mp = pycmf.OBMP2(mf).density_fit().run()       # also O2BMP2, OBDH, O2BDH; R or U
de = mp.nuc_grad_method().kernel()             # (natm, 3), Eh/Bohr
from pyscf.geomopt.geometric_solver import optimize
mol_eq = optimize(mp)                          # needs geomeTRIC (pip install geometric)
```

OBMP2 is not variational: the gradient is that of the Lagrangian of the conditions
fbar_pq = 0 (p != q) and fbar_pp = eps_p, with multipliers from one linear (Z-vector)
equation solved by GMRES.  The correlation part needs density fitting; the mean field
uses exact integrals.  Frozen core is supported (`frozen=n` or `'auto'`): amplitudes with a
frozen occupied index are zero, and the frozen orbitals are still relaxed by fbar.  Not
available: FNO, `laplace=True`, solvation, RO references, range-separated or meta-GGA
functionals.  The double hybrids have no
grid response (as PySCF's default DFT gradient); use a fine grid for tight optimisations.
The gradient costs about ten times one OBMP2 cycle plus a HF gradient, and needs a few
full-size amplitude arrays.

## Experimental methods

```python
from pycmf.mol.roobmp2 import ROOBMP2          # ROHF reference
from pycmf.embed import EmbeddedOBDH, EmbeddedOBMP2
from pycmf.pbc import KOBMP2, KO2BMP2          # k-point sampling, closed shell
from pycmf.pbc import KOBDF                    # k-point downfolding
from pycmf.pbc import KUOBMP2                  # k-point sampling, unrestricted: options of KOBMP2,
                                               # mp.ipea(), mp.band_gap(), mp.self_energy()
from pycmf.pbc import KUOBMP2_v02              # deprecated four-index code of version 0.2
from pycmf.properties import transition        # transition dipoles between two states
from pycmf.mol import excited, noci            # MOM starting points, NOCI
```

See [status.md](status.md) before using them.

### OBLCCD and OBMP2+W

```python
from pycmf.mol.obmp2 import OBLCCD, OBMP2W
mp = OBLCCD(mf).density_fit().run()   # O(N^5): DF + THC
e, w = mp.ip_2h1p(nroots=2)           # ionization potentials (Hartree), 1h weights
mp.dip_moment(correlated=True)        # density with the amplitudes
mp = OBMP2W(mf).run()                 # first-order amplitudes; first cycle = MP3
```

Both add the fluctuation potential to the second commutator
(`docs/theory.md`); OBLCCD also makes the energy stationary in the amplitudes
and is the recommended variant. For weakly correlated molecules only: the
amplitude equations become singular when bonds are broken. The energies lie
about 0.01 mEh above those of OLCCD, because the orbitals satisfy fbar_ia = 0 and
are not those of OLCCD (`docs/theory.md`). Hydrogen-bond energies are not better than with OBMP2 (errors of
0.18 and 0.15 kcal/mol for the water and HF dimers, aug-cc-pVDZ). For properties use the correlated
density: it is the unrelaxed (expectation-value) density, not an energy derivative,
because the orbital response is missing. Dipoles differ from OLCCD by up to 0.06 D.
Use `ip_2h1p` rather than `ip_koopmans` for ionization
potentials. `w_alg='exact'`, or a calculation without density fitting, runs the
$O(N^6)$ reference code. `c_thc` (points per basis function, default 10) controls
the THC error, about 0.02 mEh per heavy atom. Restricted and unrestricted references; not available for
OBDH, OO-DH, RO-OBMP2 and OBDF.

### Transition dipole moments and NOCI

```python
from pycmf.mol import excited, noci
from pycmf.properties import transition

mf_es = excited.mom_excitation(mf, hole=4, particle=5, spin=1)   # MOM-UHF, indices of mf
gs = pycmf.OBMP2(mf).run()
es = pycmf.OBMP2(mf_es, occupation='imom').run()
res = transition.transition_dipole(gs, es, singlet=True)
res.e_exc, res.dipole, res.f, res.overlap, res.spin_square

channels = excited.select_channels(mf, 10)                   # lowest HF gaps
labels, states = noci.make_basis(mf, channels, nproc=8)      # GS + alpha and beta branch per channel
noci.make_basis.report                                       # status, |F_ov|, drift of every branch
m = noci.NOCI(states, labels)                                # hamiltonian='overlap_symmetric'
m.kernel()                                                   # or m.kernel('bare')
m.e, m.e_exc, m.dipole, m.f, m.spin_square, m.channel_weights()

gs, recs = excited.ziegler(mf, channels[:4])                 # E_S = 2 E_mix - E_T per channel
[(r['exc_triplet'], r['exc_singlet']) for r in recs]         # Hartree
```

`transition_dipole` orthogonalizes the two determinants symmetrically before
taking the moment. `singlet=True` multiplies it by √2. That assumes the α and β
branches give equal moments and are orthogonal; it is not a spin projection.
`make_basis` takes `method=functools.partial(pycmf.O2BMP2, c_os=1.2)` for
O2BMP2. Its convergence defaults are tight (`conv_tol=1e-10`,
`conv_tol_grad=1e-7`) because the NOCI couplings depend linearly on the
orbital residual. Excited-state iterations often stall with the energy converged
and |F_ov| at 1e-7 to 1e-6; such branches are kept if |F_ov| < `accept_grad`
(default 1e-5, which changes the NOCI excitation energies of H2O and CH2O/cc-pVDZ by
at most 3e-5 eV) and reported as `'loose'`. `nproc` runs the branches in worker
processes (one fresh interpreter per branch, so scripts need no `__main__` guard); the excited states then come back as
`noci.Determinant` objects. `make_basis.report` gives `lost`, the number of
electrons of the MOM-UHF determinant outside the final occupied space: above
about 0.3 the state has left its channel, and `NOCI.build` warns when two
determinants overlap by more than `duplicate_overlap` (0.9). The three NOCI Hamiltonians are described in the docstring of
`pycmf.mol.noci` and in [status.md](status.md).

### Embedding

```python
from pycmf.embed import EmbeddedOBDH, EmbeddedOBMP2

ks = dft.UKS(mol, xc='pbe').density_fit().run()        # low level, full system
emb = EmbeddedOBDH(ks, active_atoms=[0, 1, 2], xc='B2PLYP', use_cl=True, n_shells=1)
e = emb.kernel()
emb.e_env, emb.e_sub, emb.nelec_sub            # E(PBE, full), E(high level, A), electrons of A
emb.make_rdm1(); emb.dip_moment()              # full system (with_env=False: subsystem)
EmbeddedOBMP2(ks, active_atoms=[0, 1, 2]).kernel()
```

The environment and the embedding potential use the functional of the
Kohn–Sham object (or `xc_env`; with a Hartree–Fock object a PBE calculation
is run). The subsystem uses its own functional, chosen as for `OBDH`.

### Periodic systems

```python
from pyscf.pbc import gto, scf
from pycmf.pbc import KOBMP2, KO2BMP2

mf = scf.KRHF(cell, cell.make_kpts([4, 4, 4])).density_fit().run()
mp = KOBMP2(mf).run()                          # energies per unit cell
mp.e_tot, mp.band_gap(), mp.mo_energy          # bands of the correlated Fock matrix
KO2BMP2(mf, c_os=1.2).run()
KOBMP2(mf, frozen=1, kpt_symmetry=False)       # frozen lowest band, full k-mesh
```

The attributes are those of the molecular classes (`conv_tol`, `max_cycle`,
`diis`, `bch_order`, `c_os`, `c_ss`, `level_shift`). The mean field must be
a closed-shell `KRHF`; with FFT-based integrals in the mean field a Gaussian
density fitting object is built for the correlation part. Algorithm, MPI
usage and timings are described in [kpoints.md](kpoints.md).

### Downfolding with k-points

```python
mp = KOBMP2(mf).run()
ham = mp.downfold(ncas=8, nelecas=8)           # KOBDF(mp, 8, 8); cas_list=[...] for other bands
h1, e_core = ham.get_h1eff()                   # (nkpts, ncas, ncas), constant per cell
ham.get_cderi(k1, k2)                          # three-index integrals of the active orbitals
ham.get_h2eff(k1, k2, k3)                      # (t k1, u k2 | v k3, w k4) / Nk
ham.scf(); ham.mo_energy; ham.band_gap()       # mean field of the model
ham.self_energy(nocc=1, nvir=1)
ham.quasiparticle_gap('dynamic')               # second-order gap of the model
h1s, h2s, e0, nelec = ham.supercell()          # real Hamiltonian of the supercell
ham.as_scf()                                   # PySCF RHF object for CCSD, CASCI, DMRG, ...
ham.kernel()                                   # FCI of the supercell, energy per cell
```

`KOBMP2(mf).init_from_scf().downfold(...)` gives the second-order downfolding
on Hartree–Fock orbitals. See [kpoints.md](kpoints.md).
