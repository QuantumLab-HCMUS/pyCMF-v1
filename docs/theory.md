# Theory and working equations

This page summarises what pyCMF computes, in the notation of the code. The
derivations are in the papers listed at the end.

## 1. OBMP2

The electronic Hamiltonian is transformed with an anti-Hermitian doubles
operator $\hat A$ built from first-order amplitudes, the
Baker–Campbell–Hausdorff expansion is truncated at second order (with the
Fock operator $\hat F$ in the double commutator), and every commutator is
reduced to one-body operators and constants by a cumulant approximation,
$[\ldots]_1$:

$$
\hat H_{\rm OBMP2} = \hat H_{\rm HF} + \big[\hat H,\hat A\big]_1
 + \tfrac12\big[[\hat F,\hat A],\hat A\big]_1 = \hat{\bar F} + \bar C ,
\qquad \bar f_{pq} = f_{pq} + v_{pq}.
$$

$v$ is the **correlation potential** and $\bar f$ the **correlated Fock
matrix**. The orbitals are the eigenvectors of $\bar f$ and the orbital
energies $\varepsilon$ its eigenvalues. The amplitudes are rebuilt from them,

$$
t^{ab}_{ij} = c\,\frac{(ia|jb)}{\varepsilon_i+\varepsilon_j-\varepsilon_a-\varepsilon_b-\Delta},
$$

and the procedure is iterated until the energy is stable and the Brillouin-type
condition $\bar f_{ia}=0$ holds. $c=1$ in OBMP2, $\Delta$ is an optional
level shift (`level_shift`). Starting from HF orbitals, the first cycle is
conventional MP2.

The energy of a cycle is

$$
E = E_{\rm HF}[\Phi] + c_0 + \sum_{i}^{\rm occ} v_{ii},
$$

where $E_{\rm HF}[\Phi]$ is the HF energy of the current determinant and
$c_0$ the constant of the correlation potential. Because the amplitudes
depend on the orbital energies, this functional is not stationary with
respect to orbital rotations; the converged orbitals are defined by the
eigenvalue problem, not by a variational principle.

### Spin blocks

Amplitudes are stored in chemists' order, `t[i,a,j,b]`, as a list of spin
blocks $(x,y)$: the pair $(i,a)$ has spin $x$, the pair $(j,b)$ spin $y$.
$\bar t = t - t^{\rm exch}$ for same-spin blocks, $\bar t = t$ for
opposite-spin blocks. An unrestricted reference has the four blocks
$\alpha\alpha$, $\beta\beta$, $\alpha\beta$, $\beta\alpha$. A restricted
reference has one spin channel and two blocks (same spin, opposite spin); the
spin-flipped partners contribute a factor of two to the constants. The same
routines (`pycmf.mol.bch`) therefore serve both cases.

### Working equations

With $f$ the HF Fock matrix in the current orbital basis and sums over
repeated indices, each block $(x,y)$ adds to the unsymmetrised matrices
$c_1^{x}$, $c_1^{y}$ and to the constant $c_0$.

First order, $[\hat H,\hat A]_1$:

$$
\begin{aligned}
c_1^{y}[p,k] &\mathrel{+}= 2\,(ia|pl)\,\bar t_{ia,kl}, &
c_1^{y}[p,l] &\mathrel{-}= 2\,(ia|kp)\,\bar t_{ia,kl},\\
c_1^{y}[j,b] &\mathrel{+}= 2\,f^{x}_{ia}\,\bar t_{ia,jb}, &
c_0 &\mathrel{-}= (ia|jb)\,\bar t_{ia,jb}.
\end{aligned}
$$

Second order, $\tfrac12[[\hat F,\hat A],\hat A]_1$, with the intermediates
$V_{ia,jd} = f^{x}_{ac}\,\bar t_{ic,jd}$ and $O_{ia,jd} = f^{x}_{ik}\,\bar t_{ka,jd}$:

$$
\begin{aligned}
c_1^{y}[j,k] &\mathrel{+}= t_{ia,jb}\,(V-O)_{ia,kb}, &
c_1^{x}[i,k] &\mathrel{+}= t_{ia,jb}\,V_{ka,jb},\\
c_1^{x}[a,c] &\mathrel{+}= t_{ia,jb}\,O_{ic,jb}, &
c_1^{y}[b,d] &\mathrel{+}= t_{ia,jb}\,(O-V)_{ia,jd},\\
c_0 &\mathrel{+}= t_{ia,jb}\,(O-V)_{ia,jb}, &
c_1^{x}[i,a] &\mathrel{+}= \bar t_{ia,jb}\,y^{y}_{jb},\quad
y^{y}_{jb}=\textstyle\sum_{x'} f^{x'}_{kc}\,\bar t^{\,x'y}_{kc,jb},
\end{aligned}
$$

and, with $R^{\rm occ}_{ik} = t_{ia,jb}\bar t_{ka,jb}$ and
$R^{\rm vir}_{ac} = t_{ia,jb}\bar t_{ic,jb}$ accumulated over the blocks with
first spin $x$,

$$
c_1^{x}[p,i] \mathrel{-}= f^{x}_{pk}R^{\rm occ}_{ik},\qquad
c_1^{x}[p,c] \mathrel{-}= f^{x}_{pa}R^{\rm vir}_{ac}.
$$

Finally $v = \tfrac12(c_1 + c_1^{T})$. The second-order part needs no
two-electron integrals.

`bch_order=1` keeps only the first commutator with half weight,
$\hat H + \tfrac12[\hat H,\hat A]_1$. It was the default of some modules of
version 0.2; the second-order form is the default now.

### The W term and stationary amplitudes (OBMP2+W, OBLCCD; experimental)

With $\hat H = E_0 + \hat F + \hat W$, OBMP2 drops $\hat W$ from the double
commutator. `c_w` adds it back,
$\tfrac{c_w}{2}[[\hat W,\hat A],\hat A]_1$ (`pycmf.mol.bch_w`, working equations
in its docstring). With canonical HF orbitals and first-order amplitudes its
expectation value is the third-order energy: the first cycle is MP3, with the
oscillations of the MPn series.

`amplitudes='lccd'` (`pycmf.mol.lccd`) determines the amplitudes from the energy
functional itself,
$\partial_T\langle \hat H + [\hat H,\hat A] + \tfrac12[[\hat F+\hat W,\hat A],\hat A]\rangle = 0$,
the linearised CCD equations in the OB orbitals. The condition
$\bar f_{ia}=0$ is the projection of the transformed Hamiltonian on single
excitations.

Relation to known methods: the amplitude equations are those of standard LCCD, so
for given orbitals the energy is the LCCD energy. Orbital-optimized LCCD (OLCCD,
Bozkaya and Sherrill) makes the energy stationary in the orbitals; here the
orbitals satisfy the projected condition $\bar f_{ia}=0$, which is closer to
Brueckner orbitals, and the method yields a correlated one-body operator. The
accuracy of the energies is mainly that of LCCD and is not a new result.
For 30 neutral atoms and molecules near equilibrium (6-31G; 28 of them in cc-pVDZ)
the energy differs from that of OLCCD by 0.01 mEh on average and 0.04 mEh at most.
Over a larger set of 79 cases (6-31G and cc-pVDZ, cations included), the maximum is
0.10 mEh, for open shells (CO+).

The orbitals are not stationary. $\bar f_{ia}=0$ is the Brillouin condition of
the transformed Hamiltonian with $\hat A$ held fixed while the determinant
rotates. In OLCCD the amplitudes stay doubles in the rotated orbitals, so
$\hat A$ rotates with them and the gradient is
$\langle[\hat H,\hat\kappa] + [[\hat H,\hat\kappa],\hat A] + \tfrac12[[[\hat H,\hat\kappa],\hat A],\hat A]\rangle$.
By the Jacobi identity, this differs from
$\langle[\bar H,\hat\kappa]\rangle \propto \bar f_{ia}$ by
$\langle[\hat H,[\hat A,\hat\kappa]]\rangle+\dots$. The commutator $[\hat A,\hat\kappa]$ has a
singles part, so the difference is $2\sum_{kc} f_{kc}t_{ik}^{ac}$ to linear order
in the amplitudes, plus quadratic terms.

The two methods therefore share the energy functional but impose different orbital
conditions: OBLCCD the Brueckner-like condition, OLCCD the variational one (compare
BCCD with OCCD). Three consequences:
- the gap scales with the occupied–virtual block of the Fock matrix at the OB
  solution, so it is larger for open shells;
- $E_\mathrm{OBLCCD}\ge E_\mathrm{OLCCD}$, observed in all 79 cases (OLCCD is a minimum in
  the orbitals there; the LCCD energy is not an upper bound in general). The difference
  is approximately quadratic in the density difference (log-log slope 1.74-1.80);
- because the energy is not stationary in the orbitals, properties from energy
  derivatives need orbital relaxation (a response term for $\bar f_{ia}=0$).

`test_lccd_orbitals_are_not_stationary` pins the linear relation for OH.

Algorithm (`pycmf.mol.thc`, `pycmf.mol.bch_wthc`): the Coulomb ring uses the
density-fitting factors; the ladders and exchange rings use
$(pq|rs)\approx\sum_P X_{pP}X_{qP}V_{P,rs}$. All steps of the residual and of
the one-body potential are $O(o^2v^2N_P)$, i.e. $O(N^5)$.

Ionization potentials (`pycmf.mol.ip`): the orbital energies contain the 2p1h
part of the self-energy only. `ip_2h1p` diagonalises the transformed
Hamiltonian in the 1h + 2h1p space.

### Cost

One cycle needs the integrals $(ia|jb)$, $(ia|pb)$ and $(ia|jp)$ and
contractions that scale as $o^2v^2N$ (first order) and $o^2v^3$ (second
order), i.e. $O(N^5)$ like MP2. With exact integrals the first pair is
transformed once per cycle, $(ia|\mu\nu)$; with density fitting only
$B^Q_{ia}$ is stored, and $B^Q_{pa}$, $B^Q_{ip}$ are rebuilt per auxiliary batch
in the first-order term. Memory is dominated by the amplitudes,
$O(o^2v^2)$, and the half-transformed (exact) or $O(N_{\rm aux}ov)$ (DF)
integrals.

`frozen=n` removes the n lowest occupied orbitals of each spin channel from the amplitudes; they are still relaxed by the correlated Fock operator, as in `KOBMP2`; `frozen='auto'` takes the chemical core of PySCF. Frozen core changes the model, not the cost. Same-spin antisymmetrised amplitudes $\bar t$ are built on demand (`amplitudes.get_tbar`) instead of being stored.

## 2. O2BMP2

Same-spin amplitudes are dropped and opposite-spin amplitudes are scaled,
$c_{\rm SS}=0$, $c_{\rm OS}=c$. The scaling acts on the amplitudes that enter
$v$, so it changes orbitals and orbital energies and not only the energy.
There is no universal $c_{\rm OS}$; the published choices are 1.2
(singlet–triplet gaps, charge-transfer excitations), 1.1 (ionization
potentials) and 1.7 (inverted singlet–triplet gaps). `pycmf.O2BMP2` therefore
has no default. The default is the amplitude path (`laplace=False`); the Laplace route is off unless it is turned on. With density fitting, `laplace=True` (experimental) runs the
self-consistent loop with Laplace-transformed denominators: the amplitudes are
kept factorised, $t_{ia,jb} = -c\sum_q w_q \sum_Q B^Q_{ia}e^{\epsilon_{ia}\tau_q}
B^Q_{jb}e^{\epsilon_{jb}\tau_q}$, and the correlation potential costs
$O(n_q^2 N_{\rm aux}^2 o v)$ per cycle instead of $O(N_{\rm aux}o^2v^2 + o^2v^3)$.
The $n_q^2$ comes from the second-order terms, which contract two amplitudes
through the HF Fock matrix; it is not diagonal in the orbitals whose energies
enter the denominators, so the two quadrature sums do not merge. The same
holds for O2BDH. OBMP2 and OBDH ($c_{\rm SS}\neq 0$) have no Laplace route:
the same-spin exchange $(ia|jb)(ib|ja)$ does not factorise over the auxiliary
index. The FLOP ratio to the amplitude path is about
$4n_q^2N_{\rm aux}/(ov)$, 26 for twelve waters/cc-pVDZ, so the Laplace loop
is slower than the amplitudes for the sizes tested (2.7 times for twelve
waters). The quadrature is the minimax one (Remez exchange on the relative
error of $\sum_q w_q e^{-x\tau_q}\approx 1/x$), so 8 points suffice where a
least-squares fit needed 10; `laplace_naf` further restricts the factors to the
natural auxiliary functions, the eigenvectors of $\sum_s B_sB_s^{\rm T}$ above a
threshold (Kállay 2014).
`pycmf.mol.laplace.sos_mp2_energy` evaluates the Laplace-DF opposite-spin energy
$E_{\rm OS}$ for given orbitals, which is $(2c - c^2)^{-1}$ times the
first-cycle O2BMP2 correlation energy.

## 3. OBDH and O2BDH

For a double-hybrid functional with exact-exchange fraction $a_x$ and
correlation weight $a_c$,

$$
\bar f = f^{\rm KS}[a_x\,{\rm HF} + (1-a_x)X,\ (1-a_c)C] + a_c\,v_{\rm OBMP2},
\qquad E = E^{\rm KS} + a_c\,\big(c_0 + \textstyle\sum_i v_{ii}\big).
$$

$v_{\rm OBMP2}$ is built with the HF Fock matrix of the current orbitals and
with amplitudes whose denominators are the eigenvalues of $\bar f$. With
$a_x=a_c=1$ the method is OBMP2; with $a_c=0$ it is the hybrid functional.
O2BDH uses opposite-spin amplitudes only, scaled by $c_{\rm OS}$.

The Kohn–Sham part is evaluated by PySCF. The default is $(a_x, a_c) = (0.5, 0.4)$
with B88 exchange and LYP correlation (B2PLYP before 27/12/2026); the global
double hybrids below are available by name (`xc='B2GP-PLYP'`), any other
combination through the four parameters or a functional string:

| Name | $a_x$ | $a_c$ | exchange | correlation | Reference |
| --- | --- | --- | --- | --- | --- |
| B2PLYP | 0.53 | 0.27 | B88 | LYP | Grimme, *J. Chem. Phys.* **124**, 034108 (2006) |
| mPW2PLYP | 0.55 | 0.25 | mPW91 | LYP | Schwabe and Grimme, *Phys. Chem. Chem. Phys.* **8**, 4398 (2006) |
| B2T-PLYP | 0.60 | 0.31 | B88 | LYP | Tarnopolsky et al., *J. Phys. Chem. A* **112**, 3 (2008) |
| B2GP-PLYP | 0.65 | 0.36 | B88 | LYP | Karton et al., *J. Phys. Chem. A* **112**, 12868 (2008) |
| B2K-PLYP | 0.72 | 0.42 | B88 | LYP | Tarnopolsky et al., *J. Phys. Chem. A* **112**, 3 (2008) |
| PBE0-DH | 0.5 | 0.125 | PBE | PBE | Brémond and Adamo, *J. Chem. Phys.* **135**, 024106 (2011) |
| PBE-QIDH | $3^{-1/3}$ | 1/3 | PBE | PBE | Brémond et al., *J. Chem. Phys.* **141**, 031101 (2014) |
| PBE0-2 | $2^{-1/3}$ | 0.5 | PBE | PBE | Chai and Mao, *Chem. Phys. Lett.* **538**, 121 (2012) |

These parameters were fitted with a perturbative second-order energy on
Kohn–Sham orbitals; they have not been re-optimised for the self-consistent
scheme.

### Embedding in DFT

In the projection-based embedding (`pycmf.embed`, experimental) the two
levels have their own functionals. A Kohn–Sham calculation of the full system
with the low-level functional `xc_env` gives the densities $\gamma_A$,
$\gamma_B$ of the subsystem and the environment (SPADE partition) and the
embedding potential

$$
v_{\rm emb} = v^{\rm env}[\gamma_A+\gamma_B]-v^{\rm env}[\gamma_A]+\mu\,S\gamma_BS .
$$

The subsystem is then treated with OBMP2 or OBDH (its own double hybrid) in
this potential, optionally in a virtual space truncated by concentric
localization, and

$$
E = E^{\rm high}[\gamma_A'] + E^{\rm env}[\gamma_A'+\gamma_B]-E^{\rm env}[\gamma_A']
 + \mu\,{\rm tr}(\gamma_A'S\gamma_BS).
$$

Two limits are exact and tested: with all atoms in the subsystem $E$ is the
energy of the high-level method, and with the same functional on both levels
and $a_c=0$ it is the Kohn–Sham energy of the full system.

OBDH and O2BDH have not been described in a publication yet; this page and the
module docstring are their definition.

## 4. State-specific excited states

The correlated Fock operator is a one-body operator, so non-Aufbau
determinants can be optimised as in ΔSCF. The calculation starts from a
MOM-HF determinant; after each diagonalisation the orbitals with the largest
overlap with the occupied space of the previous cycle (`'mom'`) or of the
initial determinant (`'imom'`) are occupied. Excitation energies are
differences of total energies.

## 5. One-body downfolding (OBDF)

Let $T_{\rm act}$ be the amplitudes with all four indices in an active space.
The external correlation potential and constant are

$$
v^{\rm ext} = v[T] - v[T_{\rm act}],\qquad c_0^{\rm ext} = c_0[T]-c_0[T_{\rm act}],
$$

and the active-space Hamiltonian is

$$
\hat H_{\rm act} = E_{\rm core} + \sum_{tu}\bar h_{tu}\,\hat a^\dagger_t\hat a_u
 + \tfrac12\sum_{tuvw}(tu|vw)\,\hat a^\dagger_t\hat a^\dagger_v\hat a_w\hat a_u,
$$

$$
\bar h = h + v^{\rm HF}_{\rm core} + v^{\rm ext},\qquad
E_{\rm core} = E_{\rm nuc} + E^{\rm HF}_{\rm core} + c_0^{\rm ext}
 + \sum_{i\in{\rm core}} v^{\rm ext}_{ii}.
$$

Only the one-body integrals are dressed. Two limits hold exactly and are
tested: if the active space contains all orbitals, $\hat H_{\rm act}=\hat H$
(FCI energy); if it is empty, $E_{\rm core}=E_{\rm OBMP2}$. For any active
space the reference determinant has the energy
$\langle\Phi|\hat H_{\rm act}|\Phi\rangle = E_{\rm OBMP2}-E_c[T_{\rm act}]$,
with $E_c[T_{\rm act}]=c_0[T_{\rm act}]+\sum_i v[T_{\rm act}]_{ii}$: the
correlation energy of the active double excitations is what is left to the
active-space solver. The k-point version is described in
[kpoints.md](kpoints.md).

## 6. Properties

- *HF-like density*: the density of the OBMP2 determinant.
- *MP2-like density*: $\gamma_{\rm oo}=1-R^{\rm occ}$,
  $\gamma_{\rm vv}=R^{\rm vir}$ with the converged amplitudes (unrelaxed).
  After one cycle it equals the unrelaxed MP2 density.
- $\langle S^2\rangle$ of the determinant, optionally with the first-order
  doubles correction.
- Dipole moments and isotropic hyperfine couplings as expectation values over
  either density.
- Koopmans-type ionization potentials and electron affinities from the
  eigenvalues of $\bar f$.

## 7. Orbital-optimized double hybrids (OO-DH, experimental)

OO-DH minimizes the double-hybrid energy over the orbitals,
$E[C]=E^{\rm KS}[a_x{\rm HF}+(1-a_x)X,(1-a_c)C;D]+a_cE_2[C]$, with $E_2$ the
MP2 energy on the semicanonical Kohn–Sham orbitals (OO-MP2 Lagrangian with a
Kohn–Sham reference [10–12]). With the Hylleraas functional
$E_2=\tfrac12\sum t_{ij}^{ab}\langle ij\|ab\rangle+\sum_{pq}f_{pq}\gamma_{pq}$,
stationary in $t$, the exact orbital gradient is

$$
\frac{\partial E}{\partial x_{ai}} = 2f_{ai} + a_c\Big[\sum_{jbc}t_{ij}^{bc}\langle aj\|bc\rangle
 - \sum_{jkb}t_{jk}^{ab}\langle jk\|ib\rangle + 2(f\gamma-\gamma f)_{ai} + 2R[\gamma]_{ai}\Big],
$$

$R[\gamma]$ being the response of the Kohn–Sham Fock matrix (Coulomb, exact
exchange, XC kernel) to the MP2 density correction $\gamma$. The driver
diagonalizes $\bar f=f+a_cv$ with $v_{ai}=(\partial E/\partial x_{ai}-2f_{ai})/(2a_c)$
and $v_{ij}=v_{ab}=0$. The energy is variational, and $D+a_c\gamma$ is the
relaxed density. Unlike OBDH, the correlation enters through the exact
gradient of the double-hybrid energy, not through the OBMP2 potential.

As for O2BMP2, the default is the amplitude path. With density fitting and $c_{\rm SS}=0$, `laplace=True` (opt-in) evaluates $E_2$,
$\gamma$ and the two integral terms of the gradient from Laplace-transformed
denominators without the amplitudes. In the semicanonical basis
$E_{\rm OS}=-\sum_q w_q\sum (ia|jb)^2 e^{D_{iajb}\tau_q}$ depends on $f$ only
through $e^{f_{oo}\tau}$ and $e^{-f_{vv}\tau}$, and $\gamma$ is its exact
derivative with respect to $f_{oo}$ and $f_{vv}$: $e^{\epsilon_i\tau}$ is
replaced by the divided difference
$(e^{\epsilon_i\tau}-e^{\epsilon_k\tau})/(\epsilon_i-\epsilon_k)$, which
integrates to $-\sum tt$ when the quadrature is exact. Every term is then a
single sum over the points, $O(n_q N_{\rm aux}^2 ov)$, and the gradient is
that of the Laplace energy. The quadrature is kept fixed during the loop
(`laplace.cached_quadrature`); refitting it at every cycle would move the
points with the orbital energies and spoil the gradient.

## 8. Transition moments and NOCI (experimental)

Two determinants with different orbitals are handled with the generalized
Slater–Condon rules in corresponding-orbital form: per spin
$X=C_L^{\sf T}SC_R=U\,{\rm diag}(\sigma)V^{\sf T}$, $s=\det X$, and the
transition density uses the cofactors $\prod_{k\ne i}\sigma_k$, so it also
holds for singular $X$ [14]. The transition dipole is taken between the
Löwdin-orthogonalized pair [13], $f=\tfrac23\Delta E|\mu|^2$. NOCI solves
$HC=SCE$ in the basis of the ground-state and state-specific excited
determinants with the bare Hamiltonian or two effective ones whose diagonals
are the OBMP2 energies (`'overlap_symmetric'`, the default, and
`'state_specific_fock'`); see `pycmf.mol.noci` and known issue 8 in
[status.md](status.md).

Open-shell singlets without NOCI: the Ms = 0 determinant of a single
excitation from a closed-shell state is an equal mixture of the singlet and
the triplet, so with the separately optimized Ms = 1 triplet
$E_S = 2E_{\rm mix} - E_T$ (Ziegler, Rauk and Baerends [8];
`excited.ziegler`). The rule gives energies only and treats every channel
separately.

## References

1. T. N. Lan and T. Yanai, *J. Chem. Phys.* **138**, 224108 (2013).
2. L. N. Tran, *J. Phys. Chem. A* **125**, 9242 (2021).
3. L. N. Tran, *Phys. Chem. Chem. Phys.* **24**, 19393 (2022).
4. N. T. Le and L. N. Tran, *J. Phys. Chem. A* **127**, 5222 (2023).
5. N. T. Tran, H. T. Nguyen and L. N. Tran, *J. Phys. Chem. A* **128**, 1543 (2024).
6. N. T. Tran and L. N. Tran, *J. Chem. Phys.* **162**, 104109 (2025).
7. S. Grimme, *J. Chem. Phys.* **124**, 034108 (2006).
8. T. Ziegler, A. Rauk and E. J. Baerends, *Theor. Chim. Acta* **43**, 261 (1977).
8. A. T. B. Gilbert, N. A. Besley and P. M. W. Gill, *J. Phys. Chem. A* **112**, 13164 (2008).
9. G. M. J. Barca, A. T. B. Gilbert and P. M. W. Gill, *J. Chem. Theory Comput.* **14**, 1501 (2018).
10. U. Bozkaya, J. M. Turney, Y. Yamaguchi, H. F. Schaefer and C. D. Sherrill, *J. Chem. Phys.* **135**, 104103 (2011).
11. F. Neese, T. Schwabe, S. Kossmann, B. Schirmer and S. Grimme, *J. Chem. Theory Comput.* **5**, 3060 (2009).
12. R. Peverati and M. Head-Gordon, *J. Chem. Phys.* **139**, 024110 (2013).
13. S. Bourne Worster, O. Feighan and F. R. Manby, *J. Chem. Phys.* **154**, 124106 (2021).
14. Y. Lemke, J. Kussmann and C. Ochsenfeld, *J. Chem. Theory Comput.* **21**, 10193 (2025).
