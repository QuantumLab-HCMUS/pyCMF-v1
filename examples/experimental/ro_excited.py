#!/usr/bin/env python
'''Spin-pure state-specific excited states with restricted open-shell orbitals
(experimental): water HOMO -> LUMO.

  singlet : ROSS-(O2B)MP2, E_S = 2 E_M - E_T on common orbitals
  triplet : high-spin ES-RO-(O2B)MP2 of the excited configuration
  double  : closed-shell HOMO^2 -> LUMO^2, the HOMO-LUMO rotation frozen
  RO-OBDF : CAS(6,6) on the converged orbitals; the ground state is OBDF on
            the closed-shell OBMP2 with the same active-space size
  DH      : ROSS-OBDH and ES-RO-OBDH with the B2GP-PLYP parameters
            (ax, ac) = (0.65, 0.36)
All results are total-energy differences, in eV.
'''

from pyscf import gto, scf
import pycmf
from pycmf.mol.roexcited import (ESROOBDH, ESROOBMP2, ROSSOBDH, ROSSOBMP2, build_roobdf,
                                 build_ross_obdf, configuration, pick_root, solve_cas)

EV = 27.211386
atom = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
mk = lambda spin=0: gto.M(atom=atom, basis='cc-pvdz', spin=spin, verbose=0)
mol = mk()
mf = scf.RHF(mol).run(conv_tol=1e-11)
n = mol.nelectron // 2
i, a = n - 1, n                       # HOMO, LUMO
ncas, ncore = 6, n - 3                # CAS(6,6): 3 occupied + 3 virtual orbitals

print('%-8s %-6s %10s %10s' % ('model', 'state', 'omega', 'RO-OBDF'))
for name, kw in (('OBMP2', dict(c_os=1., c_ss=1.)), ('O2BMP2', dict(c_os=1.2, c_ss=0.))):
    gs = pycmf.OBMP2(mf, **kw).run()
    e_gs_df = solve_cas(build_roobdf(gs, ncas, ncore), 0, nroots=1)[0][0]

    # open-shell singlet
    s = ROSSOBMP2(mf, i, a, **kw)
    s.kernel()
    H = build_ross_obdf(s, ncas, ncore)
    e, c, occ, _ = solve_cas(H, 0, nroots=4)
    k, _ = pick_root(occ, H.ref_occ)            # root with the reference occupations
    print('%-8s %-6s %10.3f %10.3f' % (name, 'S1', (s.e_tot - gs.e_tot) * EV, (e[k] - e_gs_df) * EV))

    # triplet: high-spin RO with the excited configuration (M_S = 1 molecule)
    t = ESROOBMP2(scf.ROHF(mk(2)), mf.mo_coeff, configuration(mf, [i], [a])).set(**kw).run()
    H = build_roobdf(t, ncas, ncore)
    e, c, occ, _ = solve_cas(H, 2, nroots=4, ms=1)
    k, _ = pick_root(occ, H.ref_occ)
    print('%-8s %-6s %10.3f %10.3f   <S^2> = %.3f' % (name, 'T1', (t.e_tot - gs.e_tot) * EV,
                                                     (e[k] - e_gs_df) * EV, t.spin_square()[0]))

    # closed-shell double excitation HOMO^2 -> LUMO^2
    mfr = scf.ROHF(mol)
    mfr.mo_coeff, mfr.mo_occ, mfr.e_tot = mf.mo_coeff, mf.mo_occ, mf.e_tot
    d = ESROOBMP2(mfr, mf.mo_coeff, configuration(mf, [i, i], [a, a])).set(**kw)
    d.freeze_pairs = [(a, i)]
    d.run()
    print('%-8s %-6s %10.3f' % (name, 'D', (d.e_tot - gs.e_tot) * EV))

# double hybrid (B2GP-PLYP parameters), singlet and triplet
gs = pycmf.OBDH(mf, ax=.65, ac=.36).run()
s = ROSSOBDH(mf, i, a, ax=.65, ac=.36)
s.kernel()
t = ESROOBDH(scf.ROHF(mk(2)), mf.mo_coeff, configuration(mf, [i], [a]), ax=.65, ac=.36).run()
print('%-8s %-6s %10.3f' % ('OBDH', 'S1', (s.e_tot - gs.e_tot) * EV))
print('%-8s %-6s %10.3f' % ('OBDH', 'T1', (t.e_tot - gs.e_tot) * EV))
