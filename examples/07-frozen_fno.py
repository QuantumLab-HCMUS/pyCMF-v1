#!/usr/bin/env python
'''
Frozen core and frozen natural virtuals (FNO) for OBMP2, O2BMP2, OBDH and
O2BDH: singlet-triplet gap of methylene, restricted singlet and unrestricted
triplet.

frozen='auto' (or an integer) keeps the core orbitals out of the amplitudes.
The amplitudes are built only over the active occupied orbitals, so memory
and time drop; the correlation potential still acts on the whole space.

fno_thresh keeps the virtual natural orbitals of the second-order density
with occupation above the threshold (fno_nvir: a fixed number).  The number
is fixed in the first cycle, the frozen virtuals are semicanonicalised
separately, and E2(all) - E2(active) is added to the energy (fno_correct,
default True).  To compare states, use the same threshold for each (or the
same fno_nvir).  1e-5 is the recommended threshold; 1e-4 is cheaper and
coarser.  The FNO error should be checked against the gap, not only against
the total energy, for each new class of molecules.
'''

from pyscf import gto, scf
import pycmf

HARTREE2KCAL = 627.5095
basis = 'cc-pvtz'
triplet = gto.M(atom='C 0 0 0; H 0 0.9972 0.3987; H 0 -0.9972 0.3987',
                basis=basis, spin=2, verbose=0)
singlet = gto.M(atom='C 0 0 0; H 0 0.8623 0.6845; H 0 -0.8623 0.6845',
                basis=basis, spin=0, verbose=0)
mf_s = scf.RHF(singlet).density_fit().run()
mf_t = scf.UHF(triplet).density_fit().run()

methods = (('OBMP2', pycmf.OBMP2, {}),
           ('O2BMP2 c_os=1.2', pycmf.O2BMP2, {'c_os': 1.2}),
           ('OBDH (B2PLYP)', pycmf.OBDH, {}),
           ('O2BDH c_os=1.2', pycmf.O2BDH, {'c_os': 1.2}))
settings = (('all electrons', {}),
            ('frozen core', {'frozen': 'auto'}),
            ('fc + FNO 1e-5', {'frozen': 'auto', 'fno_thresh': 1e-5}),
            ('fc + FNO 1e-4', {'frozen': 'auto', 'fno_thresh': 1e-4}))

print('%-16s %-14s %16s %16s %10s' % ('method', 'setting', 'E(singlet)', 'E(triplet)',
                                       'gap kcal'))
for name, method, kw in methods:
    for label, opt in settings:
        e_s = method(mf_s, **kw, **opt).kernel()
        e_t = method(mf_t, **kw, **opt).kernel()
        print('%-16s %-14s %16.8f %16.8f %10.3f' % (name, label, e_s, e_t,
                                                     (e_s - e_t) * HARTREE2KCAL))
