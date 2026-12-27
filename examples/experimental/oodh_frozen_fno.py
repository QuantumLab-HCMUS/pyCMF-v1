#!/usr/bin/env python
'''SOS-OOMP2 (OO-DH with ax = ac = 1, c_ss = 0) with frozen core and frozen
natural virtuals (experimental).

With frozen core, the core orbitals are defined by F_cj = 0 (core-active block
of the Fock matrix) and the multiplier of this constraint enters the relaxed
density, so the orbital gradient stays exact.  Frozen core works with the
amplitude and the Laplace paths.  FNO (fno_thresh / fno_nvir) is available on
the amplitude path only; the natural virtuals are rebuilt in every cycle and
E2(all) - E2(active) is added to the energy.
'''

from pyscf import gto, scf
import pycmf

mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
            basis='cc-pvtz', verbose=0)
mf = scf.UHF(mol).density_fit().run(conv_tol=1e-11)
sos = dict(xc='HF', ac=1., c_os=1.2, c_ss=0., conv_tol=1e-10)

e_ref = pycmf.OODH(mf, **sos).kernel()
print('%-26s %18s %12s' % ('SOS-OOMP2', 'E', 'dE (mEh)'))
print('%-26s %18.10f' % ('all electrons', e_ref))
for label, opt in (('frozen core', {'frozen': 1}),
                   ('frozen core, Laplace', {'frozen': 1, 'laplace': True,
                                             'laplace_nquad': 14}),
                   ('frozen core + FNO 1e-5', {'frozen': 1, 'fno_thresh': 1e-5}),
                   ('frozen core + FNO 1e-4', {'frozen': 1, 'fno_thresh': 1e-4})):
    e = pycmf.OODH(mf, **sos, **opt).kernel()
    print('%-26s %18.10f %12.6f' % (label, e, 1e3 * (e - e_ref)))
