#!/usr/bin/env python
'''RO-OBMP2 and RO-O2BMP2 (experimental): spin-pure high-spin open-shell calculation.'''

from pyscf import gto, scf
import pycmf
from pycmf.mol.roobmp2 import ROOBMP2, ROO2BMP2

mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='cc-pvdz', spin=1, verbose=0)
mf = scf.ROHF(mol).run()
ro = ROOBMP2(mf).run()
uo = pycmf.OBMP2(scf.UHF(mol).run()).run()
print('E(RO-OBMP2) = %.8f   <S^2> = %.6f' % (ro.e_tot, ro.spin_square()[0]))
print('E(U-OBMP2)  = %.8f   <S^2> = %.6f' % (uo.e_tot, uo.spin_square()[0]))

# Spin-opposite-scaled variant
ro2 = ROO2BMP2(mf, c_os=1.2).run()
uo2 = pycmf.O2BMP2(scf.UHF(mol).run(), c_os=1.2).run()
print('E(RO-O2BMP2, c_os=1.2) = %.8f   <S^2> = %.6f' % (ro2.e_tot, ro2.spin_square()[0]))
print('E(U-O2BMP2,  c_os=1.2) = %.8f   <S^2> = %.6f' % (uo2.e_tot, uo2.spin_square()[0]))
