'''H2O symmetric stretch, 6-31G, all electrons, HOH angle 104.52 deg (experimental):
RHF, OBMP2, OBDF(4,4)/(6,6)/(8,8)+FCI on the OBMP2 orbitals, CASCI(6,6) on RHF orbitals,
CCSD(T) and exact FCI.  Each point starts from the RHF density of the previous one.

Usage: python run_h2o_fci.py -> h2o_631g.json
'''
import json
import os

import numpy
from pyscf import cc, fci, gto, mcscf, scf

import pycmf

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'h2o_631g.json')
t = numpy.radians(104.52 / 2)
rows, dm = [], None
for r in numpy.round(numpy.arange(0.8, 2.61, 0.1), 2):
    y, z = r * numpy.sin(t), r * numpy.cos(t)
    mol = gto.M(atom='O 0 0 0; H 0 %.8f %.8f; H 0 %.8f %.8f' % (y, z, -y, z),
                basis='6-31g', verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel(dm)
    dm = mf.make_rdm1()
    row = {'R': float(r), 'RHF': mf.e_tot}
    mp = pycmf.OBMP2(mf)
    mp.conv_tol, mp.conv_tol_grad, mp.verbose, mp.max_cycle = 1e-10, 1e-6, 0, 300
    mp.kernel()
    row['OBMP2'], row['OBMP2_conv'] = mp.e_tot, bool(mp.converged)
    for n in (4, 6, 8):
        row['OBDF%d' % n] = pycmf.OBDF(mp, ncas=n, nelecas=n).kernel()
    row['CASCI66'] = mcscf.CASCI(mf, 6, 6).kernel()[0]
    mycc = cc.CCSD(mf)
    mycc.max_cycle = 200
    mycc.kernel()
    row['CCSD_conv'] = bool(mycc.converged)
    row['CCSD(T)'] = mycc.e_tot + mycc.ccsd_t() if mycc.converged else None
    efci, _ = fci.FCI(mf).kernel()
    row['FCI'] = efci
    rows.append(row)
    json.dump(rows, open(out, 'w'), indent=1)
    print('%.2f %s' % (r, ' '.join('%s=%.6f' % (k, v) for k, v in row.items()
                                    if isinstance(v, float) and k != 'R')), flush=True)
