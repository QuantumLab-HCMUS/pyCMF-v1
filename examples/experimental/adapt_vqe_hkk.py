'''
OBDF-ADAPT-VQE along the H6 dissociation curve with several operator-selection
rules.  The (select, pool) pairs include gradient selection on the SD pool,
the same-pool control needed to judge the H_kk ('fock', 'exact') criteria.

    python adapt_vqe_hkk.py [basis] [r_min] [r_max] [step] [out.json]

Every record holds the number of operators, the energy, the error with respect
to FCI of the same OBDF Hamiltonian, <S^2> and the full ADAPT history.
'''

import json
import sys
import time

import numpy
from pyscf import gto, scf

import pycmf
from pycmf.qcsolver import ADAPTVQE

basis = sys.argv[1] if len(sys.argv) > 1 else '6-31g'
r_min, r_max, step = (float(x) for x in sys.argv[2:5]) if len(sys.argv) > 4 else (1.0, 2.5, 0.1)
out = sys.argv[5] if len(sys.argv) > 5 else f'adapt_h6_{basis}.json'
ncas, nelecas = 6, 6
schemes = [('grad', 'GSD'), ('grad', 'SD'), ('fock', 'SD'), ('exact', 'SD')]

records = []
for r in numpy.arange(r_min, r_max + 1e-9, step):
    mol = gto.M(atom=[['H', (0, 0, i * r)] for i in range(6)], basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mp = pycmf.OBMP2(mf, verbose=0).run()
    ham = pycmf.OBDF(mp, ncas=ncas, nelecas=nelecas).build()
    for select, pool in schemes:
        t0 = time.time()
        av = ADAPTVQE(ham, pool=pool, select=select, hot_start=True)
        av.verbose = 0
        e = av.kernel()
        rec = dict(r=round(float(r), 4), select=select, pool=pool, nops=len(av.op_indices),
                   e_tot=e, e_fci=av.e_fci, err_mha=(e - av.e_fci) * 1e3, s2=av.s2,
                   converged=av.converged, time=time.time() - t0, history=av.history)
        records.append(rec)
        print('r = %.2f  %-5s %-3s  nops = %3d  E - E_FCI = %8.4f mHa  (%.0f s)'
              % (r, select, pool, rec['nops'], rec['err_mha'], rec['time']), flush=True)
        with open(out, 'w') as f:
            json.dump(records, f, indent=1)
