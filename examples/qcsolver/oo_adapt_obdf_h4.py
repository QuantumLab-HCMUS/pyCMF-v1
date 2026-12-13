"""H4 chain / cc-pVDZ: OO-ADAPT-VQE on the bare Hamiltonian -> OBDF once ->
ADAPT-VQE on H_OBDF, with and without the OBDF gradient screening.

    python oo_adapt_obdf_h4.py NCAS R1,R2,...

Prints, per bond length, the errors against FCI (mHa) of CASSCF, OO-ADAPT and
OO-ADAPT + OBDF, and the number of gradients measured by the final ADAPT with
screen='symmetry' (all symmetry-allowed generators) and screen='obdf'
(top screen_frac by the OBMP2 estimate).
"""

import sys

from pyscf import fci, gto, mcscf, scf

from pycmf.qcsolver import ADAPTVQE
from pycmf.qcsolver.oo_adapt import OOADAPTOBDF

ncas = int(sys.argv[1]) if len(sys.argv) > 1 else 4
Rs = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [1.0, 1.5, 2.0]

for R in Rs:
    mol = gto.M(atom=[['H', (0, 0, k * R)] for k in range(4)], basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    e_fci = fci.FCI(mf).kernel()[0]
    cas = mcscf.CASSCF(mf, ncas, 4)
    cas.verbose = 0
    cas.kernel()
    run = OOADAPTOBDF(mf, ncas, 4)
    run.verbose = 0
    run.screen = 'obdf'
    run.kernel()
    sym = ADAPTVQE(run.obdf, screen='symmetry', conv_tol=1e-4)
    sym.verbose = 0
    sym.kernel()
    m = lambda e: 1e3 * (e - e_fci)
    print(
        f'R = {R:.2f}  CASSCF {m(cas.e_tot):7.2f}  OO-ADAPT {m(run.e_oo):7.2f} '
        f'({run.oo_n_grad} grad)  OO-ADAPT+OBDF {m(run.e_obdf):7.2f}  '
        f'grad: symmetry {sym.n_grad}  obdf {run.adapt.n_grad}',
        flush=True,
    )
