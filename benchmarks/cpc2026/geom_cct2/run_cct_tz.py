'''Reference structures: CCSD(T)/cc-pVTZ, frozen core, exact integrals, geomeTRIC.
Energy = E(CCSD(T)) and gradient = analytic CCSD(T) gradient of PySCF (with the (T)
lambda equations), both from the same scanner.  PySCF's own CC gradient scanner returns
the CCSD energy, inconsistent with the CCSD(T) gradient, and is not used.  Start = the
O2BMP2/cc-pVTZ structure (geom_tz).

Usage: python run_cct_tz.py MOLECULE -> geom_cct2/MOLECULE.json
'''
import json
import os
import resource
import sys
import time

from pyscf import cc, gto, lib, scf
from pyscf.data import elements
from pyscf.geomopt.geometric_solver import optimize
from pyscf.grad import ccsd_t as ccsd_t_grad

here = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]
out = os.path.join(here, '%s.json' % name)
if os.path.exists(out):
    sys.exit()
mem = int(os.environ.get('CCT_MEM', '1500'))


def energy_grad(mol, dm0=None, t=None):
    mf = scf.RHF(mol)
    mf.conv_tol, mf.max_memory = 1e-11, mem
    mf.kernel(dm0)
    mycc = cc.CCSD(mf, frozen=elements.chemcore(mol))
    mycc.conv_tol, mycc.conv_tol_normt, mycc.max_memory = 1e-10, 1e-8, mem
    mycc.kernel(*(t or (None, None)))
    assert mycc.converged
    e = mycc.e_tot + mycc.ccsd_t()
    g = ccsd_t_grad.Gradients(mycc)
    g.verbose = 0
    return e, g.kernel(), mf, mycc


class Scanner(lib.GradScanner):
    '''E(CCSD(T)) and its analytic gradient; starts from the previous density and amplitudes.'''
    converged = True                    # shadow the read-only properties of GradScanner
    e_tot = None

    def __init__(self, mol):
        self.mol, self.base = mol, self
        self.verbose, self.stdout = 0, mol.stdout
        self._dm, self._t = None, None

    def __call__(self, mol_or_geom, **kwargs):
        mol = mol_or_geom if isinstance(mol_or_geom, gto.MoleBase) else \
            self.mol.set_geom_(mol_or_geom, inplace=False)
        e, de, mf, mycc = energy_grad(mol, self._dm, self._t)
        self._dm, self._t = mf.make_rdm1(), (mycc.t1, mycc.t2)
        self.mol, self.e_tot, self.de = mol, e, de
        return e, de


st = json.load(open(os.path.join(here, '..', 'geom_tz', 'O2BMP2_%s.json' % name)))
mol = gto.M(atom=list(zip(st['symbols'], st['coords_ang'])), basis='cc-pvtz', verbose=0,
            max_memory=mem)
t0 = time.time()
conv = {'convergence_energy': 1e-7, 'convergence_grms': 1e-5, 'convergence_gmax': 2e-5,
        'convergence_drms': 4e-5, 'convergence_dmax': 8e-5}
mol_eq = optimize(Scanner(mol), maxsteps=60, **conv)
e, g, _, _ = energy_grad(mol_eq)
json.dump({'method': 'CCSD(T)', 'molecule': name, 'basis': 'cc-pvtz', 'frozen': 'chemcore',
           'symbols': [mol_eq.atom_symbol(i) for i in range(mol_eq.natm)],
           'coords_ang': mol_eq.atom_coords(unit='Ang').tolist(), 'e_tot': e,
           'max_grad': float(abs(g).max()), 'time_s': time.time() - t0,
           'maxrss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024},
          open(out, 'w'), indent=1)
