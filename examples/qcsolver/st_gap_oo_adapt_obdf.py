"""Adiabatic singlet-triplet gaps E(1A1) - E(3B1) of AH2 molecules with
OO-ADAPT + OBDF (cc-pVDZ, CAS(6,6)).

    python st_gap_oo_adapt_obdf.py CH2 [adapt|fci] [ref]

  adapt : ADAPT-VQE in the orbital step and on H_OBDF (statevector)
  fci   : CASSCF orbitals and an exact solution of H_OBDF (fast)
  ref   : also frozen-core FCI and SC-NEVPT2 for comparison

Singlet 1A1: RHF -> ROBDF.  Triplet 3B1: ROHF -> UOBDF, solved spin pure in the
common CASSCF active orbitals.  The CAS(6,6) holds the lowest 3 a1, 1 b1 and 2 b2
orbitals above the frozen core (check them with the molden file written for
each state: <name>_<state>_cas.molden).
"""

import sys

import numpy
from pyscf import gto, mcscf, mrpt, scf, symm
from pyscf.tools import molden

from pycmf.qcsolver.oo_adapt import OOADAPTOBDF

HARTREE2KCAL = 627.5095


def ah2(X, r, theta):
    t = numpy.radians(theta / 2)
    return (
        f'{X} 0 0 0; H 0 {r * numpy.sin(t):.6f} {r * numpy.cos(t):.6f}; '
        f'H 0 {-r * numpy.sin(t):.6f} {r * numpy.cos(t):.6f}'
    )


CAS = {'A1': 3, 'B1': 1, 'B2': 2}
# name: (atom, charge, number of core orbitals, core irreps, {state: (2S, r/A, angle/deg)})
MOLECULES = {
    'CH2': ('C', 0, 1, {'A1': 1}, {'3B1': (2, 1.0753, 133.93), '1A1': (0, 1.1089, 101.89)}),
    'NH2+': ('N', 1, 1, {'A1': 1}, {'3B1': (2, 1.03, 150.0), '1A1': (0, 1.05, 108.0)}),
    'SiH2': ('Si', 0, 5, {'A1': 3, 'B1': 1, 'B2': 1}, {'3B1': (2, 1.48, 118.0), '1A1': (0, 1.52, 92.0)}),
    'PH2+': ('P', 1, 5, {'A1': 3, 'B1': 1, 'B2': 1}, {'3B1': (2, 1.41, 122.0), '1A1': (0, 1.43, 93.0)}),
}


def run_state(name, state, oo='fci', ref=False):
    X, charge, ncore, core_irrep, states = MOLECULES[name]
    spin, r, theta = states[state]
    mol = gto.M(atom=ah2(X, r, theta), basis='cc-pvdz', symmetry='C2v', charge=charge, spin=spin, verbose=0)
    mf = (scf.ROHF if spin else scf.RHF)(mol).run(conv_tol=1e-11)
    nelecas = 6
    nb = (nelecas - spin) // 2
    mc0 = mcscf.CASSCF(mf, 6, (nelecas - nb, nb))
    mo = mcscf.sort_mo_by_irrep(mc0, mf.mo_coeff, CAS, core_irrep)
    run = OOADAPTOBDF(mf, 6, (nelecas - nb, nb), mo_coeff=mo)
    run.verbose = 0
    run.oo_solver = run.final_solver = oo
    if oo == 'fci':
        run.wfnsym = 'A1' if spin == 0 else 'B1'
    run.kernel()
    molden.from_mo(mol, f'{name}_{state}_cas.molden', run.mc.mo_coeff, occ=run.mc.mo_occ)
    res = dict(OO=run.e_oo, OBDF=run.e_obdf, OBDF_exact=run.e_obdf_exact)
    if run.adapt is not None:
        res.update(n_grad=run.adapt.n_grad, nops=len(run.adapt.op_indices))
    if ref:
        nv = mrpt.NEVPT(run.mc) if oo == 'fci' else None
        if nv is not None:
            nv.frozen = ncore
            res['NEVPT2'] = run.e_oo + nv.kernel()
        fc = mcscf.CASCI(mf, mol.nao - ncore, (mol.nelec[0] - ncore, mol.nelec[1] - ncore))
        fc.fcisolver.spin = spin
        fc.fcisolver.wfnsym = 'A1' if spin == 0 else 'B1'
        fc.fcisolver.conv_tol = 1e-10
        res['FCI_fc'] = fc.kernel()[0]
    return res


if __name__ == '__main__':
    name = sys.argv[1] if len(sys.argv) > 1 else 'CH2'
    oo = sys.argv[2] if len(sys.argv) > 2 else 'fci'
    ref = len(sys.argv) > 3 and sys.argv[3] == 'ref'
    out = {st: run_state(name, st, oo, ref) for st in ('3B1', '1A1')}
    for st, r in out.items():
        print(
            name, st, ' '.join(f'{k} {v:.8f}' if isinstance(v, float) else f'{k} {v}' for k, v in r.items())
        )
    for key in ('OO', 'OBDF', 'NEVPT2', 'FCI_fc'):
        if key in out['1A1']:
            gap = HARTREE2KCAL * (out['1A1'][key] - out['3B1'][key])
            print(f'{name} gap {key:7s} {gap:8.2f} kcal/mol')
