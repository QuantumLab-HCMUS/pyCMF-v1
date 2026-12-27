'''N2/cc-pVDZ, N 1s frozen, at Larsen's FCI distances (bohr; Larsen et al., JCP 112, 1107 (2000),
as tabulated in Li & Evangelista, JCP 144, 164114 (2016)), passed as r_bohr * BOHR at full precision.'''
import os
import sys

import numpy
from pyscf import gto, scf, symm
from pyscf.data.nist import BOHR

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run3  # noqa: E402

RB = (1.8, 2.018, 2.118, 2.218, 2.4, 2.7, 3.0, 3.3, 3.6)


def fci_ref(rb):
    return run3.FCI_N2FC[round(rb * BOHR, 4)]


def n2(rb):
    r = rb * BOHR
    mol = gto.M(atom='N 0 0 0; N 0 0 %.17g' % r, basis='cc-pvdz', symmetry='D2h', verbose=0)
    hf = scf.RHF(mol)
    hf.irrep_nelec = {'Ag': 6, 'B1u': 4, 'B2u': 2, 'B3u': 2}
    hf.run(conv_tol=1e-11)
    return mol, hf


def labels(mol, hf, C):
    '''irrep names, irrep ids, Fock diagonal, RHF occupation of the columns of C.'''
    name = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, C))
    ids = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    e = numpy.einsum('pi,pq,qi->i', C, hf.get_fock(), C)
    S = hf.get_ovlp()
    occ = numpy.einsum('pi,pq,qr,rs,si->i', C, S, hf.make_rdm1(), S, C)
    return name, ids, e, occ


def frozen_idx(hf, C, ncore, nfz=2):
    core_e = [numpy.dot(C[:, k], hf.get_fock().dot(C[:, k])) for k in range(ncore)]
    return numpy.argsort(core_e)[:nfz]
