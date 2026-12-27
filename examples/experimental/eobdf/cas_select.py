'''Active orbitals of a linear molecule in D2h with complete Lambda pairs (19/12).

mcscf.sort_mo_by_irrep takes the lowest orbitals of each irrep.  The two components of delta_g lie
in Ag (x^2-y^2) and B1g (xy), those of delta_u in B1u and Au, so fixed irrep counts can take one
component of a pair and leave the other out (N2 CAS(10,20) beyond ~1.65 A, F2 CAS(14,20) at all R).
lambda_pairs keeps the irrep counts and, for every selected B1g (Au) orbital whose degenerate
partner is outside the active space, swaps that partner in for the highest-energy non-delta active
orbital of Ag (B1u).  Where the pairs are already complete, the orbitals are returned unchanged.'''
import numpy
from pyscf import mcscf, symm

PAIRS = (('B1g', 'Ag'), ('Au', 'B1u'))   # (delta-only irrep, irrep holding the partner)
DEG = 1e-6                               # Eh; exact degeneracy of the RHF delta pair


def lambda_pairs(cas, mo_coeff, ncas_irrep, ncore_irrep):
    '''sort_mo_by_irrep, then complete the delta pairs; returns (C, swaps), swaps a list of
    (irrep, energy dropped, energy added)'''
    mol, mf = cas.mol, cas._scf
    C = mcscf.sort_mo_by_irrep(cas, mo_coeff, ncas_irrep, ncore_irrep).copy()
    ncore, ncas = cas.ncore, cas.ncas
    e = numpy.einsum('pi,pq,qi->i', C, mf.get_fock(), C)
    lab = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, C))
    act = numpy.zeros(C.shape[1], bool)
    act[ncore:ncore + ncas] = True
    swaps = []
    for only, host in PAIRS:
        partner = numpy.where(lab == host)[0]
        for j in numpy.where(act & (lab == only))[0]:
            deg = [k for k in partner if abs(e[k] - e[j]) < DEG]
            assert len(deg) == 1, (only, e[j], deg)
            k = deg[0]
            if act[k]:
                continue
            # highest active host orbital that is not the partner of an active delta orbital
            dact = numpy.where(act & (lab == only))[0]
            dpart = [i for i in partner if any(abs(e[i] - e[jj]) < DEG for jj in dact)]
            cand = [i for i in partner if act[i] and i not in dpart and i >= ncore]
            out = max(cand, key=lambda i: e[i])
            assert e[out] > 0, 'would drop an occupied orbital'
            C[:, [out, k]] = C[:, [k, out]]
            e[[out, k]] = e[[k, out]]
            swaps.append((host, float(e[k]), float(e[out])))
    return C, swaps
