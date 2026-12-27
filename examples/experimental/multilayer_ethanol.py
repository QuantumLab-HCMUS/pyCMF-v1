'''
Multilayer DFT > OBMP2 > OBDF/FCI for the O-H stretch of ethanol (cc-pVDZ).

Subsystem A = hydroxyl group (O, H) or CH2OH; environment B = the rest, PBE.
Active space (2e, 2o): sigma(OH), chosen by its weight on the 1s AO of the
hydroxyl hydrogen, and sigma*(OH), chosen by its weight on the valence AOs of
O and H.  References: the same multilayer scheme with all atoms in A
(OBDF-FCI of the full molecule) and CCSD(T).

    python multilayer_ethanol.py [outdir] [h1s]

'h1s' selects both active orbitals by the H 1s weight (first version).
'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import cc, dft, gto, mp, scf

from pycmf.embed import Multilayer

warnings.simplefilter('ignore')
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
VIR_TARGET = None if 'h1s' in sys.argv[2:] else [2, 3]
os.makedirs(OUT, exist_ok=True)

# anti ethanol; atom 3 is the hydroxyl hydrogen
GEOM = [('C', (1.1879, -0.3829, 0.0)), ('C', (0.0000, 0.5526, 0.0)),
        ('O', (-1.1867, -0.2472, 0.0)), ('H', (-1.9237, 0.3850, 0.0)),
        ('H', (2.1181, 0.1840, 0.0)), ('H', (1.1758, -1.0281, 0.8775)),
        ('H', (1.1758, -1.0281, -0.8775)), ('H', (0.0247, 1.1990, 0.8826)),
        ('H', (0.0247, 1.1990, -0.8826))]
R_EQ = float(numpy.linalg.norm(numpy.subtract(GEOM[3][1], GEOM[2][1])))
RS = [0.80, 0.90, round(R_EQ, 3), 1.10, 1.25, 1.40, 1.60, 1.80]
VARIANTS = {   # name: (active atoms, embedding options)
    'full': (list(range(9)), {}),
    'OH': ([2, 3], {}),
    'OH-CL1': ([2, 3], dict(use_cl=True, n_shells=1)),
    'OH-CL2': ([2, 3], dict(use_cl=True, n_shells=2)),
    'CH2OH': ([1, 2, 3, 7, 8], {}),
}


def molecule(r):
    o = numpy.array(GEOM[2][1])
    u = numpy.subtract(GEOM[3][1], o)
    atoms = list(GEOM)
    atoms[3] = ('H', tuple(o + r * u / numpy.linalg.norm(u)))
    return gto.M(atom=atoms, basis='cc-pvdz', verbose=0)


def run(r):
    res = {'r': r}
    mol = molecule(r)
    t0 = time.time()
    hf = scf.RHF(mol).run(conv_tol=1e-11)
    res['rhf'] = hf.e_tot
    res['mp2'] = mp.MP2(hf).run().e_tot
    mycc = cc.CCSD(hf).run(conv_tol=1e-9)
    res['ccsd'] = mycc.e_tot
    res['ccsd_t'] = mycc.e_tot + mycc.ccsd_t()
    ks = dft.UKS(mol, xc='pbe').run(conv_tol=1e-11)
    res['pbe'] = ks.e_tot
    res['t_ref'] = time.time() - t0
    for name, (atoms, kw) in VARIANTS.items():
        t0 = time.time()
        ml = Multilayer(ks, active_atoms=atoms, ncas=2, nelecas=2, cas_target=['3 H 1s'],
                        cas_target_vir=VIR_TARGET, xc_env='pbe', conv_tol=1e-9,
                        max_cycle=200, **kw)
        e = ml.kernel()
        emb = ml.emb
        res[name] = dict(
            e_ml=e, e_obmp2_in_dft=ml.e_obmp2_in_dft,
            e_obmp2_in_dft_sub=ml.e_obmp2_in_dft_subtractive, e_fci_corr=ml.e_fci_corr,
            e_nad=ml.e_nad, e_emb_a=ml.e_emb_a, converged=bool(emb.converged),
            nelec_sub=list(emb.nelec_sub), nmo=int(emb.mo_coeff[0].shape[1]),
            cas=ml.obdf.cas_list[0], s2=float(emb.spin_square()[0]),
            nat_occ=_natocc(ml), time=time.time() - t0)
        print('R=%.3f %-7s E_ML=%.8f  E_OBMP2=%.8f  dFCI=%.5f  nmo=%d  cas=%s  %.0fs' % (
            r, name, e, ml.e_obmp2_in_dft, ml.e_fci_corr, res[name]['nmo'],
            res[name]['cas'], res[name]['time']), flush=True)
    return res


def _natocc(ml):
    '''Natural occupations of the active space (spin-summed 1-RDM of FCI).'''
    obdf = ml.obdf
    dm1a, dm1b = obdf.fcisolver.make_rdm1s(obdf.ci, obdf.ncas, obdf.nelecas)
    return sorted(numpy.linalg.eigvalsh(dm1a + dm1b).tolist(), reverse=True)


if __name__ == '__main__':
    print('R_eq(O-H) = %.4f A' % R_EQ)
    out = []
    for r in RS:
        out.append(run(r))
        json.dump(out, open(os.path.join(OUT, 'ethanol_oh.json'), 'w'), indent=1)
