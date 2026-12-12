'''Frozen-core DMRG reference for F2/cc-pVDZ (F 1s frozen; SU2, D2h orbital symmetry).
    python dmrg_f2.py R1,R2,... out.json [maxM]'''
import json
import os
import sys
import tempfile
import time

import numpy
from pyblock2._pyscf.ao2mo import integrals as itg
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyscf import gto, scf

SCR = os.path.join(tempfile.gettempdir(), 'eobdf_dmrg_f2')
IRREP_NELEC = {'Ag': 6, 'B1u': 4, 'B2u': 2, 'B3u': 2, 'B2g': 2, 'B3g': 2}


def run(r, maxM):
    mol = gto.M(atom='F 0 0 0; F 0 0 %.4f' % r, basis='cc-pvdz', symmetry='d2h', verbose=0)
    mf = scf.RHF(mol)
    mf.irrep_nelec = IRREP_NELEC
    mf.run(conv_tol=1e-11)
    ncas, nelec, spin, ecore, h1e, g2e, orb_sym = itg.get_rhf_integrals(mf, ncore=2, ncas=None,
                                                                     g2e_symm=1)
    os.makedirs(SCR, exist_ok=True)
    drv = DMRGDriver(scratch=SCR, symm_type=SymmetryTypes.SU2, n_threads=2,
                     stack_mem=3 << 30)
    drv.initialize_system(n_sites=ncas, n_elec=nelec, spin=spin, orb_sym=orb_sym)
    idx = drv.orbital_reordering(h1e, g2e)
    h1e = h1e[idx][:, idx]
    g2e = g2e[idx][:, idx][:, :, idx][:, :, :, idx]
    orb_sym = numpy.array(orb_sym)[idx]
    drv.initialize_system(n_sites=ncas, n_elec=nelec, spin=spin, orb_sym=orb_sym)
    mpo = drv.get_qc_mpo(h1e=h1e, g2e=g2e, ecore=ecore, iprint=0)
    ket = drv.get_random_mps(tag='F2_%.3f' % r, bond_dim=250, nroots=1)
    ms = [m for m in (250, 500, 1000, 1500, 2000) if m <= maxM]
    bond_dims = sum([[m] * 4 for m in ms], [])
    noises = [1e-4] * 4 + [1e-5] * (len(bond_dims) - 8) + [0] * 4
    e = drv.dmrg(mpo, ket, n_sweeps=len(bond_dims), bond_dims=bond_dims,
                 noises=noises[:len(bond_dims)], thrds=[1e-10] * len(bond_dims), iprint=0)
    return float(e), mf.e_tot


if __name__ == '__main__':
    rs = [float(x) for x in sys.argv[1].split(',')]
    maxM = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    out = json.load(open(sys.argv[2])) if os.path.exists(sys.argv[2]) else []
    done = {x['R'] for x in out}
    for r in rs:
        if r in done:
            continue
        t0 = time.time()
        e, ehf = run(r, maxM)
        out.append({'R': r, 'DMRG_fc': e, 'RHF': ehf, 'M': maxM, 'time': time.time() - t0})
        print('R=%.4f  E_DMRG_fc(M=%d) = %.8f  %.0fs' % (r, maxM, e, time.time() - t0), flush=True)
        json.dump(out, open(sys.argv[2], 'w'), indent=1)
