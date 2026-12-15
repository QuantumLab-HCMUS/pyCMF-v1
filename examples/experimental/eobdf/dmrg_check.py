'''Convergence check of the frozen-core DMRG reference energies (M = 1500 in the paper): the same
setup as dmrg_f2.py / dmrg_n2fc.py, schedule up to M = 2000, then a reverse schedule without noise
(M = 2000, 1500, 1000, 500; two sweeps each) for a linear extrapolation of E in the discarded weight.
    python dmrg_check.py F2|N2 R out.json'''
import json
import os
import sys
import tempfile
import time

import numpy
from pyblock2._pyscf.ao2mo import integrals as itg
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyscf import gto, scf

SYS = {'F2': ('F', {'Ag': 6, 'B1u': 4, 'B2u': 2, 'B3u': 2, 'B2g': 2, 'B3g': 2}, 'dmrg_f2_ccpvdz.json'),
       'N2': ('N', {'Ag': 6, 'B1u': 4, 'B2u': 2, 'B3u': 2}, 'dmrg_n2fc_ccpvdz.json')}
D = os.path.dirname(os.path.abspath(__file__)) + '/'


def run(name, r):
    el, irrep, _ = SYS[name]
    mol = gto.M(atom='%s 0 0 0; %s 0 0 %.4f' % (el, el, r), basis='cc-pvdz', symmetry='d2h', verbose=0)
    mf = scf.RHF(mol)
    mf.irrep_nelec = irrep
    mf.run(conv_tol=1e-11)
    ncas, nelec, spin, ecore, h1e, g2e, orb_sym = itg.get_rhf_integrals(mf, ncore=2, ncas=None, g2e_symm=1)
    scr = os.path.join(tempfile.gettempdir(), 'eobdf_dmrg_check')
    os.makedirs(scr, exist_ok=True)
    drv = DMRGDriver(scratch=scr, symm_type=SymmetryTypes.SU2, n_threads=2, stack_mem=3 << 30)
    drv.initialize_system(n_sites=ncas, n_elec=nelec, spin=spin, orb_sym=orb_sym)
    idx = drv.orbital_reordering(h1e, g2e)
    h1e = h1e[idx][:, idx]
    g2e = g2e[idx][:, idx][:, :, idx][:, :, :, idx]
    drv.initialize_system(n_sites=ncas, n_elec=nelec, spin=spin, orb_sym=numpy.array(orb_sym)[idx])
    mpo = drv.get_qc_mpo(h1e=h1e, g2e=g2e, ecore=ecore, iprint=0)
    ket = drv.get_random_mps(tag='chk_%s_%.3f' % (name, r), bond_dim=250, nroots=1)
    ms = (250, 500, 1000, 1500, 2000)                      # as dmrg_f2.py with maxM = 2000
    bd = sum([[m] * 4 for m in ms], [])
    noises = [1e-4] * 4 + [1e-5] * (len(bd) - 8) + [0] * 4
    e_fwd = drv.dmrg(mpo, ket, n_sweeps=len(bd), bond_dims=bd, noises=noises, thrds=[1e-10] * len(bd),
                     iprint=0)
    b1, w1, en1 = drv.get_dmrg_results()
    rev = sum([[m] * 2 for m in (2000, 1500, 1000, 500)], [])
    drv.dmrg(mpo, ket, n_sweeps=len(rev), bond_dims=rev, noises=[0] * len(rev), thrds=[1e-10] * len(rev),
             tol=0, iprint=0)                            # tol = 0: no early stop, all reverse sweeps
    b2, w2, en2 = drv.get_dmrg_results()
    last = [(int(b2[i]), float(w2[i]), float(numpy.ravel(en2[i])[0])) for i in range(1, len(en2), 2)]
    dw, ee = numpy.array([x[1] for x in last]), numpy.array([x[2] for x in last])
    fit = numpy.polyfit(dw[:3], ee[:3], 1)                  # M = 2000, 1500, 1000
    return dict(R=r, E_fwd_M2000=float(e_fwd), dw_fwd_last=float(w1[-1]),
                fwd=[(int(b), float(w), float(numpy.ravel(x)[0])) for b, w, x in zip(b1, w1, en1)],
                rev_last=last, E_extrap=float(fit[1]), RHF=mf.e_tot)


if __name__ == '__main__':
    name, r, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    t0 = time.time()
    x = run(name, r)
    pub = {round(p['R'], 4): p for p in json.load(open(D + SYS[name][2]))}.get(round(r, 4))
    if pub:
        x['E_M1500_pub'] = pub['DMRG_fc']
    x['time'] = time.time() - t0
    res = json.load(open(out)) if os.path.exists(out) else []
    res.append(x)
    json.dump(res, open(out, 'w'), indent=1)
    print('%s R=%.4f E(M=2000) %.8f dw %.1e  E(M=1500, pub) %s  E_extrap %.8f  %.0fs' % (
        name, r, x['E_fwd_M2000'], x['dw_fwd_last'], '%.8f' % pub['DMRG_fc'] if pub else '-', x['E_extrap'],
        x['time']), flush=True)
    for b, w, e in x['rev_last']:
        print('   M=%4d dw %.2e E %.8f' % (b, w, e), flush=True)
