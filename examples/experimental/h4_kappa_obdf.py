'''Linear H4/cc-pVDZ, equal spacing R: OBDF-FCI CAS(4e,4o) with kappa-regularized
OBMP2 amplitudes, against full CI.'''
import sys
import json
import numpy as np
from multiprocessing import Pool
from pyscf import gto, scf, fci, mcscf, mp as pmp
import pycmf

KAPPAS = [None, 0.5, 1.0, 1.45, 2.0, 3.0]
RS = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]


def kappa_mp2(mf, kappa):
    '''Closed-shell kappa-MP2 correlation energy from canonical RHF orbitals.'''
    m = pmp.MP2(mf)
    eris = m.ao2mo()
    nocc = m.nocc
    e = mf.mo_energy
    ov = np.asarray(eris.ovov).reshape(nocc, e.size - nocc, nocc, e.size - nocc)
    d = e[:nocc, None, None, None] - e[None, nocc:, None, None] + \
        e[None, None, :nocc, None] - e[None, None, None, nocc:]
    f = 1. if kappa is None else np.expm1(kappa * d)**2
    t = ov * f / d
    return np.einsum('iajb,iajb', t, 2 * ov - ov.transpose(0, 3, 2, 1))


def run(R):
    mol = gto.M(atom=[('H', (0, 0, i * R)) for i in range(4)], basis='cc-pvdz',
                verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    out = dict(R=R, e_hf=mf.e_tot)
    out['e_fci'] = fci.FCI(mf).kernel()[0]
    out['e_casci'] = mcscf.CASCI(mf, 4, 4).kernel()[0]
    mc = mcscf.CASSCF(mf, 4, 4)
    mc.conv_tol = 1e-10
    out['e_casscf'] = mc.kernel()[0]
    out['e_mp2'] = mf.e_tot + kappa_mp2(mf, None)
    out['e_kmp2'] = mf.e_tot + kappa_mp2(mf, 1.45)
    for k in KAPPAS:
        key = 'none' if k is None else '%g' % k
        mp = pycmf.OBMP2(mf)
        mp.kappa = k
        mp.max_cycle = 300
        mp.conv_tol = 1e-9
        try:
            mp.kernel()
            ham = pycmf.OBDF(mp, 4, 4)
            e_obdf = ham.kernel()
            gap = mp.mo_energy[2] - mp.mo_energy[1]
            out[key] = dict(conv=bool(mp.converged), e_obmp2=mp.e_tot, e_obdf=e_obdf,
                            gap=gap)
        except Exception as err:  # keep the scan going
            out[key] = dict(conv=False, error=repr(err))
    return out


if __name__ == '__main__':
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as p:
        res = p.map(run, RS)
    json.dump(res, open(sys.argv[2] if len(sys.argv) > 2 else 'h4_kappa.json', 'w'),
              indent=1)
