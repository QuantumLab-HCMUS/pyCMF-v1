'''Finite-field dipoles of eOBDF3+<W3>_0 (<W3> with the CASCI state of each field) for the entries of the
published dip_*.json files (same SCF, CASCI natural orbitals and field as dipole.energies).
    python dip_w3z.py out.json
Stores Ep/Em of eOBDF3 (check against the file), eOBDF3+<W3> and eOBDF3+<W3>0 and the dipoles.'''
import glob
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import lib, mcscf, symm

import dipole
import screen
import st_gap
from obdf2 import Downfold
from obdf3 import ActiveSpace, sym_eigh

warnings.simplefilter('ignore')
lib.num_threads(2)
D = os.path.dirname(os.path.abspath(__file__)) + '/'


def energies(name, label, geo, F):
    m = st_gap.MOL[name]
    nfz, (ncas_el, ncas) = m['nfz'], m['nact']
    mol, mf, orbsym, z = dipole.scf_field(name, label, geo, F)
    spin, wfnsym = st_gap.target(name, label, mol, mf, orbsym)
    nel = st_gap.nelec(ncas_el, spin)
    ts = spin / 2.
    cas = mcscf.CASCI(mf, ncas, nel)
    C = mcscf.sort_mo_by_irrep(cas, mf.mo_coeff, m['cas_irrep'], m['core_irrep'])
    cas.fcisolver.wfnsym, cas.fcisolver.spin, cas.fcisolver.conv_tol = wfnsym, spin, 1e-13
    cas.kernel(C)
    dm = cas.fcisolver.make_rdm1(cas.ci, ncas, nel)
    osym = numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
    osa = osym[nfz:nfz + ncas]
    occ, U = sym_eigh(dm, osa)
    C = C.copy()
    C[:, nfz:nfz + ncas] = C[:, nfz:nfz + ncas].dot(U)
    asp = ActiveSpace(ncas, nel, osa, wfnsym)
    df = Downfold(mol, C, nfz, ncas, ncas_el)
    df.frozen = nfz
    df.h = df.h + F * dipole.so(C.T.dot(z).dot(C))
    h3, w = screen.heff3(df, occ)
    e3, vec, _ = asp.solve(*h3, None, target_s=ts)
    _, vec0 = screen.casci_vec(df, asp, occ, ts)
    return ({'eOBDF3': e3, 'eOBDF3+<W3>': e3 + screen.w3exp(asp, w, vec),
             'eOBDF3+<W3>0': e3 + screen.w3exp(asp, w, vec0)}, dipole.axis_sign(mol))


def main(out):
    res = []
    for f in sorted(glob.glob(D + 'dip_*.json')):
        if 'bad' in f:
            continue
        for x in json.load(open(f)):
            t0 = time.time()
            geo, F = tuple(x['geom']), x['F']
            ep, sg = energies(x['mol'], x['state'], geo, F)
            em = energies(x['mol'], x['state'], geo, -F)[0]
            r = {'mol': x['mol'], 'state': x['state'], 'geom': x['geom'], 'F': F, 'Ep': ep, 'Em': em,
                 'FCI': x['FCI'], 'check': max(abs(ep['eOBDF3'] - x['Ep']['eOBDF3']),
                                               abs(em['eOBDF3'] - x['Em']['eOBDF3']))}
            # mu = sg (-(Ep - Em)/2F + nuc): the published eOBDF3 dipole fixes sg * nuc
            snuc = x['eOBDF3'] + sg * (x['Ep']['eOBDF3'] - x['Em']['eOBDF3']) / (2 * F)
            for k in ep:
                r[k] = snuc - sg * (ep[k] - em[k]) / (2 * F)
            res.append(r)
            json.dump(res, open(out, 'w'), indent=1)
            print('%s %s %s  FCI %.4f  ' % (x['mol'], x['state'], x['geom'], x['FCI']) + '  '.join(
                '%s %+.4f' % (k, r[k] - x['FCI']) for k in ep) + '  pub <W3> %+.4f  check %.1e  %.0fs' % (
                x['eOBDF3+<W3>'] - x['FCI'], r['check'], time.time() - t0), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
