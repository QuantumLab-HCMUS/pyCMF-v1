'''Proton affinity of n-butylamine (electronic, no zero-point energy) from projection
embedding: OBMP2-in-PBE and OBDH(B2PLYP)-in-PBE, cc-pVDZ, subsystem grown from the
amino group along the chain, with and without concentric localisation (one shell).
Reference: the same high-level method on the whole molecule.

Usage: python run_embed.py [O2BDH|OBDH54] -> embed/pa_embed.json (OBMP2, OBDH-B2PLYP),
       embed/pa_embed_O2BDH.json (O2BDH, c_os 1.2, ax 0.5, ac 0.4)
       or embed/pa_embed_OBDH54.json (OBDH, ax 0.5, ac 0.4)
'''
import json
import os
import sys
import time
import warnings

import numpy
from pyscf import dft, gto, scf

import pycmf
from pycmf.embed import EmbeddedOBDH, EmbeddedOBMP2

warnings.simplefilter('ignore')
here = os.path.dirname(os.path.abspath(__file__))
opt = sys.argv[1] if len(sys.argv) > 1 else ''
assert opt in ('', 'O2BDH', 'OBDH54'), opt
out = os.path.join(here, 'pa_embed_%s.json' % opt if opt else 'pa_embed.json')
DH54 = dict(ax=0.5, ac=0.4, c_os=1.2, c_ss=0.)
OBDH54 = dict(ax=0.5, ac=0.4)
HA2KJ = 2625.4996


def system(name):
    st = json.load(open(os.path.join(here, name + '.json')))
    assert st['converged'] and st['max_grad'] < 1e-4
    mol = gto.M(atom=list(zip(st['symbols'], st['coords_ang'])), basis='cc-pvdz',
                charge=st['charge'], verbose=0, max_memory=1500)
    mf = scf.UHF(mol).density_fit().run(conv_tol=1e-11)
    xyz = mol.atom_coords()
    heavy = [i for i in range(mol.natm) if mol.atom_symbol(i) != 'H']
    owner = {i: min(heavy, key=lambda j: numpy.linalg.norm(xyz[i] - xyz[j]))
             for i in range(mol.natm)}
    n = next(i for i in heavy if mol.atom_symbol(i) == 'N')
    order = sorted(heavy, key=lambda j: numpy.linalg.norm(xyz[j] - xyz[n]))
    layers = [[i for i in range(mol.natm) if owner[i] in order[:k + 1]]
              for k in range(len(order))]
    return mol, mf, layers


res = {'method': 'projection embedding in PBE, cc-pVDZ, DF', 'rows': []}
sys_ = {nm: system(nm) for nm in ('amine', 'ammonium')}
cases = {'O2BDH': (('O2BDH', EmbeddedOBDH, DH54),),
         'OBDH54': (('OBDH54', EmbeddedOBDH, OBDH54),),
         '': (('OBMP2', EmbeddedOBMP2, {}), ('OBDH', EmbeddedOBDH, {'xc': 'B2PLYP'}))}[opt]
for hl, cls, kw in cases:
    e_full = {}
    for nm, (mol, mf, layers) in sys_.items():
        if hl == 'O2BDH':
            full = pycmf.O2BDH(mf, c_os=1.2, ax=0.5, ac=0.4, conv_tol=1e-9)
        elif hl == 'OBDH54':
            full = pycmf.OBDH(mf, ax=0.5, ac=0.4, conv_tol=1e-9)
        else:
            full = (pycmf.OBMP2 if hl == 'OBMP2' else pycmf.OBDH)(mf, conv_tol=1e-9, **kw)
        full.verbose = 0
        e_full[nm] = full.kernel()
        assert full.converged
    pa_full = HA2KJ * (e_full['amine'] - e_full['ammonium'])
    res['rows'].append({'high': hl, 'layer': 'all', 'cl': False, 'pa_kj': pa_full})
    for k in range(len(sys_['amine'][2]) - 1):
        for use_cl in (False, True):
            e, t, nel = {}, 0., {}
            for nm, (mol, mf, layers) in sys_.items():
                t0 = time.time()
                m = cls(mf, active_atoms=layers[k], xc_env='pbe', use_cl=use_cl, n_shells=1,
                        conv_tol=1e-9, **kw)
                m.verbose = 0
                e[nm] = m.kernel()
                assert m.converged
                t += time.time() - t0
                nel[nm] = list(m.nelec_sub)
            pa = HA2KJ * (e['amine'] - e['ammonium'])
            res['rows'].append({'high': hl, 'layer': k + 1, 'cl': use_cl, 'pa_kj': pa,
                                'err_kj': pa - pa_full, 'nelec_sub': nel, 'time_s': t})
            print(res['rows'][-1], flush=True)
ks = {nm: dft.UKS(mol, xc='pbe').density_fit().run(conv_tol=1e-11).e_tot
      for nm, (mol, mf, layers) in sys_.items()}
res['pa_pbe_kj'] = HA2KJ * (ks['amine'] - ks['ammonium'])
json.dump(res, open(out, 'w'), indent=1)
