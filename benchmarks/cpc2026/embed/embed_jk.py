'''JK-fitting effect on the full-molecule proton affinities of tab:embed (thermo, 28/12).
(a) as in run_embed.py: UHF/UKS with density fitting (cc-pVDZ-JKFIT), correlation on the same DF object;
(b) exact mean field, correlation with the default RI-C basis.'''
import json
import os

from pyscf import dft, gto, scf

import pycmf

HA2KJ = 2625.4996
E = os.path.dirname(os.path.abspath(__file__)) + '/'
HL = {'OBMP2': lambda mf: pycmf.OBMP2(mf, conv_tol=1e-9),
      'OBDH54': lambda mf: pycmf.OBDH(mf, ax=0.5, ac=0.4, conv_tol=1e-9),
      'O2BDH': lambda mf: pycmf.O2BDH(mf, c_os=1.2, ax=0.5, ac=0.4, conv_tol=1e-9)}
e = {}
for nm in ('amine', 'ammonium'):
    st = json.load(open(E + nm + '.json'))
    mol = gto.M(atom=list(zip(st['symbols'], st['coords_ang'])), basis='cc-pvdz', charge=st['charge'],
                verbose=0, max_memory=1500)
    for kind in ('jk', 'exact'):
        mf = scf.UHF(mol)
        ks = dft.UKS(mol, xc='pbe')
        if kind == 'jk':
            mf, ks = mf.density_fit(), ks.density_fit()
        mf.run(conv_tol=1e-11)
        e[(nm, kind, 'PBE')] = ks.run(conv_tol=1e-11).e_tot
        for hl, mk in HL.items():
            m = mk(mf)
            if kind == 'exact':
                m = m.density_fit()
            m.verbose = 0
            e[(nm, kind, hl)] = m.kernel()
            assert m.converged
            print(nm, kind, hl, e[(nm, kind, hl)], flush=True)
out = {}
for hl in ('PBE',) + tuple(HL):
    pa = {k: HA2KJ * (e[('amine', k, hl)] - e[('ammonium', k, hl)]) for k in ('jk', 'exact')}
    out[hl] = dict(pa_jk=pa['jk'], pa_exact=pa['exact'], diff=pa['jk'] - pa['exact'])
    print(hl, json.dumps(out[hl]), flush=True)
json.dump(out, open(E + 'embed_jk.json', 'w'), indent=1)
