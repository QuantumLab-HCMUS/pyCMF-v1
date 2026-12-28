'''Water vertical excitations with O2BDH (c_os 1.2, c_ss 0, ax 0.5, ac 0.4, B88/LYP),
aug-cc-pVDZ, experimental equilibrium structure as run_water.py: MOM-UO2BDH + Ziegler sum
rule over the three lowest HF channels, and the spin-pure ROSS singlets (ROSSOBDH).

Usage: python run_water_o2bdh.py -> water/water_avdz_o2bdh.json
'''
import json
import os

from pyscf import gto, scf

import pycmf
from pycmf.mol import excited
from pycmf.mol.roexcited import ROSSOBDH

EV = 27.211386
DH = dict(c_os=1.2, ax=0.5, ac=0.4)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'water_avdz_o2bdh.json')
mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
            basis='aug-cc-pvdz', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-11)
umf = scf.UHF(mol).run(conv_tol=1e-11)
channels = excited.select_channels(umf, 3)
res = {'method': 'O2BDH', **DH, 'channels': [[int(h), int(p), float(g)] for h, p, g in channels]}
gs, recs = excited.ziegler(umf, channels, method=lambda m, **k: pycmf.O2BDH(m, **DH, **k))
res['gs'] = gs.e_tot
res['ziegler'] = [{k: (v.item() if hasattr(v, 'item') else v) for k, v in r.items()
                   if isinstance(v, (int, float, bool, str)) or hasattr(v, 'item')} for r in recs]
rgs = pycmf.O2BDH(mf, **DH)
rgs.verbose = 0
rgs.kernel()
res['gs_r'] = rgs.e_tot
ross = []
for h, p, _ in channels:
    s = ROSSOBDH(mf, h, p, ax=0.5, ac=0.4, c_os=1.2, c_ss=0.)
    s.verbose = 0
    s.kernel()
    ross.append({'hole': int(h), 'particle': int(p), 'e': s.e_tot,
                 'omega_eV': (s.e_tot - rgs.e_tot) * EV, 'converged': bool(s.converged)})
res['ross'] = ross
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
