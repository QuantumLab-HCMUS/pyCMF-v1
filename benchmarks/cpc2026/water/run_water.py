'''Water vertical excitations, aug-cc-pVDZ, experimental equilibrium structure
(r = 0.9578 A, 104.5 deg, as in examples/03-excited_state.py).
MOM-UOBMP2 + Ziegler sum rule, ROSS-OBMP2 (singlets) and NOCI (bare) over the three
lowest HF channels; OBMP2 and O2BMP2 (c_os = 1.2).

Usage: python run_water.py -> water/water_avdz.json
'''
import json
import os

import numpy
from pyscf import gto, scf

import pycmf
from pycmf.mol import excited, noci
from pycmf.mol.roexcited import ROSSOBMP2

EV = 27.211386
out = os.path.join(os.path.dirname(__file__), 'water_avdz.json')
mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
            basis='aug-cc-pvdz', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-11)
umf = scf.UHF(mol).run(conv_tol=1e-11)
channels = excited.select_channels(umf, 3)
res = {'channels': [[int(h), int(p), float(g)] for h, p, g in channels]}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if not hasattr(v, 'kernel')}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (numpy.floating, numpy.integer, numpy.bool_)):
        return x.item()
    if isinstance(x, numpy.ndarray):
        return x.tolist()
    return x


for name, kw in (('OBMP2', {}), ('O2BMP2', {'c_os': 1.2, 'c_ss': 0.})):
    d = {}
    gs, recs = excited.ziegler(umf, channels, method=lambda m, **k: pycmf.OBMP2(m, **kw, **k))
    d['gs'] = gs.e_tot
    d['ziegler'] = clean(recs)
    ross = []
    rgs = pycmf.OBMP2(mf, **kw).run(verbose=0)
    for h, p, _ in channels:
        s = ROSSOBMP2(mf, h, p, **kw)
        s.verbose = 0
        s.kernel()
        ross.append({'hole': int(h), 'particle': int(p), 'e': s.e_tot,
                     'omega_eV': (s.e_tot - rgs.e_tot) * EV, 'converged': bool(s.converged)})
    d['ross'] = ross
    d['gs_r'] = rgs.e_tot
    res[name] = d
    json.dump(res, open(out, 'w'), indent=1)

labels, states = noci.make_basis(umf, [(h, p) for h, p, _ in channels])
m = noci.NOCI(states, labels)
m.kernel('bare')
res['noci_bare'] = {'omega_eV': (m.e_exc * EV).tolist(), 'f': m.f.tolist(),
                    's2': numpy.asarray(m.spin_square).tolist()}
json.dump(res, open(out, 'w'), indent=1)
