'''tab:ch2 energies with the exact mean field (thermo, 28/12): the geometries of cpc_pycmf/calc/ch2/<M>.json
(optimised with exact mean field), single points all el., fc, fc+FNO 1e-5 / 1e-4, DF only in the correlation.
    python ch2_exact.py  -> ch2_exact.json'''
import json
import os

from pyscf import gto, scf

import pycmf

METHODS = {'OBMP2': (pycmf.OBMP2, {}), 'O2BMP2': (pycmf.O2BMP2, {'c_os': 1.2}),
           'OBDH': (pycmf.OBDH, {'xc': 'B2PLYP'}),
           'OBDH54': (pycmf.OBDH, {'ax': 0.5, 'ac': 0.4}),
           'O2BDH': (pycmf.O2BDH, {'c_os': 1.2, 'ax': 0.5, 'ac': 0.4})}
SETTINGS = {'all': {}, 'fc': {'frozen': 'auto'},
            'fc+fno1e-5': {'frozen': 'auto', 'fno_thresh': 1e-5},
            'fc+fno1e-4': {'frozen': 'auto', 'fno_thresh': 1e-4}}
out = {'pycmf': pycmf.__file__}
for name, (cls, kw) in METHODS.items():
    src = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '%s.json' % name)))
    res = {}
    for st, spin in (('singlet', 0), ('triplet', 2)):
        mol = gto.M(atom=[('CHH'[k], c) for k, c in enumerate(src[st]['coords_ang'])], basis='cc-pvtz',
                    spin=spin, verbose=0)
        mf = (scf.RHF if spin == 0 else scf.UHF)(mol).run(conv_tol=1e-11)
        for lab, opt in SETTINGS.items():
            mp = cls(mf, **kw, **opt).density_fit()
            mp.conv_tol, mp.conv_tol_grad, mp.verbose = 1e-11, 1e-7, 0
            mp.kernel()
            res['%s_%s' % (st, lab)] = float(mp.e_tot)
            res['conv_%s_%s' % (st, lab)] = bool(mp.converged)
    res['gap_kcal'] = {lab: (res['singlet_' + lab] - res['triplet_' + lab]) * 627.5095 for lab in SETTINGS}
    res['gap_kcal_dfmf'] = src['gap_kcal']
    out[name] = res
    print(name, {k: round(v, 3) for k, v in res['gap_kcal'].items()},
          all(v for k, v in res.items() if k.startswith('conv')), flush=True)
json.dump(out, open('ch2_exact.json', 'w'), indent=1)
