'''Frozen-core FCI/cc-pVDZ equilibrium geometries (Lan 20/12: every geometry optimized or
experimental) for the states whose geometry was neither: CH2 3B1/1A1 (were Sherrill 1998 FCI/TZ2P),
NH and OH+ 1Delta (were the X-state experimental r_e); the X states of NH and OH+ are optimized
too, so that the S-T set has one protocol.
AH2: st_gap.optimise (Nelder-Mead in r, theta); diatomics: bounded Brent in r.  Lan 20/12 (one
geometry protocol
for the whole paper): also the dipole molecules HF, BH, H2O (defined in dipole.py).
    python opt_geoms.py CH2,NH,OH+ out.json'''
import json
import sys

from scipy.optimize import minimize_scalar

import st_gap


def opt1(name, label, tol=1e-5):
    r0 = st_gap.MOL[name]['states'][label][1][0]
    f = lambda r: st_gap.fci_ref(name, label, (float(r),))[0]
    res = minimize_scalar(f, bounds=(r0 - 0.08, r0 + 0.08), method='bounded', options=dict(xatol=tol))
    return (float(res.x),), float(res.fun)


out = {}
if set(sys.argv[1].split(',')) & {'HF', 'BH', 'H2O'}:
    import dipole  # noqa: F401  (adds HF, BH, H2O to st_gap.MOL)
for name in sys.argv[1].split(','):
    for label in st_gap.MOL[name]['states']:
        n = len(st_gap.MOL[name]['states'][label][1])
        geo, e = (st_gap.optimise(name, label, tol=1e-5) if n == 2 else opt1(name, label))
        start = list(st_gap.MOL[name]['states'][label][1])
        out['%s %s' % (name, label)] = dict(geom=list(geo), E_FCI=e, start=start)
        print(name, label, 'geom', ['%.5f' % x for x in geo], 'E_FCI %.10f' % e, flush=True)
        json.dump(out, open(sys.argv[2], 'w'), indent=1)
