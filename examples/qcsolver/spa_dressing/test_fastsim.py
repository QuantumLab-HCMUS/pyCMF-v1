"""Checks of fastsim against the dense reference implementation (dressing.py)."""

import numpy as np
import time
import dressing as dr
import fastsim as fs
from run_dressing import SYSTEMS

label, atoms, basis, ncas, nelecas = SYSTEMS['N2_1.75']
h1, h2, ecore, e_casci = dr.active_integrals(atoms, basis, ncas, nelecas)
n, K = ncas, nelecas // 2
sp, fp = dr.Space(n, K), fs.FSpace(n, K)
Hd, Hf = sp.hamiltonian(h1, h2), fs.Hop(h1, h2, n, (K, K))
pairs = [(i, K + i) for i in range(K)]
rng = np.random.default_rng(0)


def build(mod, s):
    if mod is dr:
        blocks = [
            ('px', dr.block_px(s, pairs)),
            ('rot_in', dr.block_rot(s)),
            ('rotc_in', dr.block_rotc(s)),
            ('j', dr.block_jsf(s)),
            ('rot', dr.block_rot(s)),
        ]
    else:
        blocks = [
            ('px', fs.block_px(s, pairs)),
            ('rot_in', fs.block_rot(s)),
            ('rotc_in', fs.block_rotc(s)),
            ('j', fs.block_j_full(s)),
            ('rot', fs.block_rot(s)),
        ]
    return dr.Ansatz('t', blocks)


ad, af = build(dr, sp), build(fs, fp)
assert ad.nparam == af.nparam
x = rng.normal(0, 0.4, ad.nparam)
ed, gd = dr.energy_grad(x, ad.gens, sp.hf(), Hd)
ef, gf = dr.energy_grad(x, af.gens, fp.hf(), Hf)
print('energy dense %.10f fast %.10f diff %.1e' % (ed, ef, ed - ef))
print('gradient max diff dense vs fast %.1e' % np.abs(gd - gf).max())
Cf = dr.prepare(af.gens, x, fp.hf())
Cd = dr.prepare(ad.gens, x, sp.hf())
print('norm %.12f' % np.vdot(Cf, Cf).real)
print('<S2> dense %.8f fast %.8f' % (dr.s2_value(sp.s2_matrix(), Cd), fs.s2_value(fp, Cf)))
# finite-difference gradient of the fast code
k = 17
h = 1e-5
xp, xm = x.copy(), x.copy()
xp[k] += h
xm[k] -= h
fd = (dr.energy_grad(xp, af.gens, fp.hf(), Hf)[0] - dr.energy_grad(xm, af.gens, fp.hf(), Hf)[0]) / (2 * h)
print('FD check param %d: analytic %.8f fd %.8f' % (k, gf[k], fd))
# FCI
e_fci, cf = fs.fci_singlet(h1, h2, n, (K, K))
w = np.linalg.eigvalsh(Hd)
print('FCI fast %.10f dense lowest %.10f casci-ecore %.10f' % (e_fci, w[0], e_casci - ecore))
# rotated-basis identity: E(R psi; H) = E(psi; R^-1 H R)
sl = af.slices['rot']
xin = x[: sl.start]
inner = af.gens[: sl.start]
Cin = dr.prepare(inner, xin, fp.hf())
U = fs.orbital_matrix(n, x[sl])
h1r, h2r = fs.rotate_integrals(h1, h2, U)
Hr = fs.Hop(h1r, h2r, n, (K, K))
e_rot = np.real(np.vdot(Cin.reshape(-1), Hr @ Cin.reshape(-1)))
print('rotated-basis energy %.10f vs %.10f diff %.1e' % (e_rot, ef, e_rot - ef))
# fixed-space solver on the full string set reproduces FCI
print('full-space fixed solve diff %.1e' % (fs.solve_fixed(h1, h2, n, (K, K), fp.strs) - e_fci))
t = time.time()
[dr.energy_grad(x, af.gens, fp.hf(), Hf) for _ in range(5)]
print('fast energy_grad %.4f s' % ((time.time() - t) / 5))
