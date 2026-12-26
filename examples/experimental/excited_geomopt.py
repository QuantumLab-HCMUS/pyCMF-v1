'''
Excited-state geometry optimization with the analytic DF gradients (experimental).

    python excited_geomopt.py                      # demo: HCHO S1 (n -> pi*), ROSS-O2BMP2/cc-pVDZ
    python excited_geomopt.py xyz basis method c_os hole particle tag [kick]

  xyz       xyz file (2 header lines, Angstrom), the ground-state start
  method    ross : ROSS-OB(2)MP2 open-shell singlet, pq_condition='fbar' (pycmf.grad.ROSSGradients)
            esro : ES-RO-OB(2)MP2 M_S = 1 triplet of hole -> particle (pycmf.grad.ROGradients)
            gs   : closed-shell OB(2)MP2 ground state (pycmf.grad.Gradients)
  c_os      1 -> OBMP2 (c_ss = 1); otherwise the O2B family (c_ss = 0)
  hole, particle
            RHF orbital indices at the start geometry (0-based); 'auto' = the HOMO and the
            cc-pVDZ RHF LUMO projected onto the virtual space (a compact valence pi*/sigma*,
            not one of the diffuse canonical virtuals of an augmented basis)
  kick      'atom:dx,dy,dz;atom:dx,dy,dz' Cartesian displacements (Angstrom), or 'atom d':
            atom moved by d along the normal of the plane of its two nearest neighbours,
            to leave a symmetry the excited-state minimum may not have (HCHO puckering)

The hole is followed by maximum overlap and the particle by projection of the previous
particle onto the new virtual space (cross-geometry AO overlap).  Correlation by density
fitting (<basis>-ri), exact mean field, all electrons correlated.  geomeTRIC with
E 1e-7 Ha, gradient rms/max 1e-4/3e-4 Ha/Bohr, step rms/max 1.2e-4/1.8e-4 Angstrom
(the GAU_TIGHT gradient criteria stall on the flat excited-state surfaces).
Output: <tag>.log, <tag>.xyz (final geometry), <tag>.json (steps, energies, tracking).
'''

import json
import sys
import time

import numpy
from pyscf import gto, scf
from pyscf.geomopt import as_pyscf_method, geometric_solver

import pycmf
from pycmf.grad import Gradients, ROGradients, ROSSGradients
from pycmf.mol.roexcited import ROSSOBMP2, ESROOBMP2, configuration

# rough start geometry for the demo only (not a reference structure)
HCHO = '''4

C   0.000000   0.000000  -0.603000
O   0.000000   0.000000   0.603000
H   0.000000   0.934000  -1.190000
H   0.000000  -0.934000  -1.190000
'''


def read_xyz(text):
    rows = [r.split() for r in text.split('\n')[2:] if r.strip()]
    return [(r[0], numpy.array([float(v) for v in r[1:4]])) for r in rows]


def kick(atoms, spec):
    atoms = list(atoms)
    if ':' in spec:
        for item in spec.split(';'):
            k, d = item.split(':')
            k = int(k)
            atoms[k] = (atoms[k][0], atoms[k][1] + numpy.array([float(v) for v in d.split(',')]))
        return atoms
    k, d = spec.split()
    k, d = int(k), float(d)
    x = [a[1] for a in atoms]
    dist = [numpy.linalg.norm(x[j] - x[k]) if j != k else 1e9 for j in range(len(atoms))]
    j1, j2 = numpy.argsort(dist)[:2]
    nrm = numpy.cross(x[j1] - x[k], x[j2] - x[k])
    if numpy.linalg.norm(nrm) < 1e-8:
        nrm = numpy.cross(x[j1] - x[k], [1., .3, .1])
    atoms[k] = (atoms[k][0], x[k] + d * nrm / numpy.linalg.norm(nrm))
    return atoms


def rotate_in(mf, v, lo, hi):
    '''Rotate the canonical orbitals lo:hi of mf so that orbital lo is the normalized
    projection onto them of a vector given by its overlaps v_mu = <mu|ref>; the others are
    re-canonicalized.  Returns the norm of the projection.'''
    C, eps = mf.mo_coeff[:, lo:hi], mf.mo_energy[lo:hi]
    x = C.T.dot(v)
    w = float(numpy.linalg.norm(x))
    x /= w
    q = numpy.linalg.qr(numpy.column_stack([x, numpy.eye(len(x))]))[0][:, 1:len(x)]
    e2, u = numpy.linalg.eigh(q.T.dot(numpy.diag(eps)).dot(q))
    mf.mo_coeff, mf.mo_energy = mf.mo_coeff.copy(), mf.mo_energy.copy()
    mf.mo_coeff[:, lo:hi] = C.dot(numpy.column_stack([x, q.dot(u)]))
    mf.mo_energy[lo:hi] = numpy.concatenate([[x.dot(eps * x)], e2])
    return w


class Optimizer:
    def __init__(self, atoms, basis, method, c_os, hole='auto', particle='auto', tag='geomopt'):
        self.mol0 = gto.M(atom=[[a, c] for a, c in atoms], basis=basis, verbose=0,
                          max_memory=4000, symmetry=False)
        self.method, self.hole, self.particle, self.tag = method, hole, particle, tag
        self.aux = basis + '-ri'
        self.c_os = c_os
        self.kw = dict(c_os=1., c_ss=1.) if c_os == 1. else dict(c_os=c_os, c_ss=0.)
        self.prev = self.dm = self.cpq = None
        self.steps = []
        self.log = open(tag + '.log', 'a')

    def say(self, *x):
        s = time.strftime('%H:%M:%S ') + ' '.join(str(v) for v in x)
        print(s, flush=True)
        self.log.write(s + '\n')
        self.log.flush()

    def rhf(self, mol):
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-11
        dm0 = None if self.prev is None else scf.addons.project_dm_nr2nr(self.prev, self.dm, mol)
        mf.kernel(dm0)
        self.dm = mf.make_rdm1()
        return mf

    def pick(self, mol, mf):
        n = mol.nelectron // 2
        if self.prev is None:
            i = n - 1 if self.hole == 'auto' else int(self.hole)
            if self.particle == 'auto':
                ref = mol.copy()
                ref.basis = 'cc-pvdz'
                ref.build()
                fr = scf.RHF(ref).run(conv_tol=1e-9)
                v = gto.intor_cross('int1e_ovlp', mol, ref).dot(fr.mo_coeff[:, n])
            else:
                v = mol.intor('int1e_ovlp').dot(mf.mo_coeff[:, int(self.particle)])
            oi, oa = 1., rotate_in(mf, v, n, mol.nao)
            r2 = mf.mo_coeff[:, n].dot(mol.intor('int1e_r2')).dot(mf.mo_coeff[:, n])
            self.say('particle: projection %.3f, eps %.2f eV, <r2> %.0f Bohr^2'
                     % (oa, mf.mo_energy[n] * 27.2114, r2))
        else:
            s12 = gto.intor_cross('int1e_ovlp', self.prev, mol)
            ci, ca = self.cpq
            ov = abs(ci.dot(s12).dot(mf.mo_coeff[:, :n]))
            i, oi = int(numpy.argmax(ov)), float(ov.max())
            oa = rotate_in(mf, ca.dot(s12), n, mol.nao)
        self.cpq = (mf.mo_coeff[:, i].copy(), mf.mo_coeff[:, n].copy())
        return i, n, oi, oa

    def energy_grad(self, mol):
        t0 = time.time()
        mf = self.rhf(mol)
        i, a, oi, oa = self.pick(mol, mf)
        tol = dict(conv_tol=1e-10, conv_tol_grad=1e-7, max_cycle=300)
        if self.method == 'ross':
            r = ROSSOBMP2(mf, i, a, pq_condition='fbar', **tol, **self.kw)
            r.mp.density_fit(self.aux)
            r.kernel()
            e, conv, g = r.e_tot, r.converged, ROSSGradients(r).kernel()
        elif self.method == 'esro':
            molt = mol.copy()
            molt.spin = 2
            molt.build()
            mp = ESROOBMP2(scf.ROHF(molt), mf.mo_coeff, configuration(mf, [i], [a]))
            mp = mp.set(**self.kw).density_fit(self.aux)
            mp.conv_tol, mp.conv_tol_grad, mp.max_cycle = 1e-10, 1e-7, 300
            mp.kernel()
            e, conv, g = mp.e_tot, mp.converged, ROGradients(mp).kernel()
        else:
            mp = pycmf.OBMP2(mf, **self.kw).density_fit(self.aux)
            mp.conv_tol, mp.conv_tol_grad, mp.max_cycle = 1e-10, 1e-7, 300
            mp.kernel()
            e, conv, g = mp.e_tot, mp.converged, Gradients(mp).kernel()
        self.prev = mol.copy()          # geomeTRIC may move the same Mole in place
        st = dict(step=len(self.steps), e=float(e), conv=bool(conv), gmax=float(abs(g).max()),
                  hole=i, particle=a, ov_hole=oi, ov_particle=oa, t=time.time() - t0)
        self.steps.append(st)
        self.say('step %d E %.10f conv %s |g|max %.2e hole %d (%.3f) particle %d (%.3f) %.0f s'
                 % (st['step'], e, conv, st['gmax'], i, oi, a, oa, st['t']))
        if not conv:
            self.say('WARNING: not converged at this step')
        if min(oi, oa) < .9:
            self.say('WARNING: state tracking overlap < 0.9')
        return e, g

    def run(self):
        self.say('excited_geomopt', self.method, self.c_os, 'nao', self.mol0.nao)
        fake = as_pyscf_method(self.mol0, self.energy_grad)
        conv, mol = geometric_solver.kernel(
            fake, maxsteps=100, convergence_energy=1e-7, convergence_grms=1e-4,
            convergence_gmax=3e-4, convergence_drms=1.2e-4, convergence_dmax=1.8e-4)
        c = mol.atom_coords(unit='Angstrom')
        e = self.steps[-1]['e']
        with open(self.tag + '.xyz', 'w') as f:
            f.write('%d\n%s c_os %g E %.10f converged %s\n' % (mol.natm, self.method, self.c_os,
                                                               e, conv))
            for k in range(mol.natm):
                f.write('%-2s %14.8f %14.8f %14.8f\n' % (mol.atom_symbol(k), *c[k]))
        xyz = [[mol.atom_symbol(k), *map(float, c[k])] for k in range(mol.natm)]
        with open(self.tag + '.json', 'w') as f:
            json.dump(dict(converged=bool(conv), steps=self.steps, xyz=xyz), f, indent=1)
        self.say('DONE converged %s E %.10f steps %d' % (conv, e, len(self.steps)))
        return conv, mol


if __name__ == '__main__':
    if len(sys.argv) < 8:
        Optimizer(kick(read_xyz(HCHO), '0 0.05'), 'cc-pvdz', 'ross', 1.2, tag='hcho_s1').run()
    else:
        xyz, basis, method, c_os, hole, part, tag = sys.argv[1:8]
        atoms = read_xyz(open(xyz).read())
        if len(sys.argv) > 8:
            atoms = kick(atoms, ' '.join(sys.argv[8:]))
        Optimizer(atoms, basis, method, float(c_os), hole, part, tag).run()
