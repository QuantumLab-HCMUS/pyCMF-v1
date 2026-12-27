"""
Does an SPA reference give better samples for sample-based quantum diagonalisation (SQD)
than a Hartree-Fock reference, under the same Jastrow dressing?

Usage: python run_sqd_study.py <key>
       (run with the pyCMF venv python: needs ffsim for the CCSD baseline)

Noiseless statevector study. For every circuit state:
  1. sample M determinants from |psi|^2;
  2. take the union U of the alpha and beta strings (closed-shell SQD);
  3. diagonalise H in the space U x U (pyscf selected_ci.kernel_fixed_space,
     the solver used by qiskit-addon-sqd).
Two sampling bases are compared:
  own  the orbital basis before the final real orbital rotation of the ansatz (H is rotated classically);
  MO   the canonical Hartree-Fock orbitals (the final rotation is part of the circuit).
Reference curves: 'oracle' = the m strings of largest marginal weight in the exact ground state of that basis.

Circuit states
  LUCJ(CCSD), UCJ(CCSD)   standard practice: parameters from CCSD t2/t1 (ffsim), HF reference, MO basis only
  HF+locJ, HF+uCJ         variationally optimised, HF reference
  SPA-OO                  the SPA state alone (K CNOT in the hard-core-boson register;
                          K + n with the decode to JW)
  SPA+locJ, SPA+uCJ       variationally optimised, SPA reference
locJ: on-site + nearest-neighbour spin-free Jastrow; uCJ: all pairs. One layer, complex inner rotation.
"""

import sys
import json
import time
import numpy as np
from scipy.optimize import minimize
from pyscf import gto, scf, mcscf, ao2mo, cc
import dressing as dr
import fastsim as fs

SYSTEMS = {}
for nh in (6, 8, 10):
    for R in (1.0, 2.0):
        SYSTEMS['H%d_%.1f' % (nh, R)] = (
            'H%d R=%.1f' % (nh, R),
            [('H', (0, 0, R * i)) for i in range(nh)],
            '6-31g',
            nh,
            nh,
        )
for R in (1.10, 1.75):
    SYSTEMS['N2v_%.2f' % R] = ('N2 (10e,8o) R=%.2f' % R, [('N', (0, 0, 0)), ('N', (0, 0, R))], '6-31g', 8, 10)


def optimise(ans, C0, H, warm=None, n_starts=4, seed=0, scales=(0.05, 0.2, 0.5), maxiter=2000):
    rng = np.random.default_rng(seed)
    x_warm = ans.embed(warm)
    new = np.ones(ans.nparam, dtype=bool)
    for b in warm or {}:
        if b in ans.slices:
            new[ans.slices[b]] = False
    starts = [x_warm.copy()]
    for k in range(1, n_starts):
        x = x_warm.copy()
        x[new] += rng.normal(0.0, scales[(k - 1) % len(scales)], int(new.sum()))
        starts.append(x)
    best = None
    for x0 in starts:
        res = minimize(
            dr.energy_grad,
            x0,
            args=(ans.gens, C0, H),
            jac=True,
            method='BFGS',
            options={'gtol': 1e-6, 'maxiter': maxiter},
        )
        if best is None or res.fun < best.fun - 1e-12:
            best = res
    return best.fun, best.x


def main(key, n_starts=None):
    label, atoms, basis, ncas, nelecas = SYSTEMS[key]
    t0 = time.time()
    mol = gto.M(atom=atoms, basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, ncas, nelecas)
    h1, ecore = mc.get_h1eff()
    h2 = ao2mo.restore(1, mc.get_h2eff(), ncas)
    n, K = ncas, nelecas // 2
    nelec = (K, K)
    sp = fs.FSpace(n, K)
    H = fs.Hop(h1, h2, n, nelec)
    e_fci, c_fci = fs.fci_singlet(h1, h2, n, nelec)
    C0 = sp.hf()
    e_hf = float(np.real(np.vdot(C0.reshape(-1), H @ C0.reshape(-1))))
    if n_starts is None:
        n_starts = 5 if sp.d < 10000 else 3
    print(
        '%s: n=%d K=%d dim=%d strings=%d  E_FCI=%.6f  HF err %.1f mHa'
        % (label, n, K, sp.d, sp.ds, e_fci + ecore, (e_hf - e_fci) * 1e3),
        flush=True,
    )

    def energy(C, Hx=H):
        return float(np.real(np.vdot(C.reshape(-1), Hx @ C.reshape(-1))))

    states = {}  # name -> dict(C_mo, C_own, U, err, s2, nparam)

    # ---- standard practice: (L)UCJ with CCSD amplitudes, via ffsim
    try:
        import ffsim

        nmo = mf.mo_coeff.shape[1]
        frozen = [i for i in range(nmo) if not (mc.ncore <= i < mc.ncore + ncas)]
        ccsd = cc.CCSD(mf, frozen=frozen or None)
        ccsd.max_cycle = 200
        ccsd.kernel()
        print(
            '  CCSD converged %s, err %.3f mHa' % (ccsd.converged, (ccsd.e_tot - ecore - e_fci) * 1e3),
            flush=True,
        )
        loc = ([(p, p + 1) for p in range(n - 1)], [(p, p) for p in range(n)])
        for name, ip in (('LUCJ(CCSD)', loc), ('UCJ(CCSD)', None)):
            op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(
                ccsd.t2, t1=ccsd.t1, n_reps=1, interaction_pairs=ip
            )
            vec = ffsim.apply_unitary(ffsim.hartree_fock_state(n, nelec), op, norb=n, nelec=nelec)
            C = np.asarray(vec).reshape(sp.ds, sp.ds)
            states[name] = dict(
                C_mo=C, C_own=None, U=None, err=(energy(C) - e_fci) * 1e3, s2=fs.s2_value(sp, C), nparam=0
            )
    except Exception as exc:  # report, do not hide
        print('  CCSD/ffsim baseline skipped: %s: %s' % (type(exc).__name__, exc), flush=True)

    # ---- variational ansaetze (final rotation real, so the "own" basis is a real orbital basis)
    rot, rotc = fs.block_rot(sp), fs.block_rotc(sp)
    jloc, jfull = fs.block_j_local(sp), fs.block_j_full(sp)
    npair = min(K, n - K)
    pairs = [(K - npair + j, K + j) for j in range(npair)]
    px = fs.block_px(sp, pairs)

    def add(name, ans, x):
        sl = ans.slices['rot']
        assert sl.stop == ans.nparam
        C_own = dr.prepare(ans.gens[: sl.start], x[: sl.start], C0)
        C_mo = dr.prepare(ans.gens[sl.start :], x[sl], C_own)
        states[name] = dict(
            C_mo=C_mo,
            C_own=C_own,
            U=fs.orbital_matrix(n, x[sl]),
            err=(energy(C_mo) - e_fci) * 1e3,
            s2=fs.s2_value(sp, C_mo),
            nparam=sl.start,
        )
        print(
            '  %-11s state err %9.3f mHa  <S2> %7.4f  circ.params %3d  [%.0fs]'
            % (name, states[name]['err'], states[name]['s2'], sl.start, time.time() - t0),
            flush=True,
        )

    a = dr.Ansatz('SPA', [('px', px)])
    e0, x0 = optimise(a, C0, H, n_starts=6, seed=1)
    a = dr.Ansatz('SPA-OO', [('px', px), ('rot', rot)])
    e1, x1 = optimise(a, C0, H, warm={'px': x0}, n_starts=8, seed=2)
    base = a.split(x1)
    add('SPA-OO', a, x1)
    mid = {
        'locJ': [('rot_in', rot), ('rotc_in', rotc), ('j', jloc)],
        'uCJ': [('rot_in', rot), ('rotc_in', rotc), ('j', jfull)],
    }
    sols = {}
    for ref in ('SPA', 'HF'):
        for jn in ('locJ', 'uCJ'):
            blocks = ([('px', px)] if ref == 'SPA' else []) + mid[jn] + [('rot', rot)]
            a = dr.Ansatz(ref + jn, blocks)
            warm = dict(base) if ref == 'SPA' else None
            e, x = optimise(a, C0, H, warm=warm, n_starts=n_starts, seed=40 + len(sols))
            if jn == 'uCJ' and (ref, 'locJ') in sols:  # the local solution embedded in the full Jastrow
                w = dict(sols[(ref, 'locJ')])
                jl = w.pop('j')
                jf = np.zeros(len(jfull))
                labels = [g.label for g in jfull]
                for g, val in zip(jloc, jl):
                    jf[labels.index(g.label)] = val
                w['j'] = jf
                e2, x2 = optimise(a, C0, H, warm=w, n_starts=1, seed=0)
                if e2 < e:
                    e, x = e2, x2
            sols[(ref, jn)] = a.split(x)
            add('%s+%s' % (ref, jn), a, x)

    # ---- SQD
    shots_list = [30, 100, 300, 1000, 3000, 10000, 30000, 100000]
    sizes = sorted({int(round(s)) for s in np.geomspace(4, sp.ds, 12)})
    out = dict(
        label=label,
        n=n,
        K=K,
        dim=sp.d,
        nstrings=sp.ds,
        e_fci=e_fci + ecore,
        hf_err_mHa=(e_hf - e_fci) * 1e3,
        states={},
        oracle={},
    )
    out['oracle']['MO'] = fs.oracle_curve(sp, c_fci, h1, h2, nelec, sizes, e_fci)
    print(
        '  oracle MO   : ' + '  '.join('%d:%.2f' % (r['nstr'], r['err_mHa']) for r in out['oracle']['MO']),
        flush=True,
    )
    for si, (name, st) in enumerate(states.items()):
        rec = dict(state_err_mHa=st['err'], S2=st['s2'], nparam=st['nparam'], sqd={})
        rec['sqd']['MO'] = fs.sqd_curve(sp, st['C_mo'], h1, h2, nelec, shots_list, 5, 100 + si, e_fci)
        if st['C_own'] is not None:
            h1r, h2r = fs.rotate_integrals(h1, h2, st['U'])
            rec['sqd']['own'] = fs.sqd_curve(sp, st['C_own'], h1r, h2r, nelec, shots_list, 5, 200 + si, e_fci)
            _, c_own = fs.fci_singlet(h1r, h2r, n, nelec)
            out['oracle'][name] = fs.oracle_curve(sp, c_own, h1r, h2r, nelec, sizes, e_fci)
        out['states'][name] = rec
        for b, curve in rec['sqd'].items():
            print(
                '  %-11s %-3s: ' % (name, b)
                + '  '.join('%d|%.0f|%.2f' % (r['shots'], r['nstr'], r['err_mHa']) for r in curve)
                + '   [%.0fs]' % (time.time() - t0),
                flush=True,
            )
        if name in out['oracle']:
            print(
                '  %-11s oracle own: ' % name
                + '  '.join('%d:%.2f' % (r['nstr'], r['err_mHa']) for r in out['oracle'][name]),
                flush=True,
            )
    json.dump(out, open('sqd_%s.json' % key, 'w'), indent=1)
    print(
        'done %s in %.0f s   (SQD entries: shots|mean strings|mean error mHa)' % (label, time.time() - t0),
        flush=True,
    )


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
