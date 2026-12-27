'''Frozen-core SHCI (Dice) references for the singlet-triplet set; replaces the DMRG queue (Lan, 17/12).
The Hamiltonian is the frozen-core one of st_gap.run(ref='dmrg'): SCF orbitals of the state
(st_gap.scf_state), the nfz lowest frozen and folded into h1 and the constant.  It is written as an
FCIDUMP with the Molpro irrep numbers of dice_run.MOLPRO and solved by Dice with the input of dice_run.shci
(decreasing eps1, semistochastic PT2); the energy is extrapolated linearly in E_PT2
(dice_run.extrapolate).  Uncertainty reported: |E_extrap - E_tot(last eps1)| + the PT2 standard error of
the last run.
    python st_shci_fc.py NAME LABEL[,LABEL...] out.json [--fci] [--basis B] [--nfz N] [--nproc P]
                         [--eps e1,e2,...] [--geom opt|fixed] [--scan-eps e] [--geo r]
--geo r: fixed bond length r (A) instead of the st_gap.MOL value (implies --geom fixed); F2 1Sigmag+ is
        defined here for the cross-check of the DMRG references
--geom opt (default; Lan 20/12, one geometry protocol for paper 1, FCI impossible for O2/NF in cc-pVDZ):
        r_e of each state at the frozen-core SHCI level: E_tot at one eps1 (--scan-eps, 5e-5) on seven
        points st_gap.MOL r + (-0.03 ... +0.06 step 0.015) A, quartic fit (grid extended if the minimum is
        not interior), then the reference run (all --eps, extrapolated) at the fitted r_e.
        fixed: the st_gap.MOL geometry (validation runs and the probes)
--fci   frozen-core FCI on the same Hamiltonian (validation, small cases only)
--basis, --nfz  override st_gap.MOL (validation of the D2h irrep map in 6-31G)
    python st_shci_fc.py --reparse out.json
re-reads the Dice outputs of out.json (main, partner and geometry-scan runs) with parse_pt and recomputes
the extrapolation (fix of 21/12: a stochastic PT2 that stopped at nPTiter above targetError had been read
as the deterministic PT2 only, O2 1Deltag eps1 1e-4 0.9 mEh too high); nPTiter 200 -> 1000 from 21/12'''
import argparse
import json
import os
import resource
import subprocess
import sys
import time

import numpy
from pyscf import ao2mo, fci, gto, mcscf, scf, symm
from pyscf.tools import fcidump

import st_gap

sys.dont_write_bytecode = True                  # no __pycache__ in the read-only Docs tree
sys.path.insert(0, os.environ.get('DICE_RUN_DIR', '.'))   # dir of dice_run.py (Dice SHCI helper)
import dice_run as DR                           # noqa: E402
sys.dont_write_bytecode = False
D = os.path.dirname(os.path.abspath(__file__))
# cross-check of the frozen-core DMRG references of F2 (dmrg_f2.py: RHF orbitals, F 1s frozen; Lan 20/12)
st_gap.MOL.setdefault('F2', dict(group='D2h', geom=st_gap.diat('F', 'F'), charge=0, nfz=2, nact=(14, 8),
                                 states={'1Sigmag+': (0, (1.412,), {'Ag': 6, 'B1u': 4, 'B2u': 2, 'B3u': 2,
                                                                     'B2g': 2, 'B3g': 2}, 'Ag')}))


def scf_state(name, label, basis, geo=None):
    '''st_gap.scf_state (geometry geo, default st_gap.MOL), with another basis for the validation runs'''
    if basis == 'cc-pvdz':
        return st_gap.scf_state(name, label, geo)
    m = st_gap.MOL[name]
    spin, g, occ, _ = m['states'][label]
    g = geo if geo is not None else g
    open_shell = spin > 0 or (occ is not None and any(isinstance(x, tuple) and x[0] != x[1]
                                                        for x in occ.values()))
    mol = gto.M(atom=m['geom'](*g), basis=basis, symmetry=m['group'], charge=m['charge'],
                spin=2 if open_shell else 0, verbose=0)
    mf = (scf.ROHF if open_shell else scf.RHF)(mol)
    if occ is not None:
        mf.irrep_nelec = occ
    mf.max_cycle = 200
    mf.run(conv_tol=1e-11)
    if not mf.converged:
        mf = mf.newton().run(conv_tol=1e-11)
    return mol, mf, numpy.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff))


def parse_dets(txt, k=6):
    """leading determinants of the variational wave function: [(weight, occupation string)]"""
    blk = txt.split('Printing most important determinants')[-1].split('\n\n')[0].splitlines()
    out = []
    for line in blk:
        t = line.split()
        if len(t) > 2 and t[0].isdigit():
            out.append((float(t[1]), ''.join(t[2:])))
    return out[:k]


def parse_pt(txt):
    '''(E_tot, err, converged) of a Dice output.  A stochastic PT2 that stops at nPTiter above targetError
    prints no final PTEnergy, and dice_run._parse_pt then returns the deterministic part alone: take the
    running average and error of the last iteration instead'''
    if 'Stochastic calculation' not in txt or 'Semistochastic PT calculation converged' in txt:
        return DR._parse_pt(txt) + (True,)
    rows = [t.split() for t in txt[txt.index('Stochastic calculation'):].splitlines()]
    rows = [t for t in rows if len(t) == 6 and t[0].isdigit()]
    return float(rows[-1][3]), float(rows[-1][4]), False


def summarise(runs):
    '''(E_extrap, slope, unc) of [(eps1, E_var, E_tot, err, ...)]: linear in E_PT2 for more than one eps1,
    else E_tot of the single run'''
    if len(runs) > 1:
        e0, slope = DR.extrapolate([r[:4] for r in runs])
        return e0, slope, abs(e0 - runs[-1][2]) + runs[-1][3]
    return runs[0][2], None, runs[0][3]


def reusable(workdir, tag, inp):
    '''a finished Dice run with the same input (nPTiter aside: 200 before 21/12) can be reused; restart after
    the lanes were stopped on 21/12 ~04:35.  The FCIDUMP is rewritten from the same geometry (workdir tag)'''
    fi, fo = (os.path.join(workdir, '%s_%s.dat' % (k, tag)) for k in ('input', 'output'))
    if not (os.path.exists(fi) and os.path.exists(fo)):
        return False
    strip = lambda t: [x for x in t.splitlines() if not x.startswith('nPTiter')]
    txt = open(fo).read()
    return strip(open(fi).read()) == strip(inp) and 'Returning without error' in txt and 'PTEnergy' in txt


def dice(workdir, fcid, dets, irrep, group, spin, eps_list, nproc):
    """the Dice runs of dice_run.shci on an existing FCIDUMP; [(eps1, E_var, E_tot, err, seconds, PT2
    converged)] and the leading determinants of the last run"""
    out = []
    for eps1 in eps_list:
        sched = 'schedule\n0 %.2e\n3 %.2e\n6 %.2e\nend\n' % (eps1 * 10, eps1 * 3, eps1)
        inp = ('nocc %d\n%s\nend\norbitals %s\nnroots 1\npointGroup %s\nirrep %d\nspin %d\n'
               % (len(dets), ' '.join(str(d) for d in dets), fcid, group, irrep, spin)
               + ('Treversal 1\n' if spin == 0 else '') + sched
               + 'davidsonTol 5e-6\ndE 1e-7\nmaxiter 30\n'
               + 'nPTiter 1000\nepsilon2 1.0e-08\nepsilon2Large 2e-5\ntargetError 2.0e-05\n'
               + 'sampleN 200\nnoio\n')
        tag = '%.0e' % eps1
        t0, reuse = time.time(), reusable(workdir, tag, inp)
        if not reuse:
            with open(os.path.join(workdir, 'input_%s.dat' % tag), 'w') as f:
                f.write(inp)
            cmd = ('mpirun --mca btl self,vader --mca pml ob1 --oversubscribe -np %d %s input_%s.dat '
                   '> output_%s.dat 2>&1 < /dev/null' % (nproc, DR.DICE, tag, tag))
            subprocess.run(cmd, shell=True, cwd=workdir, env=DR._dice_env(), check=True)
        txt = open(os.path.join(workdir, 'output_%s.dat' % tag)).read()
        evar, (etot, err, conv) = DR._parse_var(txt), parse_pt(txt)
        out.append((eps1, evar, etot, err, None if reuse else time.time() - t0, conv))
        print('    eps1 %.1e  E_var %.8f  E_tot %.8f +- %.1e  (%s)%s' % (
            out[-1][:4] + ('reused' if reuse else '%.0f s' % out[-1][4],
                           '' if conv else '  PT2 stopped at nPTiter')), flush=True)
    return out, parse_dets(txt)


def shci_state(workdir, fcid, alpha, beta, wfnsym, mol, spin, osym, args):
    """one SHCI state from the reference determinant (alpha, beta); Ms = (na - nb)/2, singlets with
    Treversal 1 (even S), triplets at Ms = 1 (no singlet in that sector)"""
    dsym = 0
    for k in set(alpha) ^ set(beta):
        dsym ^= int(osym[k]) % 10
    assert dsym == wfnsym % 10, 'reference determinant irrep %d, target %d' % (dsym, wfnsym)
    dets = sorted([2 * i for i in alpha] + [2 * i + 1 for i in beta])
    os.makedirs(workdir, exist_ok=True)
    group = mol.groupname.lower()
    t0 = time.time()
    runs, lead = dice(workdir, fcid, dets, DR.MOLPRO[group][wfnsym % 10], group, spin, args.eps, args.nproc)
    e0, slope, unc = summarise(runs)            # one eps1 (geometry scan): E_tot, no extrapolation
    x = dict(irrep=symm.irrep_id2name(mol.groupname, wfnsym), dice_irrep=DR.MOLPRO[group][wfnsym % 10],
             two_S=spin, Ms=(len(alpha) - len(beta)) / 2., Treversal=1 if spin == 0 else None,
             E_extrap=e0, unc=unc, slope=slope, nproc=args.nproc, eps1=list(args.eps),
             runs=[dict(zip(('eps1', 'E_var', 'E_tot', 'err', 't', 'pt_conv'), r)) for r in runs],
             lead_dets=lead, t=time.time() - t0)
    print('  %s Ms=%g Treversal=%s: SHCI extrapolated %.8f +- %.2e (last E_tot %.8f, %.0f s)  lead %s' % (
        x['irrep'], x['Ms'], x['Treversal'], e0, unc, runs[-1][2], x['t'],
        ' '.join('%+.3f %s' % d for d in lead[:3])), flush=True)
    return x


def fci_energy(mol, h1, eri, n, nelec, ecore, osym, wfnsym, spin):
    s = (fci.direct_spin1_symm if spin else fci.direct_spin0_symm).FCI(mol)
    s.wfnsym, s.spin, s.conv_tol, s.max_cycle = wfnsym, spin, 1e-11, 400
    e, ci = s.kernel(h1, ao2mo.restore(1, eri, n), n, nelec, ecore=ecore, orbsym=osym)
    assert numpy.all(s.converged), 'FCI not converged'
    return float(e), float(s.spin_square(ci, n, nelec)[0])


def run(name, label, args, geo=None, eps=None, partner=True, fci_check=None):
    '''SHCI of one state at geometry geo (default st_gap.MOL); eps overrides args.eps; partner: also the
    other 1Delta component; fci_check overrides args.fci'''
    m = st_gap.MOL[name]
    nfz = m['nfz'] if args.nfz is None else args.nfz
    mol, mf, orbsym = scf_state(name, label, args.basis, geo)
    if eps is not None:
        args = argparse.Namespace(**dict(vars(args), eps=list(eps)))
    fci_check = args.fci if fci_check is None else fci_check
    spin, wfnsym = st_gap.target(name, label, mol, mf, orbsym)
    n, ne = mf.mo_coeff.shape[1] - nfz, mol.nelectron - 2 * nfz
    C = mf.mo_coeff
    h1, ecore = mcscf.CASCI(mf, n, ne).get_h1eff(C)
    eri = ao2mo.full(mol, C[:, nfz:])
    group = mol.groupname.lower()
    osym = orbsym[nfz:]
    tag = '%s_%s_%s_fz%d' % (name, label, args.basis.replace('-', ''), nfz)
    if geo is not None:
        tag += '_r' + '_'.join('%.5f' % x for x in geo)
    workdir = os.path.join(D, 'st_shci', 'work', tag)
    os.makedirs(workdir, exist_ok=True)
    fcidump.from_integrals(os.path.join(workdir, 'FCIDUMP'), h1, eri, n, ne, nuc=ecore, ms=spin,
                           orbsym=[DR.MOLPRO[group][int(x) % 10] for x in osym], tol=1e-15)
    print('%s %s (%s, %d frozen, %d e in %d orbitals, 2S=%d)' % (name, label, args.basis, nfz, ne, n, spin),
          flush=True)
    # reference determinant: aufbau of the SCF occupations (dice_run.shci); a singlet with an ROHF occupation
    # (1Delta) -> the closed-shell pi_x^2 determinant (A1 / Ag component)
    na, nb = (ne + spin) // 2, (ne - spin) // 2
    occ = numpy.asarray(mf.mo_occ)[nfz:]
    order = numpy.argsort(-occ, kind='stable')
    res = dict(mol=name, state=label, basis=args.basis, nfz=nfz, spin=spin, wfnsym=int(wfnsym),
               geom=[float(x) for x in (geo if geo is not None else m['states'][label][1])], E_scf=mf.e_tot,
               workdir=os.path.relpath(workdir, D))
    res['shci'] = shci_state(workdir, 'FCIDUMP', list(order[:na]), list(order[:nb]), wfnsym, mol, spin, osym,
                             args)
    # 1Delta: the other component (pi_x pi_y open-shell singlet, B1g / A2) must be degenerate
    part = None
    if partner and spin == 0 and 'Delta' in label:
        sing = [k for k in range(n) if abs(occ[k] - 1) < 1e-8]
        dbl = [k for k in range(n) if abs(occ[k] - 2) < 1e-8]
        assert len(sing) == 2, sing
        part = (int(osym[sing[0]]) ^ int(osym[sing[1]])) % 10
        res['partner'] = shci_state(os.path.join(workdir, 'partner'), '../FCIDUMP', dbl + [sing[0]],
                                    dbl + [sing[1]], part, mol, 0, osym, args)
        split_check(res)
    res['maxrss_rank_gb'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1048576
    if fci_check:
        ok = True
        for key, sym in (('shci', wfnsym), ('partner', part)):
            if sym is None:
                continue
            t0 = time.time()
            ab, sp = ((na, nb), spin) if key == 'shci' else ((ne // 2, ne // 2), 0)
            e, s2 = fci_energy(mol, h1, eri, n, ab, ecore, osym, sym, sp)
            x = res[key]
            x['FCI'], x['FCI_s2'] = e, s2
            ok &= fci_ok(x)
            print('  %s FCI %.8f <S^2> %.4f (%.0f s)  SHCI-FCI %+.3f mEh (unc %.3f)  %s' % (
                x['irrep'], e, s2, time.time() - t0, x['shci_minus_fci_mEh'], x['unc'] * 1e3,
                'OK' if x['ok'] else 'DISAGREE'), flush=True)
        res['ok'] = ok
    return res


def split_check(res):
    '''component split of a 1Delta state (partner - main) and its degeneracy test'''
    split = res['partner']['E_extrap'] - res['shci']['E_extrap']
    res['partner_split_mEh'] = split * 1e3
    res['degenerate_ok'] = bool(abs(split) <= res['shci']['unc'] + res['partner']['unc'] + 5e-5)
    print('  component split %+.3f mEh  %s' % (split * 1e3, 'degenerate' if res['degenerate_ok']
                                                else 'NOT DEGENERATE'), flush=True)


def fci_ok(x):
    '''SHCI - FCI and the agreement test (|diff| <= unc + 0.05 mEh)'''
    x['shci_minus_fci_mEh'] = (x['E_extrap'] - x['FCI']) * 1e3
    x['ok'] = bool(abs(x['E_extrap'] - x['FCI']) <= x['unc'] + 5e-5)
    return x['ok']


def reparse(path):
    '''re-read the Dice outputs behind path (see the module docstring) and rewrite it (old file kept as
    path + .pre_reparse)'''
    out = json.load(open(path))
    for res in out:
        base = '%s_%s_%s_fz%d' % (res['mol'], res['state'], res['basis'].replace('-', ''), res['nfz'])
        wd = res.get('workdir') or os.path.join('st_shci', 'work', base + '_r%.5f' % res['geom'][0])
        if not os.path.isdir(os.path.join(D, wd)):
            wd = os.path.join('st_shci', 'work', base)
        res['workdir'] = wd
        for key, sub in (('shci', ''), ('partner', 'partner')):
            x = res.get(key)
            if x is None:
                continue
            runs = []
            for r in x['runs']:
                txt = open(os.path.join(D, wd, sub, 'output_%.0e.dat' % r['eps1'])).read()
                (etot, err, conv), evar = parse_pt(txt), DR._parse_var(txt)
                assert abs(evar - r['E_var']) < 1e-9, (wd, key, r['eps1'])
                if abs(etot - r['E_tot']) > 1e-9 or not conv:
                    print('%s %s %s eps1 %.0e: E_tot %.8f -> %.8f +- %.1e (PT2 %s)' % (
                        res['mol'], res['state'], key, r['eps1'], r['E_tot'], etot, err,
                        'converged' if conv else 'stopped at nPTiter'), flush=True)
                r.update(E_tot=etot, err=err, pt_conv=conv)
                runs.append((r['eps1'], r['E_var'], etot, err))
            e0, slope, unc = summarise(runs)
            print('%s %s %s: E_extrap %.8f +- %.3f mEh (was %.8f +- %.3f)' % (
                res['mol'], res['state'], key, e0, unc * 1e3, x['E_extrap'], x['unc'] * 1e3), flush=True)
            x.update(E_extrap=e0, slope=slope, unc=unc)
            if 'FCI' in x:
                fci_ok(x)
        if 'partner' in res:
            split_check(res)
        if 'ok' in res:
            res['ok'] = all(res[k]['ok'] for k in ('shci', 'partner') if k in res and 'ok' in res[k])
        if 'opt' in res:                        # scan points: report only (r_e is not recomputed here)
            o = res['opt']
            for r, e in o['points']:
                txt = open(os.path.join(D, 'st_shci', 'work', base + '_r%.5f' % r, 'output_%.0e.dat'
                                        % o['scan_eps'])).read()
                etot, err, conv = parse_pt(txt)
                if abs(etot - e) > 1e-9 or not conv:
                    print('  SCAN POINT %.5f: E_tot %.8f -> %.8f (PT2 %s): r_e must be refitted' % (
                        r, e, etot, 'converged' if conv else 'stopped'), flush=True)
    os.replace(path, path + '.pre_reparse')
    json.dump(out, open(path, 'w'), indent=1)


MASS = {'H': 1.00782503, 'N': 14.00307401, 'O': 15.99491462, 'F': 18.99840316, 'C': 12.0}


def fit_min(r, e):
    '''quartic fit E(r) (r in A); (r_e, E(r_e), omega_e in cm-1 for the reduced mass set by the caller, rms
    residual); r_e None if the minimum is not inside the grid'''
    r, e = numpy.asarray(r), numpy.asarray(e)
    rc = r.mean()
    c = numpy.polyfit(r - rc, e - e.min(), 4)
    d1, d2 = numpy.polyder(c), numpy.polyder(c, 2)
    xs = [x.real for x in numpy.roots(d1) if abs(x.imag) < 1e-12 and numpy.polyval(d2, x.real) > 0]
    xs = [x for x in xs if r.min() - rc < x < r.max() - rc]
    rms = float(numpy.sqrt(numpy.mean((numpy.polyval(c, r - rc) - (e - e.min())) ** 2)))
    if not xs:
        return None, None, None, rms
    x = min(xs, key=lambda x: numpy.polyval(c, x))
    return float(rc + x), float(numpy.polyval(c, x) + e.min()), float(numpy.polyval(d2, x)), rms


def optimise(name, label, args):
    '''r_e of a diatomic state at the frozen-core SHCI level (E_tot at eps1 = args.scan_eps)'''
    r0 = st_gap.MOL[name]['states'][label][1][0]
    assert len(st_gap.MOL[name]['states'][label][1]) == 1, 'diatomics only'
    step = 0.015
    pts = {}
    grid = [r0 + step * k for k in range(-2, 5)]
    for it in range(4):
        for r in grid:
            r = round(r, 5)
            if r not in pts:
                x = run(name, label, args, geo=(r,), eps=[args.scan_eps], partner=False, fci_check=False)
                pts[r] = x['shci']['runs'][-1]['E_tot']
        rs = sorted(pts)
        re, emin, k2, rms = fit_min(rs, [pts[r] for r in rs])
        if re is not None and rs[1] <= re <= rs[-2]:
            break
        lo = min(rs, key=lambda r: pts[r]) == rs[0]
        grid = [rs[0] - step, rs[0] - 2 * step] if lo else [rs[-1] + step, rs[-1] + 2 * step]
        print('  r_e not interior (%s): extend grid to %s' % (re, grid), flush=True)
    else:
        raise RuntimeError('%s %s: no interior minimum on %s' % (name, label, rs))
    atoms = [t.split()[0] for t in st_gap.MOL[name]['geom'](re).split(';')]
    mu = MASS[atoms[0]] * MASS[atoms[1]] / (MASS[atoms[0]] + MASS[atoms[1]]) * 1822.888486
    kau = k2 * 0.529177210903 ** 2                  # Eh/A^2 -> Eh/bohr^2
    omega = float(numpy.sqrt(kau / mu) * 219474.6313)
    print('  %s %s: SHCI(eps1 %.0e) r_e %.5f A  E %.8f  omega_e %.0f cm-1  fit rms %.1e Eh (%d points)' % (
        name, label, args.scan_eps, re, emin, omega, rms, len(rs)), flush=True)
    return dict(r_e=re, E_fit=emin, omega_e=omega, fit_rms=rms, scan_eps=args.scan_eps,
                points=[[r, pts[r]] for r in rs])


if __name__ == '__main__' and sys.argv[1:2] == ['--reparse']:
    for f in sys.argv[2:]:
        reparse(f)
    sys.exit()

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('labels')
    p.add_argument('out')
    p.add_argument('--fci', action='store_true')
    p.add_argument('--basis', default='cc-pvdz')
    p.add_argument('--nfz', type=int)
    p.add_argument('--nproc', type=int, default=4)
    p.add_argument('--eps', type=lambda x: [float(t) for t in x.split(',')], default=[1e-4, 5e-5, 3e-5, 2e-5])
    p.add_argument('--geom', choices=('opt', 'fixed'), default='opt')
    p.add_argument('--scan-eps', type=float, default=5e-5)
    p.add_argument('--geo', type=float)
    args = p.parse_args()
    out = json.load(open(args.out)) if os.path.exists(args.out) else []
    for label in args.labels.split(','):
        if any(x['state'] == label for x in out):
            continue
        if args.geo is not None:
            res = run(args.name, label, args, geo=(args.geo,))
        elif args.geom == 'opt':
            opt = optimise(args.name, label, args)
            res = run(args.name, label, args, geo=(opt['r_e'],))
            res['opt'] = opt
        else:
            res = run(args.name, label, args)
        out.append(res)
        json.dump(out, open(args.out, 'w'), indent=1)
    if len(out) == 2:
        t, s = sorted(out, key=lambda x: -x['spin'])
        gap = (s['shci']['E_extrap'] - t['shci']['E_extrap']) * 627.5095
        print('%s gap E(S)-E(T) %.3f kcal/mol +- %.3f' % (
            args.name, gap, (s['shci']['unc'] + t['shci']['unc']) * 627.5095), flush=True)
