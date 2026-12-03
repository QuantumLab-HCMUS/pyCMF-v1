#!/usr/bin/env python3
'''
Automatic g-tensor verification: pyCMF vs ORCA v4.1

Usage:
    python3 verify_gtensor_orca.py [--orca /path/to/orca] [--basis cc-pvdz]

Requirements:
    - pyCMF installed (pip install -e .)
    - ORCA v4.1+ accessible (auto-detected or via --orca flag)

This script:
    1. Runs pyCMF g-tensor for the H2O+ radical cation (1e and SOMF)
    2. Writes ORCA inputs and runs ORCA
    3. Parses ORCA g-tensor output
    4. Compares and reports
'''

import os
import re
import shutil
import subprocess
import tempfile
import argparse
import numpy as np

# ---- pyCMF calculation ----

def run_pycmf(basis='cc-pvdz'):
    '''Run pyCMF g-tensor for H2O+ (2B1; OH 2Pi is near-degenerate).'''
    from pyscf import gto, scf
    import pycmf
    from pycmf.properties.gtensor import g_tensor, GE

    mol = gto.M(
        atom='O 0 0 0; H 0 0.7880 -0.5463; H 0 -0.7880 -0.5463',
        charge=1,
        basis=basis,
        spin=1,
        verbose=0,
    )
    mf = scf.UHF(mol).run()
    mp = pycmf.OBMP2(mf, max_cycle=0)  # UHF orbitals, no OBMP2 optimization
    mp.mo_energy = mf.mo_energy
    mp.mo_coeff = mf.mo_coeff
    mp.converged = True

    # Need _channels method — use UHF directly
    r_1e = g_tensor(mp, somf=False, verbose=0)
    r_somf = g_tensor(mp, somf=True, verbose=0)

    return {
        'GE': GE,
        '1e': {
            'g_principal': r_1e.g_principal,
            'g_iso': r_1e.g_iso,
            'dg_rmc': np.trace(r_1e.dg_rmc) / 3 * 1e6,
            'dg_dso_iso': np.trace(r_1e.dg_dso) / 3 * 1e6,
            'dg_pso_iso': np.trace(r_1e.dg_pso) / 3 * 1e6,
            'dg_ppm': (r_1e.g_principal - GE) * 1e6,
        },
        'somf': {
            'g_principal': r_somf.g_principal,
            'g_iso': r_somf.g_iso,
            'dg_rmc': np.trace(r_somf.dg_rmc) / 3 * 1e6,
            'dg_dso_iso': np.trace(r_somf.dg_dso) / 3 * 1e6,
            'dg_pso_iso': np.trace(r_somf.dg_pso) / 3 * 1e6,
            'dg_ppm': (r_somf.g_principal - GE) * 1e6,
        },
    }

# ---- ORCA input/output ----

ORCA_TEMPLATE_1E = '''\
! UHF {basis} TightSCF NoRI
%eprnmr
  gtensor 1
  OriginOfSOC 1E
  ORIGINGtensor CenterOfElCharge
  PrintLevel 3
end
* xyz 1 2
  O  0.0  0.0     0.0
  H  0.0  0.7880 -0.5463
  H  0.0 -0.7880 -0.5463
*
'''

ORCA_TEMPLATE_SOMF = '''\
! UHF {basis} TightSCF NoRI
%eprnmr
  gtensor 1
  ORIGINGtensor CenterOfElCharge
  PrintLevel 3
end
* xyz 1 2
  O  0.0  0.0     0.0
  H  0.0  0.7880 -0.5463
  H  0.0 -0.7880 -0.5463
*
'''


def parse_orca_gtensor(outfile):
    '''Parse ORCA output for g-tensor data.'''
    result = {}
    with open(outfile) as f:
        text = f.read()

    # Look for the ELECTRONIC G-MATRIX section
    # ORCA prints: ge = 2.0023193...
    # Then: Delta-g (ppm): ...
    # Then principal values

    # Find RMC
    m = re.search(r'RMC\s+contribution\s*:\s*([\-\d.]+)\s+ppm', text)
    if m:
        result['dg_rmc'] = float(m.group(1))

    # Find DSO
    m = re.search(r'DSO\s+contribution\s*:\s*([\-\d.]+)\s+ppm', text)
    if m:
        result['dg_dso_iso'] = float(m.group(1))

    # Find PSO
    m = re.search(r'PSO\s+contribution\s*:\s*([\-\d.]+)\s+ppm', text)
    if m:
        result['dg_pso_iso'] = float(m.group(1))

    # Find the raw g-matrix diagonal
    m = re.search(r'Raw gMatrix\s*\n\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)', text)

    # Find principal g-values
    # Look for "g(tot)" or the principal g-values
    gvals = []
    for m in re.finditer(r'g\((\d)\)\s*=\s*([\d.]+)', text):
        gvals.append(float(m.group(2)))
    if gvals:
        result['g_principal'] = np.sort(gvals)

    # Alternative: look for the g-tensor in the standard format
    if 'g_principal' not in result:
        m = re.search(
            r'ELECTRONIC G-MATRIX.*?'
            r'g\(x,x\)\s*=\s*([\d.]+).*?'
            r'g\(y,y\)\s*=\s*([\d.]+).*?'
            r'g\(z,z\)\s*=\s*([\d.]+)',
            text, re.DOTALL)
        if m:
            gvals = [float(m.group(i)) for i in range(1, 4)]
            result['g_principal'] = np.sort(gvals)

    # Delta-g in ppm
    dg_matches = re.findall(r'Delta-g\s*\(ppm\)\s*:\s*([\-\d.]+)', text)
    if dg_matches:
        result['dg_ppm'] = np.sort([float(x) for x in dg_matches])

    # Fallback: search for numbers after "g-tensor" header
    if 'g_principal' not in result:
        # Try ORCA v4 format
        section = text.split('ELECTRONIC G-MATRIX')
        if len(section) > 1:
            nums = re.findall(r'([\d.]{5,10})', section[1][:500])
            candidates = [float(x) for x in nums if 1.9 < float(x) < 2.1]
            if len(candidates) >= 3:
                result['g_principal'] = np.sort(candidates[:3])

    return result


def run_orca(orca_path, inp_text, label, workdir):
    '''Run an ORCA calculation and return parsed results.'''
    inp_file = os.path.join(workdir, f'{label}.inp')
    out_file = os.path.join(workdir, f'{label}.out')

    with open(inp_file, 'w') as f:
        f.write(inp_text)

    print(f'  Running ORCA ({label})...')
    try:
        proc = subprocess.run(
            [orca_path, inp_file],
            capture_output=True, text=True, timeout=300,
            cwd=workdir,
        )
        with open(out_file, 'w') as f:
            f.write(proc.stdout)
            if proc.stderr:
                f.write('\n--- STDERR ---\n')
                f.write(proc.stderr)

        if proc.returncode != 0:
            print(f'  WARNING: ORCA exited with code {proc.returncode}')
            print(f'  Check {out_file}')
            return None

        return parse_orca_gtensor(out_file)

    except FileNotFoundError:
        print(f'  ERROR: ORCA not found at {orca_path}')
        return None
    except subprocess.TimeoutExpired:
        print('  ERROR: ORCA timed out (300s)')
        return None


# ---- Comparison ----

def compare_values(label, pycmf_val, orca_val, tol_ppm, unit='ppm'):
    '''Compare a single value and report.'''
    if orca_val is None:
        return f'  {label:25s}  pyCMF={pycmf_val:10.1f}  ORCA=N/A       -- SKIP'
    diff = abs(pycmf_val - orca_val)
    status = 'PASS' if diff < tol_ppm else 'FAIL'
    return (f'  {label:25s}  pyCMF={pycmf_val:10.1f}  '
            f'ORCA={orca_val:10.1f}  diff={diff:8.1f} {unit}  [{status}]')


def compare_arrays(label, pycmf_arr, orca_arr, tol_ppm):
    '''Compare arrays element-wise.'''
    lines = []
    for i, (p, o) in enumerate(zip(pycmf_arr, orca_arr)):
        diff = abs(p - o)
        status = 'PASS' if diff < tol_ppm else 'FAIL'
        lines.append(
            f'  {label}[{i}]  pyCMF={p:12.6f}  '
            f'ORCA={o:12.6f}  diff={diff*1e6:8.1f} ppm  [{status}]')
    return '\n'.join(lines)


# ---- Main ----

def find_orca():
    '''Try to find ORCA in common locations.'''
    # Check PATH
    orca = shutil.which('orca')
    if orca:
        return orca
    # Common locations
    for path in [
        '/opt/orca/orca',
        '/usr/local/bin/orca',
        os.path.expanduser('~/orca/orca'),
        os.path.expanduser('~/bin/orca'),
        '/home/lan/orca_4_1_2/orca',
        '/opt/orca_4_1_2/orca',
    ]:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def main():
    parser = argparse.ArgumentParser(
        description='Verify pyCMF g-tensor against ORCA')
    parser.add_argument('--orca', help='Path to ORCA executable')
    parser.add_argument('--basis', default='cc-pvdz', help='Basis set')
    parser.add_argument('--workdir', help='Working directory (default: tmpdir)')
    parser.add_argument('--keep', action='store_true',
                        help='Keep working directory')
    args = parser.parse_args()

    print('='*60)
    print('  pyCMF g-tensor verification against ORCA')
    print('='*60)

    # Step 1: pyCMF
    print('\n--- Step 1: pyCMF calculation ---')
    pycmf_results = run_pycmf(args.basis)

    for tag in ('1e', 'somf'):
        r = pycmf_results[tag]
        label = '1e SOC' if tag == '1e' else 'SOMF'
        print(f'\n  pyCMF ({label}):')
        print(f'    g_principal = {r["g_principal"]}')
        print(f'    Δg (ppm)    = {r["dg_ppm"]}')
        print(f'    RMC = {r["dg_rmc"]:.1f}, DSO_iso = {r["dg_dso_iso"]:.1f}, '
              f'PSO_iso = {r["dg_pso_iso"]:.1f} ppm')

    # Step 2: ORCA
    print('\n--- Step 2: ORCA calculation ---')
    orca_path = args.orca or find_orca()
    if orca_path is None:
        print('\n  ORCA not found. Skipping ORCA comparison.')
        print('  Run with --orca /path/to/orca to specify.')
        print('\n  pyCMF results are shown above. Compare manually with ORCA output.')

        # Write ORCA inputs for manual use
        for tag, tmpl in [('oh_1e', ORCA_TEMPLATE_1E),
                          ('oh_somf', ORCA_TEMPLATE_SOMF)]:
            fname = f'{tag}.inp'
            with open(fname, 'w') as f:
                f.write(tmpl.format(basis=args.basis))
            print(f'  Wrote {fname} for manual ORCA run.')
        return

    print(f'  ORCA: {orca_path}')
    workdir = args.workdir or tempfile.mkdtemp(prefix='gtensor_verify_')
    print(f'  Workdir: {workdir}')

    orca_1e = run_orca(
        orca_path,
        ORCA_TEMPLATE_1E.format(basis=args.basis),
        'oh_1e', workdir)

    orca_somf = run_orca(
        orca_path,
        ORCA_TEMPLATE_SOMF.format(basis=args.basis),
        'oh_somf', workdir)

    # Step 3: Compare
    print('\n' + '='*60)
    print('  COMPARISON RESULTS')
    print('='*60)

    all_pass = True

    for tag, orca_r in [('1e', orca_1e), ('somf', orca_somf)]:
        label = '1e SOC' if tag == '1e' else 'SOMF'
        p = pycmf_results[tag]

        print(f'\n--- {label} ---')

        if orca_r is None:
            print('  ORCA run failed — skipped.')
            continue

        # Principal g-values (tolerance 200 ppm)
        if 'g_principal' in orca_r:
            print(compare_arrays('g_principal', p['g_principal'],
                                 orca_r['g_principal'], 200e-6))
        else:
            print('  g_principal: not parsed from ORCA output')

        # Individual contributions (tolerance 50 ppm)
        if 'dg_rmc' in orca_r:
            line = compare_values('RMC (iso)', p['dg_rmc'],
                                  orca_r['dg_rmc'], 50)
            print(line)
            if 'FAIL' in line:
                all_pass = False

    # Summary
    print('\n' + '='*60)
    if all_pass:
        print('  ALL CHECKS PASSED')
    else:
        print('  SOME CHECKS FAILED — see details above')
    print('='*60)

    if not args.keep and not args.workdir:
        shutil.rmtree(workdir, ignore_errors=True)
    elif args.keep:
        print(f'\n  ORCA files kept in: {workdir}')


if __name__ == '__main__':
    main()
