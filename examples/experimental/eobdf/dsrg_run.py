'''DSRG-MRPT3 (s = 0.5, one-step reference relaxation as in Li & Evangelista, JCP 146, 124132 (2017))
on the FCIDUMP files of dsrg_dump.py.  Runs in the Forte environment (psi4 + forte), one psi4 process
per job, 2 threads.
    python dsrg_run.py [--methods so,sa] [--ms0] dsrg/CH2_1A1 [...]
methods: so  spin-integrated DSRG-MRPT3 (correlation_solver dsrg-mrpt3), high-spin M_S = S
         sa  spin-adapted (correlation_solver sa-mrdsrg, corr_level pt3), independent of M_S
--ms0:   also run so with M_S = 0 (test of the M_S dependence for triplets)
Results: <dir>/res_<method>.json and a summary line per job; E_ref is Forte's CASCI energy, checked
against the pyscf CASSCF energy stored in meta.json.'''
import json
import os
import re
import subprocess
import sys

INPUT = '''import json
import forte
memory 4 gb
molecule {{
H
}}
set forte {{
  int_type             fcidump
  fcidump_docc         {fcidump_docc}
  fcidump_socc         {fcidump_socc}
  active_space_solver  fci
  restricted_docc      {restricted_docc}
  active               {active}
  root_sym             {root_sym}
  multiplicity         {multiplicity}
  ms                   {ms}
  nroot                1
  dsrg_s               0.5
  relax_ref            once
  e_convergence        12
  r_convergence        8
  mcscf_reference      false
{solver}
}}
energy('forte')
res = {{k: psi4.core.scalar_variable(k) for k in ('UNRELAXED ENERGY', 'PARTIALLY RELAXED ENERGY',
       'RELAXED ENERGY', 'CURRENT ENERGY') if psi4.core.has_scalar_variable(k)}}
json.dump(res, open('{res}', 'w'), indent=1)
'''
SOLVER = {'so': '  correlation_solver   dsrg-mrpt3',
          'sa': '  correlation_solver   sa-mrdsrg\n  corr_level           pt3'}
# relax_ref once (Li2017 "DSRG-MRPT3"): Forte stores the one-step relaxed energy as PARTIALLY RELAXED ENERGY
RLX = 'PARTIALLY RELAXED ENERGY'
EREF = re.compile(r'(?:E0 \(reference\)|Reference energy)\s*=?\s*(-?\d+\.\d+)')


def run(d, method, ms=None):
    meta = json.load(open(os.path.join(d, 'meta.json')))
    ms = meta['spin'] / 2 if ms is None else ms
    key = method if ms == meta['spin'] / 2 else '%s_ms%g' % (method, ms)
    lst = lambda x: '[' + ','.join(str(i) for i in x) + ']'  # noqa: E731
    # Forte upper-cases string options (FCIDUMP_FILE): use its default file name INTDUMP in the job directory
    if not os.path.lexists(os.path.join(d, 'INTDUMP')):
        os.symlink('FCIDUMP', os.path.join(d, 'INTDUMP'))
    inp = INPUT.format(fcidump_docc=lst(meta['fcidump_docc']), fcidump_socc=lst(meta['fcidump_socc']),
                       restricted_docc=lst(meta['restricted_docc']), active=lst(meta['active']),
                       root_sym=meta['root_sym'], multiplicity=meta['multiplicity'], ms='%.1f' % ms,
                       solver=SOLVER[method], res='res_%s.json' % key)
    fi, fo = 'input_%s.dat' % key, 'output_%s.dat' % key
    open(os.path.join(d, fi), 'w').write(inp)
    p = subprocess.run(['psi4', '-n', '2', fi, fo], cwd=d, capture_output=True, text=True)
    out = open(os.path.join(d, fo)).read() if os.path.exists(os.path.join(d, fo)) else ''
    res = {'method': key, 'exit': p.returncode}
    fr = os.path.join(d, 'res_%s.json' % key)
    if p.returncode == 0 and os.path.exists(fr):
        res.update(json.load(open(fr)))
    m = EREF.findall(out)
    res['E_ref'] = float(m[0]) if m else None
    res['dE_ref'] = res['E_ref'] - meta['E_CASSCF_pyscf'] if m else None
    json.dump(res, open(fr, 'w'), indent=1)
    print('%-22s %-8s exit %d  E_ref-CASSCF %s  uDSRG-MRPT3 %s  DSRG-MRPT3 %s' % (
        meta['tag'], key, p.returncode, '%.1e' % res['dE_ref'] if m else '-',
        '%.10f' % res['UNRELAXED ENERGY'] if 'UNRELAXED ENERGY' in res else '-',
        '%.10f' % res[RLX] if RLX in res else '-'), flush=True)
    if p.returncode:
        print(p.stderr[-2000:], flush=True)
    return res


if __name__ == '__main__':
    args, methods, ms0 = sys.argv[1:], ['so', 'sa'], False
    while args and args[0].startswith('--'):
        if args[0] == '--methods':
            methods, args = args[1].split(','), args[2:]
        elif args[0] == '--ms0':
            ms0, args = True, args[1:]
        else:
            sys.exit('unknown option ' + args[0])
    for d in args:
        for m in methods:
            run(d, m)
            if ms0 and m == 'so' and json.load(open(os.path.join(d, 'meta.json')))['spin'] > 0:
                run(d, m, ms=0.)
