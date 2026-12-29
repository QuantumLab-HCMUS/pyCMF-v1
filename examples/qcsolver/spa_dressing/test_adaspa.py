"""Self-check of run_adaspa_large.py (about 1.5 minutes on a laptop).

    python test_adaspa.py

1. Main run and the spaorb control for N2 1.75 A (6e,6o), 12 qubits, against the stored results in
   results/: sources, SQD errors, state errors and gate counts of every row (the random streams are seeded
   by the row label, so the SQD numbers must agree to rounding).
2. The natural-orbital controls (mp2no, fcino) on H4 2.0 A (8 qubits): the run must pass its own checks
   (same FCI energy in both orbital bases, determinant sign convention, particle sector) and every state
   error must be variational.
"""

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def run(args, out):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [sys.executable, os.path.join(HERE, 'run_adaspa_large.py')] + args.split(),
            cwd=tmp,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        return json.load(open(os.path.join(tmp, out)))


def close(x, y, tol=1e-6):
    return abs(x - y) < tol


for args, out in (
    ('N2 1.75 6 16 16', 'adaspa_large_N2_1.75_6.json'),
    ('N2 1.75 6 16 16 spaorb', 'adaspa_ctrl_N2_1.75_6.json'),
):
    new, ref = run(args, out), json.load(open(os.path.join(HERE, 'results', out)))
    assert close(new['e_fci'], ref['e_fci'], 1e-9) and len(new['rows']) == len(ref['rows']), out
    for a, b in zip(new['rows'], ref['rows']):
        assert a['source'] == b['source'] and a['M16'] == b['M16'], (a['source'], b['source'])
        assert all(close(p[2], q[2]) and close(p[1], q[1]) for p, q in zip(a['shots'], b['shots'])), a[
            'source'
        ]
        assert a.get('all') == b.get('all') and a.get('ladder') == b.get('ladder'), a['source']
        if 'state_err_mHa' in b:
            assert close(a['state_err_mHa'], b['state_err_mHa']) and close(a['overlap'], b['overlap']), a[
                'source'
            ]
    print('ok  %-24s %d rows agree with results/%s' % (args, len(ref['rows']), out))

for ctrl in ('mp2no', 'fcino'):
    new = run('H4 2.0 4 4 4 nogates ' + ctrl, 'adaspa_%s_H4_2.00_4.json' % ctrl)
    hfs = [r for r in new['rows'] if r['kind'] == 'HFS']
    assert new['rows'][0]['kind'] == 'FCI' and new['rows'][0]['M16'] is not None
    assert len(hfs) >= 2 and all(r['state_err_mHa'] > -1e-6 for r in hfs)
    assert hfs[-1]['state_err_mHa'] < hfs[0]['state_err_mHa']
    print(
        'ok  H4 2.0 4 4 4 %-10s %d rows, state error %.2f -> %.2f mHa'
        % (ctrl, len(hfs), hfs[0]['state_err_mHa'], hfs[-1]['state_err_mHa'])
    )
print('all checks passed')
