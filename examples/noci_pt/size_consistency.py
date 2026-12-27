"""Size-consistency test (peer review T4): BH alone vs BH + X at large distance.

From the frozen noci_pt report (Docs/TDMs/noci_pt/report/frozen-2026-12-16). Integrated
style-only: imports adapted to pycmf.mol.noci_pt, not re-executed here.

usage: python size_consistency.py OUT.json MONO_DIR SUPER_DIR [ATOM_DIR ...]
Each *_DIR holds basis_orbitals.npz + input.json from make_basis.py. For every model the NOCI roots of
the supersystem are matched to the monomer roots by projection of the supersystem eigenvectors onto
the BH-channel determinants (labels mapped through the HF orbital characters); we report excitation
energies and |mu| differences, plus GS additivity E(BH+X) - E(BH) - E(X) when ATOM_DIR is given (X ground
state only).
"""
import json
import sys
from pathlib import Path

import numpy as np

from pycmf.mol.noci_pt import driver, models, wick_pair

NAMES = ['bare', 'ovl_sym', 'pt2_half', 'psi', 'ext']
EV = models.HARTREE2EV


def run(d, max_dets=0):
    cfg, mol, states, _meta = driver.load(Path(d) / 'input.json', d)
    if max_dets:
        states = states[:max_dets]
    S, H, M = wick_pair.build_matrices(wick_pair.System(mol), states, qq=True)
    en = np.array([s.energy for s in states])
    out = {}
    for nm in NAMES:
        e, _c, dip = driver.model_roots(nm, S, H, M, en, cfg.get('lindep', 1e-7))
        mu2 = (dip ** 2).sum(axis=0)
        # |mu| of a degenerate group is rotation dependent per root: use sqrt(sum mu^2) over the group
        grp = np.array([np.sqrt(mu2[abs(e - x) < 1e-5].sum()) for x in e])
        out[nm] = {'e': e, 'mu': grp}
    return out, [s.label for s in states], mol


def main():
    out_json, mono, sup = sys.argv[1:4]
    atoms = sys.argv[4:]
    rm, lm, _mm = run(mono)
    rs, ls, _ms = run(sup)
    res = {'mono_labels': lm, 'super_labels': ls, 'models': {}}
    ra = [run(a, max_dets=1)[0] for a in atoms]
    for nm in NAMES:
        em, es = rm[nm]['e'], rs[nm]['e']
        k = min(len(em), len(es), 12)
        dexc = ((es[:k] - es[0]) - (em[:k] - em[0])) * EV
        dmu = rs[nm]['mu'][:k] - rm[nm]['mu'][:k]
        row = {
            'exc_mono_eV': ((em[:k] - em[0]) * EV).tolist(),
            'exc_super_eV': ((es[:k] - es[0]) * EV).tolist(),
            'd_exc_eV': dexc.tolist(),
            'mu_mono': rm[nm]['mu'][:k].tolist(),
            'mu_super': rs[nm]['mu'][:k].tolist(),
            'd_mu': dmu.tolist(),
        }
        if ra:
            row['gs_additivity_eV'] = float((es[0] - em[0] - ra[0][nm]['e'][0]) * EV)
        res['models'][nm] = row
        print(f"{nm:9s} max|d exc| {abs(dexc[1:]).max():.2e} eV  max|d mu| {abs(dmu[1:]).max():.2e}"
              + (f"  GS additivity {row['gs_additivity_eV']:+.2e} eV" if ra else ''), flush=True)
    Path(out_json).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
