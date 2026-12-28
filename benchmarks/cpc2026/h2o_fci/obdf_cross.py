'''OBDF external potential: v[T] - v[T_act] (code) vs v[T_ext] (Le & Tran, JPCA 127, 5222, eq 23).
H2O/6-31G, HOH 104.52 deg, R = 1.0 and 2.0 A, restricted OBMP2, CAS(4,4), (6,6) and all orbitals active.
(a) norms of D = (v[T] - v[T_act]) - v[T_ext] by block (aa, a-inactive, inactive-inactive) and of the constant;
(b) E_OBDF with each potential vs FCI;  (c) all-active limit.   (thermo, 28/12)'''
import json
import os

import numpy
from pyscf import fci, gto, scf

import pycmf
from pycmf.core import amplitudes
from pycmf.mol import bch

out = []
for R in (1.0, 2.0):
    th = numpy.radians(104.52 / 2)
    mol = gto.M(atom='O 0 0 0; H 0 %.8f %.8f; H 0 %.8f %.8f' % (R * numpy.sin(th), R * numpy.cos(th),
                                                                 -R * numpy.sin(th), R * numpy.cos(th)),
                basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    e_fci = fci.FCI(mf).kernel()[0]
    mp = pycmf.OBMP2(mf)
    mp.conv_tol = 1e-11
    mp.verbose = 0
    mp.kernel()
    assert mp.converged
    nmo = mf.mo_coeff.shape[1]
    for ncas, nel in ((4, 4), (6, 6), (nmo, mol.nelectron)):
        df = pycmf.OBDF(mp, ncas=ncas, nelecas=nel)
        df.verbose = 0
        e_code = df.kernel()
        # rebuild the amplitudes at the converged orbitals and split them
        mo_energy, mo_coeff, nocc = mp._channels()
        core, act = df._active_indices(nocc)
        im = mp.build(mo_energy, mo_coeff, nocc)
        blocks = [tuple(b[:4]) for b in im.blocks]
        occ_act, vir_act = [], []
        for s in range(len(nocc)):
            m = numpy.zeros(mo_coeff[s].shape[1], dtype=bool)
            m[act[s]] = True
            occ_act.append(m[:nocc[s]])
            vir_act.append(m[nocc[s]:])
        b_act = amplitudes.restrict_to_active(blocks, occ_act, vir_act)
        b_ext = [(x, y, t - ta, ss) for (x, y, t, ss), (_, _, ta, _) in zip(blocks, b_act)]
        ints = mp.ao2mo()
        v_all, c0_all, _ = bch.correlation_potential(ints, blocks, im.fock_hf, nocc, mp.bch_order, weight=mp._occ)
        v_act, c0_act, _ = bch.correlation_potential(ints, b_act, im.fock_hf, nocc, mp.bch_order, weight=mp._occ)
        v_ext, c0_ext, _ = bch.correlation_potential(ints, b_ext, im.fock_hf, nocc, mp.bch_order, weight=mp._occ)
        rec = dict(R=R, ncas=ncas, nelecas=nel, e_fci=e_fci, e_obmp2=mp.e_tot, e_obdf_code=e_code,
                   check_vall_vs_im=float(max(abs(a - b).max() for a, b in zip(v_all, im.v))))
        s = 0
        a_idx = numpy.asarray(act[s])
        i_idx = numpy.setdiff1d(numpy.arange(nmo), a_idx)
        D = (v_all[s] - v_act[s]) - v_ext[s]
        dc0 = (c0_all - c0_act) - c0_ext
        nrm = lambda x: float(numpy.linalg.norm(x)) if x.size else 0.  # noqa: E731
        rec.update(D_aa=nrm(D[numpy.ix_(a_idx, a_idx)]), D_ai=nrm(D[numpy.ix_(a_idx, i_idx)]),
                   D_ii=nrm(D[numpy.ix_(i_idx, i_idx)]), D_c0=float(dc0),
                   v_ext_norm=nrm(v_ext[s]))
        # E_OBDF with v[T_ext]: shift h1eff and E_core by -D and -dc0 (core part with weight mp._occ)
        h1, e_core = df.get_h1eff()
        h2 = df.get_h2eff()
        cidx = numpy.asarray(core[s])
        e_core2 = e_core - dc0 - mp._occ * (numpy.diag(D)[cidx].sum() if cidx.size else 0.)
        h1b = h1 - D[numpy.ix_(a_idx, a_idx)]
        e1 = fci.direct_spin1.FCI().kernel(h1, h2, ncas, nel)[0] + e_core
        e2 = fci.direct_spin1.FCI().kernel(h1b, h2, ncas, nel)[0] + e_core2
        rec.update(e_obdf_diff=e1, e_obdf_vext=e2, err_diff_mEh=1e3 * (e1 - e_fci),
                   err_vext_mEh=1e3 * (e2 - e_fci), check_code=e1 - e_code)
        out.append(rec)
        print(json.dumps({k: (round(v, 10) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'obdf_cross.json'), 'w'), indent=1)
