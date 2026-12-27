'''DMRG (block2, SU2) for spin-free active-space Hamiltonians with general two-body integrals
(no 8-fold permutational symmetry required), and conversion of eOBDF spin-orbital Hamiltonians.'''
import os
import shutil
import tempfile

import numpy


def _driver(**kw):
    '''block2 SU(2) driver; block2 is imported here so that spinfree() works without it.'''
    try:
        from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    except ImportError as err:                     # pragma: no cover
        raise ImportError('the DMRG solver needs block2 (pip install block2, or put pyblock2 on '
                          'PYTHONPATH)') from err
    return DMRGDriver(symm_type=SymmetryTypes.SU2, **kw)


def spinfree(c, h_so, v_so, n):
    '''Bare spin-orbital active Hamiltonian ([alpha | beta], antisymmetrised v with the
    1/4 convention) -> spatial h, chemists' g (H = c + sum h E + 1/2 sum g (E E - d E)), err.'''
    a, b = slice(0, n), slice(n, 2 * n)
    h = h_so[a, a]
    X = v_so[a, b, a, b]                      # coefficient of p+_a q+_b s_b r_a
    err = max(abs(h_so[b, b] - h).max(), abs(h_so[a, b]).max(),
              abs(v_so[a, a, a, a] - (X - X.transpose(0, 1, 3, 2))).max(),
              abs(v_so[a, b, b, a] + X.transpose(0, 1, 3, 2)).max())
    return c, h, X.transpose(0, 2, 1, 3).copy(), err


def solve(h1, g2, ecore, norb, nelec, orbsym, M=1000, tag='gs', scratch=None, reorder=True,
          n_threads=2, spin=0, wfnsym=0, reverse=(), lowmem=False):
    '''Lowest state with 2S=spin in irrep wfnsym (pyscf XOR labels); returns the energy and the
    spin-summed 1-RDM (input order).
    reverse: bond dimensions (< M) of a zero-noise reverse schedule after convergence at M; then a
             third item is returned with the linear extrapolation of E vs the discarded weight.
    lowmem:  low-memory noise and dynamically loaded MPO (block2 keeps operators outside
             stack_mem, so the stack size alone does not bound the memory).'''
    own = scratch is None
    scratch = scratch or os.path.join(tempfile.gettempdir(), 'eobdf_dmrg', '%s_%d' % (tag, os.getpid()))
    os.makedirs(scratch, exist_ok=True)
    drv = _driver(scratch=scratch, n_threads=n_threads,
                     stack_mem=3 << 30, min_mpo_mem=lowmem)
    orbsym = numpy.asarray(orbsym)
    drv.initialize_system(n_sites=norb, n_elec=nelec, spin=spin, pg_irrep=wfnsym, orb_sym=orbsym.tolist())
    idx = numpy.arange(norb)
    if reorder:
        idx = numpy.asarray(drv.orbital_reordering(h1, g2))
    h1r = h1[idx][:, idx]
    g2r = g2[idx][:, idx][:, :, idx][:, :, :, idx]
    drv.initialize_system(n_sites=norb, n_elec=nelec, spin=spin, pg_irrep=wfnsym,
                          orb_sym=orbsym[idx].tolist())
    mpo = drv.get_qc_mpo(h1e=h1r, g2e=g2r, ecore=ecore, iprint=0)
    ket = drv.get_random_mps(tag=tag, bond_dim=250, nroots=1)
    ms = [m for m in (250, 500, 1000, 1500, 2000) if m < M] + [M]
    bond_dims = sum([[m] * 4 for m in ms], [])
    noises = [1e-4] * 4 + [1e-5] * (len(bond_dims) - 8) + [0] * 4
    kw = dict(lowmem_noise=True) if lowmem else {}
    e = drv.dmrg(mpo, ket, n_sweeps=len(bond_dims), bond_dims=bond_dims,
                 noises=noises[:len(bond_dims)], thrds=[1e-10] * len(bond_dims), iprint=0, **kw)
    dmr = drv.get_1pdm(ket)
    dm = numpy.zeros_like(dmr)
    dm[numpy.ix_(idx, idx)] = dmr
    info = None
    if len(reverse):
        _, dws, es = drv.get_dmrg_results()
        pts = [(M, float(dws[-1]), float(numpy.atleast_1d(es[-1])[0]))]
        for m in reverse:     # two zero-noise sweeps at each smaller M; the MPS is truncated in place
            drv.dmrg(mpo, ket, n_sweeps=2, bond_dims=[m, m], noises=[0, 0], thrds=[1e-10] * 2,
                     iprint=0, **kw)
            _, dws, es = drv.get_dmrg_results()
            pts.append((m, float(dws[-1]), float(numpy.atleast_1d(es[-1])[0])))
        x, y = numpy.array([p[1] for p in pts]), numpy.array([p[2] for p in pts])
        ex = numpy.polyfit(x, y, 1)[1] if numpy.ptp(x) > 1e-12 else float(e)
        info = {'M': [p[0] for p in pts], 'dw': x.tolist(), 'E': y.tolist(), 'E_extrap': float(ex),
                'E_M': float(e)}
    drv.finalize() if hasattr(drv, 'finalize') else None
    if own:
        shutil.rmtree(scratch, ignore_errors=True)
    return (float(e), dm) if info is None else (float(e), dm, info)


def solve_track(h1, g2, ecore, norb, nelec, orbsym, ref_dm, nroots=4, M=1000, tag='trk', n_threads=2, spin=0,
                wfnsym=0, lowmem=False, weight=5., bare=None, lz=None):
    '''Root following for an H_eff whose lowest root is not the target state (18/12, F2 CAS(14,8)): the
    lowest nroots states with 2S=spin in irrep wfnsym, by state-averaged DMRG (schedule of solve), each then
    refined at M with the lower roots projected out (penalty weight in Eh); the target is the root whose
    spin-summed 1-RDM is closest to ref_dm (largest absolute deviation), the criterion of
    obdf3.ActiveSpace.solve(ref_dm=...).  Returns the energies, the 1-RDMs (input order), the deviations
    and the index of the selected root, and a dict of diagnostics per root:
    bare = (h1, g2, ecore) of the bare active Hamiltonian in the same orbitals: |<bare ground state|root>|;
    lz = active matrix A of (r x grad)_z (L_z = -i A): <L_z^2> = -<A^2> (0 for Sigma+, 4 for Delta).
    lowmem: low-memory noise only.  The MPOs stay in memory (min_mpo_mem=False): with min_mpo_mem, block2
    0.5.4 stores every MPO of get_mpo under the same default tag, so the identity MPO of the projection and
    of the norm overwrites the Hamiltonian on disk (test of 18/12: every root came out at the same energy).'''
    scratch = os.path.join(tempfile.gettempdir(), 'eobdf_dmrg', '%s_%d' % (tag, os.getpid()))
    os.makedirs(scratch, exist_ok=True)
    drv = _driver(scratch=scratch, n_threads=n_threads,
                     stack_mem=3 << 30, min_mpo_mem=False)
    orbsym = numpy.asarray(orbsym)
    drv.initialize_system(n_sites=norb, n_elec=nelec, spin=spin, pg_irrep=wfnsym, orb_sym=orbsym.tolist())
    idx = numpy.asarray(drv.orbital_reordering(h1, g2))
    drv.initialize_system(n_sites=norb, n_elec=nelec, spin=spin, pg_irrep=wfnsym,
                          orb_sym=orbsym[idx].tolist())
    mpo = drv.get_qc_mpo(h1e=h1[idx][:, idx], g2e=g2[idx][:, idx][:, :, idx][:, :, :, idx], ecore=ecore,
                         iprint=0)
    kw = dict(lowmem_noise=True) if lowmem else {}
    ket = drv.get_random_mps(tag=tag, bond_dim=250, nroots=nroots)
    ms = [m for m in (250, 500, 1000, 1500, 2000) if m < M] + [M]
    bond_dims = sum([[m] * 4 for m in ms], [])
    noises = ([1e-4] * 4 + [1e-5] * (len(bond_dims) - 8) + [0] * 4)[:len(bond_dims)]
    drv.dmrg(mpo, ket, n_sweeps=len(bond_dims), bond_dims=bond_dims, noises=noises,
             thrds=[1e-10] * len(bond_dims), iprint=0, **kw)
    kets, es, dms = [], [], []
    impo = drv.get_identity_mpo()
    for k in range(nroots):
        kets.append(drv.split_mps(ket, k, tag='%s-%d' % (tag, k)))
        drv.dmrg(mpo, kets[k], n_sweeps=8, bond_dims=[M] * 8, noises=[1e-5] * 4 + [0] * 4,
                 thrds=[1e-10] * 8, iprint=0, proj_mpss=kets[:k] or None,
                 proj_weights=[weight] * k if k else None, **kw)
        e = drv.expectation(kets[k], mpo, kets[k]) / drv.expectation(kets[k], impo, kets[k])
        dmr = drv.get_1pdm(kets[k])
        dm = numpy.zeros_like(dmr)
        dm[numpy.ix_(idx, idx)] = dmr
        es.append(float(e))
        dms.append(dm)
    diag = {}
    if lz is not None:     # L_z^2 = -A^2 = -(sum (AA)_ps E_ps + 1/2 sum 2 A_pq A_rs (E_pq E_rs - d_qr E_ps))
        A = numpy.asarray(lz)[idx][:, idx]
        mlz = drv.get_qc_mpo(h1e=-A.dot(A), g2e=-2. * numpy.einsum('pq,rs->pqrs', A, A), ecore=0., iprint=0)
        diag['lz2'] = [float(drv.expectation(k, mlz, k) / drv.expectation(k, impo, k)) for k in kets]
    if bare is not None:
        hb, gb, eb = bare
        mb = drv.get_qc_mpo(h1e=hb[idx][:, idx], g2e=gb[idx][:, idx][:, :, idx][:, :, :, idx], ecore=eb,
                            iprint=0)
        kb = drv.get_random_mps(tag=tag + '-bare', bond_dim=250, nroots=1)
        diag['E_bare'] = float(drv.dmrg(mb, kb, n_sweeps=len(bond_dims), bond_dims=bond_dims, noises=noises,
                                        thrds=[1e-10] * len(bond_dims), iprint=0, **kw))
        nb = drv.expectation(kb, impo, kb)
        ov = []
        for k in kets:
            drv.align_mps_center(kb, k)
            ov.append(float(abs(drv.expectation(kb, impo, k)) / numpy.sqrt(nb * drv.expectation(k, impo, k))))
        diag['ovlp'] = ov
    drv.finalize() if hasattr(drv, 'finalize') else None
    shutil.rmtree(scratch, ignore_errors=True)
    dev = [float(abs(d - ref_dm).max()) for d in dms]
    return es, dms, dev, int(numpy.argmin(dev)), diag
