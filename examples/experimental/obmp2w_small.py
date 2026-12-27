'''OBMP2 and OBMP2+W for small molecules, against full CI or CCSD(T).

Correlation energies (relative to the HF reference, mHartree) and Koopmans
ionization potentials (eV, against Delta-CCSD(T)).  All electrons correlated.

    python obmp2w_small.py
'''
import numpy
from pyscf import cc, fci, gto, mcscf, mp, scf

from pycmf.mol.obmp2 import OBMP2W

WATER = 'O 0 0 0; H 0 {0} {1}; H 0 -{0} {1}'
EQ = [('H2', 'H 0 0 0; H 0 0 0.74', 0), ('LiH', 'Li 0 0 0; H 0 0 1.6', 0),
      ('BH', 'B 0 0 0; H 0 0 1.232', 0), ('HF', 'F 0 0 0; H 0 0 0.917', 0),
      ('H2O', WATER.format(.7572, .5865), 0),
      ('NH3', 'N 0 0 0; H 0 .9377 .3816; H .8121 -.4689 .3816; H -.8121 -.4689 .3816', 0),
      ('CH4', 'C 0 0 0; H .629 .629 .629; H -.629 -.629 .629; H -.629 .629 -.629; '
              'H .629 -.629 -.629', 0),
      ('N2', 'N 0 0 0; N 0 0 1.098', 0), ('CO', 'C 0 0 0; O 0 0 1.128', 0),
      ('OH', 'O 0 0 0; H 0 0 .97', 1), ('NH2', 'N 0 0 0; H 0 .8 .6; H 0 -.8 .6', 1),
      ('CH2 (T)', 'C 0 0 0; H 0 .99 .42; H 0 -.99 .42', 2)]
STRETCH = ([('H2 %.1f' % r, 'H 0 0 0; H 0 0 %f' % r, 0, '6-31g') for r in (.74, 1.2, 1.8, 2.4)]
           + [('LiH %.1f' % r, 'Li 0 0 0; H 0 0 %f' % r, 0, '6-31g') for r in (1.6, 2.4, 3.2)]
           + [('HF %.1f' % r, 'F 0 0 0; H 0 0 %f' % r, 0, '6-31g') for r in (.92, 1.4, 1.8)]
           + [('N2 %.1f' % r, 'N 0 0 0; N 0 0 %f' % r, 0, 'sto-3g') for r in (1.1, 1.4, 1.7)])


def mean_field(atom, spin, basis, charge=0):
    mol = gto.M(atom=atom, spin=spin, charge=charge, basis=basis, verbose=0)
    mf = (scf.UHF if spin else scf.RHF)(mol).run(conv_tol=1e-11)
    if spin:   # follow internal instabilities of the open shells
        for _ in range(3):
            mo, _, stable, _ = mf.stability(return_status=True)
            if stable:
                break
            mf.kernel(mf.make_rdm1(mo, mf.mo_occ))
    return mf


def ccsd_t(mf):
    c = cc.CCSD(mf).run(conv_tol=1e-9)
    assert c.converged
    return c.e_corr + c.ccsd_t()


def methods(mf):
    out = [mp.MP2(mf).run().e_corr, OBMP2W(mf, max_cycle=1).run().e_corr]
    for c_w in (0., 1., .5):
        m = OBMP2W(mf, c_w=c_w).run()
        if not m.converged:
            print('   not converged: c_w = %g' % c_w)
        ip = numpy.min(m.ip_koopmans()) * 27.2114
        out += [m.e_corr, ip]
    return out


def main():
    head = '%-9s %9s %9s %9s %9s %9s %9s' % ('', 'ref', 'MP2', 'MP3', 'OBMP2', 'OBMP2+W', 'c_w=0.5')
    print('Equilibrium, 6-31G: errors against CCSD(T) (mEh); IP errors (eV)')
    print(head + ' | %7s %7s %7s %7s %7s' % ('IP ref', 'HF', 'OBMP2', '+W', '0.5'))
    err, eip = [], []
    for name, atom, spin in EQ:
        mf = mean_field(atom, spin, '6-31g')
        ref = ccsd_t(mf)
        r = methods(mf)
        # ionized state of lowest energy
        ip = []
        for s in {abs(spin - 1), spin + 1}:
            ion = mean_field(atom, s, '6-31g', 1)
            ip.append(ion.e_tot + (ccsd_t(ion) if ion.mol.nelectron > 1 else 0.))
        ip = (min(ip) - mf.e_tot - ref) * 27.2114
        e_homo = (max(mf.mo_energy[mf.mo_occ > 0]) if not spin else
                  max(e[o > 0].max() for e, o in zip(mf.mo_energy, mf.mo_occ)))
        d = [(x - ref) * 1e3 for x in (r[0], r[1], r[2], r[4], r[6])]
        k = [-e_homo * 27.2114 - ip, r[3] - ip, r[5] - ip, r[7] - ip]
        err.append(d)
        eip.append(k)
        print('%-9s %9.2f' % (name, ref * 1e3) + ' %9.2f' * 5 % tuple(d)
              + ' | %7.2f' % ip + ' %7.2f' * 4 % tuple(k), flush=True)
    print('%-9s %9s' % ('MAE', '') + ' %9.2f' * 5 % tuple(abs(numpy.array(err)).mean(0))
          + ' | %7s' % '' + ' %7.2f' * 4 % tuple(abs(numpy.array(eip)).mean(0)))

    print('\nBond stretching (RHF reference): errors against full CI (mEh)')
    print(head)
    for name, atom, spin, basis in STRETCH:
        mf = mean_field(atom, spin, basis)
        if mf.mol.nelectron > 4 and basis != 'sto-3g':
            mc = mcscf.CASCI(mf, mf.mo_coeff.shape[1] - 1, mf.mol.nelectron - 2)  # frozen 1s
            ref = mc.kernel()[0] - mf.e_tot
            # core correlation from CCSD(T)
            fc = cc.CCSD(mf, frozen=1).run()
            ref += ccsd_t(mf) - fc.e_corr - fc.ccsd_t()
        else:
            ref = fci.FCI(mf).kernel()[0] - mf.e_tot
        r = methods(mf)
        print('%-9s %9.2f' % (name, ref * 1e3)
              + ' %9.2f' * 5 % tuple((x - ref) * 1e3 for x in (r[0], r[1], r[2], r[4], r[6])),
              flush=True)


if __name__ == '__main__':
    main()
