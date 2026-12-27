"""NOCI between first-order correlated state-specific wavefunctions (noci_pt).  EXPERIMENTAL.

Basis Psi_I = Phi_I + T_I Phi_I with T_I the first-order OBMP2/O2BMP2 doubles amplitude of
each state.  S, H and dipole matrix elements over the 2N x 2N [P | Q] space are evaluated
exactly with a generalized Wick engine (`wick`, `wick_pair`); zero-overlap pairs use an
analytic continuation in a perturbation parameter.  `models` builds the NOCI variants (bare,
ovl_sym, pt2_half, pt2_ovl, psi_mu1, psi, ext, psi_norm), `driver` runs them, and `oracle_fci`, `fci_check`,
`exp_fci` check the matrix elements against FCI-space references.
"""
