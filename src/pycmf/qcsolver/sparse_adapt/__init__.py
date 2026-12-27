"""Sparse-wavefunction ADAPT-VQE (experimental; needs numba).

The ADAPT state is stored as a sparse determinant vector, so the cost follows the number of
determinants in the state, not the size of the FCI space.  OBDF enters in three roles:
H_OBDF (dynamic correlation outside the active space), the OBMP2 T2 operator screen, and the
T2-selected determinant space V (optionally grown by heat-bath / PT2 rules).

  SparseADAPT   : coefficient truncation after every exponential (trunc -> 0: exact)
  T2SparseADAPT : state projected on a space V from exp(T2)|HF>, grown by T2 psi
  SpaceADAPT    : interchangeable space rules (t2, hb, pt2, proj), variational energies
  FastADAPT     : SpaceADAPT + T2 screen inside V, local re-optimisation, several additions
                  per iteration (for spaces beyond FCI)
"""

from .adapt import (
    FastADAPT,
    SpaceADAPT,
    SparseADAPT,
    T2SparseADAPT,
    TooManyDeterminants,
    active_mp2_t2,
    ci_in_space,
    t2_state,
)

__all__ = [
    'SparseADAPT',
    'T2SparseADAPT',
    'SpaceADAPT',
    'FastADAPT',
    'TooManyDeterminants',
    'active_mp2_t2',
    'ci_in_space',
    't2_state',
]
