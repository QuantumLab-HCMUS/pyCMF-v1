# Copyright 2021-2026 The pyCMF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''
First-order doubles amplitudes of OBMP2.

Amplitudes are stored in chemists' order, ``t[i,a,j,b]``, as a list of spin
blocks ``(x, y, t, same_spin)``.  ``x`` and ``y`` are the spin channels of
the pairs (i,a) and (j,b), ``t`` is the plain amplitude and ``same_spin``
tells whether the block is antisymmetrised.  The antisymmetrised amplitude
is not stored; :func:`get_tbar` builds it when needed, which saves one
O(o^2 v^2) array per same-spin block:

    t[i,a,j,b]    = c (ia|jb) / (e_i - e_a + e_j - e_b - shift)
    tbar[i,a,j,b] = t[i,a,j,b] - t[i,b,j,a]     (same spin)
    tbar          = t                           (opposite spin)

with c = c_ss for same-spin and c = c_os for opposite-spin pairs.  OBMP2 uses
c_ss = c_os = 1; O2BMP2 uses c_ss = 0 and an empirical c_os.  A block whose
scaling factor is zero is not built at all.

A restricted reference is described by a single channel and the two blocks
(same spin, opposite spin); the factor of two from the spin-flipped partners
is carried by the caller.
'''


class Block(tuple):
    '''An amplitude block ``(x, y, t, same_spin)`` that may record how ``t``
    relates to another block, so that the correlation potential can skip
    redundant work.  It is a plain 4-tuple for every other purpose.

    Attributes:
        transpose_of : None or a C-contiguous array t0 with
            ``t = t0.transpose(2, 3, 0, 1)`` (the (beta, alpha) partner of an
            opposite-spin block)
        scale_of : None or (t0, r) with ``t = r * t0``, where t0 is the
            amplitude of the opposite-spin block of a restricted reference
    '''

    def __new__(cls, x, y, t, same_spin, transpose_of=None, scale_of=None):
        self = tuple.__new__(cls, (x, y, t, same_spin))
        self.transpose_of = transpose_of
        self.scale_of = scale_of
        return self

    def __getnewargs__(self):
        return tuple(self)


def get_tbar(block):
    '''Antisymmetrised amplitude of a block: t - t.transpose(0,3,2,1) for a
    same-spin block (a new array), t itself for an opposite-spin block.'''
    t, same_spin = block[2], block[3]
    if same_spin:
        return t - t.transpose(0, 3, 2, 1)
    return t


def _divide_denominator(t, e_x, e_y, shift):
    '''t[i,a,j,b] /= e_x[i,a] + e_y[j,b] - shift, one occupied index at a
    time so that no O(o^2 v^2) denominator array is formed.'''
    e_y = e_y - shift
    for i in range(t.shape[0]):
        t[i] /= e_x[i][:, None, None] + e_y[None]
    return t


def make_blocks(ints, mo_energy, nocc, c_os=1., c_ss=1., shift=0.):
    '''Build the list of amplitude blocks.

    Args:
        ints : integral backend providing ``ovov(x, y)``
        mo_energy : list of orbital energies, one array per spin channel
        nocc : list of occupation numbers per channel
        shift : constant added to the (positive) energy gap in the denominator
    '''
    nchan = len(mo_energy)
    e_ia = [e[:n, None] - e[None, n:] for e, n in zip(mo_energy, nocc)]
    blocks = []
    if nchan == 1:
        if c_ss == 0 and c_os == 0:
            return blocks
        t = _divide_denominator(ints.ovov(0, 0), e_ia[0], e_ia[0], shift)
        if c_os != 0:
            t_os = t * c_os if c_os != 1 else t
            if c_ss != 0:
                # t_ss = (c_ss / c_os) t_os: recorded so that the restricted
                # same- and opposite-spin blocks are contracted in one pass
                t_ss = t_os if c_ss == c_os else t * c_ss
                blocks.append(Block(0, 0, t_ss, True, scale_of=(t_os, c_ss / c_os)))
            blocks.append(Block(0, 0, t_os, False))
        else:
            blocks.append(Block(0, 0, t * c_ss, True))
        return blocks

    if c_ss != 0:
        for x in range(nchan):
            t = _divide_denominator(ints.ovov(x, x), e_ia[x], e_ia[x], shift)
            if c_ss != 1:
                t *= c_ss
            blocks.append(Block(x, x, t, True))
    if c_os != 0:
        t = _divide_denominator(ints.ovov(0, 1), e_ia[0], e_ia[1], shift)
        if c_os != 1:
            t *= c_os
        blocks.append(Block(0, 1, t, False))
        blocks.append(Block(1, 0, t.transpose(2, 3, 0, 1), False, transpose_of=t))
    return blocks


def restrict_to_active(blocks, occ_act, vir_act):
    '''Zero every amplitude that carries an index outside the active space.

    Args:
        occ_act, vir_act : per-channel boolean masks over the occupied and
            the virtual orbitals
    '''
    out = []
    for x, y, t, same_spin in blocks:
        mask = (occ_act[x][:, None, None, None] & vir_act[x][None, :, None, None] &
                occ_act[y][None, None, :, None] & vir_act[y][None, None, None, :])
        out.append((x, y, t * mask, same_spin))
    return out
