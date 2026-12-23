"""
Bit fields in an `int64`, with the layout checked once (DESIGN.md §6.6).

§6.6's second duplication: version_4 packed information-set keys in two places, `kernel.pack` using
named shift constants and `tail_table._encode` using literals, each maintaining its own bit layout by
hand. **A packed key is a schema**, and two hand-maintained schemas for the same information stay
correct only for as long as one person holds both in their head.

What is shared here is the *mechanism* and the *checking*, not a layout. A layout belongs to the
thing being keyed and is declared where that thing is defined -- but it is declared by calling
`layout`, which computes the shifts and refuses a schema that does not fit, rather than by a person
adding up widths in a comment.

**63 bits, not 64.** Everything here stays in the non-negative range of a signed `int64`, because
that is what numba arrays hold and what a hash table stores; a key that goes negative on a value in
its top field is a bug that appears only for large values.
"""
from __future__ import annotations

import numpy as np
from numba import njit

#: usable bits in a key. The sign bit is excluded deliberately -- see the module note
KEY_BITS = 63


def layout(widths: dict[str, int]) -> dict[str, tuple[int, int]]:
    """
    Turn field widths into `{name: (shift, width)}`, refusing a schema that does not fit.

    Fields are laid out from the low bits upward in the order given. Returned as plain ints so a
    caller can unpack them into module-level constants that a kernel closes over:

        SHIFT_RANK, WIDTH_RANK = layout({'rank': 4, 'count': 3})['rank']

    Raises rather than truncating. §3.7 lists silent truncation among the failures that produce a
    legal-looking wrong answer, and a key that wraps collides with another key rather than erroring.
    """
    if not widths:
        raise ValueError('a layout needs at least one field')
    out: dict[str, tuple[int, int]] = {}
    shift = 0
    for name, width in widths.items():
        if width < 1:
            raise ValueError(f'field {name!r} needs at least one bit, got {width}')
        out[name] = (shift, width)
        shift += width
    if shift > KEY_BITS:
        raise ValueError(
            f'the layout needs {shift} bits and a key holds {KEY_BITS}: {widths}')
    return out


def capacity_of(widths: dict[str, int]) -> dict[str, int]:
    """The largest value each field can hold, for a caller validating its own inputs."""
    return {name: (1 << width) - 1 for name, width in widths.items()}


@njit(cache=True, inline='always')
def put_field(word, value, shift, width):
    """
    Write `value` into the field at `shift`, returning the new word.

    The field is cleared first, so this overwrites rather than accumulating -- writing twice to one
    field is a mistake that ORing would hide by producing a key that is merely wrong.
    """
    mask = (np.int64(1) << width) - 1
    return (word & ~(mask << shift)) | ((value & mask) << shift)


@njit(cache=True, inline='always')
def get_field(word, shift, width):
    """Read the field at `shift`."""
    return (word >> shift) & ((np.int64(1) << width) - 1)
