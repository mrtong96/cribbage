"""
Bit fields in a key (DESIGN.md §6.6).

The mechanism version_4 had twice. What is tested is the part that made two copies dangerous: a
layout that does not fit must be refused rather than truncated, because a truncated key is not an
error -- it is a *collision*, and a collision returns another information set's value.
"""
import numpy as np
import pytest
from numba import njit

from version_5.src.jit import packing

SHIFT_A, WIDTH_A = 0, 6
SHIFT_B, WIDTH_B = 6, 5
SHIFT_C, WIDTH_C = 11, 4


@njit(cache=True)
def round_trip(a, b, c):
    word = np.int64(0)
    word = packing.put_field(word, a, SHIFT_A, WIDTH_A)
    word = packing.put_field(word, b, SHIFT_B, WIDTH_B)
    word = packing.put_field(word, c, SHIFT_C, WIDTH_C)
    return (word,
            packing.get_field(word, SHIFT_A, WIDTH_A),
            packing.get_field(word, SHIFT_B, WIDTH_B),
            packing.get_field(word, SHIFT_C, WIDTH_C))


def test_fields_round_trip_over_their_whole_range():
    """Exhaustive: 64 x 32 x 16 is small enough to simply check all of it."""
    seen = set()
    for a in range(1 << WIDTH_A):
        for b in range(1 << WIDTH_B):
            for c in range(1 << WIDTH_C):
                word, got_a, got_b, got_c = round_trip(a, b, c)
                assert (got_a, got_b, got_c) == (a, b, c)
                seen.add(int(word))
    assert len(seen) == (1 << WIDTH_A) * (1 << WIDTH_B) * (1 << WIDTH_C), \
        'distinct field values must give distinct keys, or the schema collides'


def test_writing_a_field_twice_overwrites_rather_than_accumulating():
    """
    `put_field` clears before it writes. ORing instead would make a double write produce a key that
    is merely wrong -- readable, plausible, and naming a different information set.
    """
    word = packing.put_field(np.int64(0), 5, SHIFT_A, WIDTH_A)
    word = packing.put_field(word, 9, SHIFT_A, WIDTH_A)
    assert packing.get_field(word, SHIFT_A, WIDTH_A) == 9


def test_a_field_does_not_disturb_its_neighbours():
    word = np.int64(0)
    word = packing.put_field(word, (1 << WIDTH_A) - 1, SHIFT_A, WIDTH_A)
    word = packing.put_field(word, (1 << WIDTH_C) - 1, SHIFT_C, WIDTH_C)
    word = packing.put_field(word, 0, SHIFT_B, WIDTH_B)
    assert packing.get_field(word, SHIFT_A, WIDTH_A) == (1 << WIDTH_A) - 1
    assert packing.get_field(word, SHIFT_C, WIDTH_C) == (1 << WIDTH_C) - 1


# --- the layout, checked once ---------------------------------------------------------------------

def test_a_layout_assigns_shifts_from_the_low_bits_up():
    got = packing.layout({'rank': 4, 'count': 3, 'seat': 1})
    assert got == {'rank': (0, 4), 'count': (4, 3), 'seat': (7, 1)}


def test_a_layout_that_does_not_fit_is_refused():
    """
    §3.7's shape: truncation is silent and produces a colliding key, so the schema is checked when
    it is declared rather than when a value happens to be large.
    """
    with pytest.raises(ValueError, match='needs 64 bits'):
        packing.layout({'a': 32, 'b': 32})
    with pytest.raises(ValueError, match='at least one bit'):
        packing.layout({'a': 0})
    with pytest.raises(ValueError, match='at least one field'):
        packing.layout({})


def test_a_layout_may_use_every_bit_but_the_sign():
    """63 rather than 64: a key that goes negative is a bug that appears only for large values."""
    assert packing.layout({'a': 63})['a'] == (0, 63)
    with pytest.raises(ValueError):
        packing.layout({'a': 63, 'b': 1})


def test_capacities_say_what_each_field_holds():
    assert packing.capacity_of({'rank': 4, 'seat': 1}) == {'rank': 15, 'seat': 1}
