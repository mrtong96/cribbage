"""
The shared hash map (DESIGN.md §6.6).

version_4's two maps disagreed about every detail -- the mix, the empty test, and what absence looks
like -- so the tests that matter here are the ones pinning those three conventions, plus the two
behaviours a bounded open-addressed table must have: it reports fullness rather than spinning, and a
generation bump empties it without touching a slot.
"""
import numpy as np
import pytest
from numba import njit

from version_5.src.jit import holding, table

MISSING = -999


@njit(cache=True)
def fill(keys, values, stamps, generation, count):
    """Insert `count` keys from inside a kernel, which is where this is actually used."""
    stored = 0
    for i in range(count):
        if table.put(keys, values, stamps, generation, i * 7 + 1, i * 100) != table.FULL:
            stored += 1
    return stored


@njit(cache=True)
def lookup(keys, values, stamps, generation, key):
    return table.get(keys, values, stamps, generation, key, MISSING)


# --- the conventions §6.6 settles ------------------------------------------------------------------

def test_absence_is_reported_as_the_complement_of_the_insertion_point():
    """
    Not `-1`. The complement is negative *and* carries where the key would go, so a caller that looks
    up and then inserts probes once rather than twice.
    """
    keys, values, stamps = table.make(16)
    got = table.find(keys, stamps, 1, 12345)
    assert got < 0, 'absence is negative'
    slot = ~got
    assert 0 <= slot < 16, 'and it names a real slot to insert at'

    table.put(keys, values, stamps, 1, 12345, 7)
    assert table.find(keys, stamps, 1, 12345) == slot, 'which is where it actually went'


def test_zero_is_a_storable_key():
    """
    The reason emptiness is a stamp rather than a sentinel: an empty packed holding is zero
    (§6.6), and a sentinel of 0 or -1 would make a legitimate key unstorable.
    """
    keys, values, stamps = table.make(8)
    for key in (0, -1, holding.empty()):
        table.put(keys, values, stamps, 3, key, 42)
        assert lookup(keys, values, stamps, 3, key) == 42


def test_a_generation_bump_empties_the_table_without_touching_it():
    """§5.8 clears one of these per board, so O(1) is the feature and not an optimization."""
    keys, values, stamps = table.make(64)
    generation = 1
    fill(keys, values, stamps, generation, 20)
    assert table.occupied(stamps, generation) == 20

    before = keys.copy()
    generation = table.clear(generation)
    assert table.occupied(stamps, generation) == 0, 'the table reads empty'
    assert np.array_equal(keys, before), 'and nothing was written to clear it'
    assert lookup(keys, values, stamps, generation, 8) == MISSING


def test_an_older_generation_does_not_leak_into_a_newer_one():
    keys, values, stamps = table.make(32)
    table.put(keys, values, stamps, 1, 5, 111)
    assert lookup(keys, values, stamps, 2, 5) == MISSING
    table.put(keys, values, stamps, 2, 5, 222)
    assert lookup(keys, values, stamps, 2, 5) == 222


# --- it behaves like a map -------------------------------------------------------------------------

def test_it_stores_and_returns_what_was_put_in():
    keys, values, stamps = table.make(256)
    expected = {key * 31 + 7: key * 5 for key in range(100)}
    for key, value in expected.items():
        assert table.put(keys, values, stamps, 1, key, value) != table.FULL
    for key, value in expected.items():
        assert lookup(keys, values, stamps, 1, key) == value
    assert table.occupied(stamps, 1) == len(expected)


def test_putting_the_same_key_twice_overwrites_rather_than_duplicating():
    keys, values, stamps = table.make(16)
    table.put(keys, values, stamps, 1, 99, 1)
    table.put(keys, values, stamps, 1, 99, 2)
    assert lookup(keys, values, stamps, 1, 99) == 2
    assert table.occupied(stamps, 1) == 1


def test_a_missing_key_returns_the_callers_sentinel():
    keys, values, stamps = table.make(16)
    table.put(keys, values, stamps, 1, 4, 8)
    assert lookup(keys, values, stamps, 1, 5) == MISSING


# --- the bound -------------------------------------------------------------------------------------

def test_a_full_table_reports_rather_than_spinning():
    """
    The property that makes the probe bound worth having. version_4's maps both bounded by capacity;
    what this pins is that the caller is *told*, so a wrong answer is impossible to get silently.
    """
    keys, values, stamps = table.make(8)
    stored = fill(keys, values, stamps, 1, 8)
    assert stored == 8, 'a power-of-two table fills exactly'
    assert table.put(keys, values, stamps, 1, 999_999, 1) == table.FULL
    assert table.find(keys, stamps, 1, 999_999) == ~8, 'and absence in a full table is distinguishable'


def test_an_existing_key_is_still_found_in_a_full_table():
    keys, values, stamps = table.make(8)
    fill(keys, values, stamps, 1, 8)
    assert lookup(keys, values, stamps, 1, 1) == 0
    assert lookup(keys, values, stamps, 1, 50) == 700


def test_a_capacity_that_is_not_a_power_of_two_is_refused():
    for bad in (0, 3, 100, -8):
        with pytest.raises(ValueError, match='power of two'):
            table.make(bad)


# --- the mix ----------------------------------------------------------------------------------------

def test_the_mix_scatters_the_clustered_keys_this_table_actually_holds():
    """
    §6.6's reason for splitmix64 over version_4's single multiply-xor: packed holdings differ in one
    nibble, so they arrive clustered, and clustering is what linear probing handles worst.
    """
    neighbours = [holding.empty() + (1 << (rank * 4)) for rank in range(13)]
    slots = {int(table.mix(np.int64(key)) & 1023) for key in neighbours}
    assert len(slots) >= 12, f'near-identical keys landed on {len(slots)} distinct slots of 13'


def test_the_mix_is_a_function_of_the_key_alone():
    for key in (0, 1, -1, 2 ** 40, -(2 ** 40)):
        assert table.mix(np.int64(key)) == table.mix(np.int64(key))
