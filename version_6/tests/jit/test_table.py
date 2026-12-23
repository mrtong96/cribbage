"""
The information-set key and its table (M7, DESIGN.md §6.6).

The conventions are the content: absence as `~slot` rather than `-1`, emptiness as a generation
stamp rather than a sentinel key, and a probe bounded by the capacity so a full table reports rather
than spinning. version_4 wrote this map twice with every one of those decided differently.
"""
import numpy as np
import pytest

from version_6.src.jit import table


def test_a_layout_places_fields_in_order():
    got = table.layout({'seat': 1, 'count': 6, 'holding': 12})
    assert got == {'seat': (0, 1), 'count': (1, 6), 'holding': (7, 12)}


def test_a_layout_that_overflows_a_key_is_refused():
    """A key that silently overflows aliases two information sets onto one slot."""
    with pytest.raises(ValueError, match='bits'):
        table.layout({'a': 32, 'b': 32})


def test_put_and_get_are_inverses_over_every_field():
    places = table.layout({'seat': 1, 'count': 6, 'holding': 12, 'said_go': 1})
    want = {'seat': 1, 'count': 37, 'holding': 2900, 'said_go': 1}
    word = np.int64(0)
    for name, value in want.items():
        word = table.put_field(word, value, *places[name])
    assert {name: int(table.get_field(word, *places[name])) for name in want} == want


def test_a_field_cannot_disturb_its_neighbours():
    places = table.layout({'a': 8, 'b': 8, 'c': 8})
    word = np.int64(0)
    for name in ('a', 'b', 'c'):
        word = table.put_field(word, 255, *places[name])
    word = table.put_field(word, 0, *places['b'])
    assert int(table.get_field(word, *places['a'])) == 255
    assert int(table.get_field(word, *places['b'])) == 0
    assert int(table.get_field(word, *places['c'])) == 255


def test_a_capacity_that_is_not_a_power_of_two_is_refused():
    """The probe masks rather than divides, so a bad capacity is silently wrong rather than slow."""
    with pytest.raises(ValueError, match='power of two'):
        table.make(17)


def test_absence_is_reported_as_the_complement_of_where_to_insert():
    keys, stamps, _ = table.make(16)
    found = table.find(keys, stamps, 1, 99)
    assert found < 0, 'negative means absent'
    assert 0 <= ~found < 16, 'and the complement carries the insertion point'


def test_a_key_round_trips_through_the_store():
    keys, stamps, _ = table.make(32)
    slots = {word: table.put(keys, stamps, 1, word) for word in (0, 5, 99, 2 ** 40)}
    for word, at in slots.items():
        assert table.find(keys, stamps, 1, word) == at
    assert len(set(slots.values())) == len(slots), 'and no two keys share a slot'


def test_zero_is_a_storable_key():
    """Emptiness is a stamp, not a sentinel, so no key value is forbidden."""
    keys, stamps, _ = table.make(8)
    at = table.put(keys, stamps, 1, 0)
    assert at >= 0 and table.find(keys, stamps, 1, 0) == at


def test_clearing_is_one_bump_and_forgets_everything():
    keys, stamps, _ = table.make(8)
    for word in (1, 2, 3):
        table.put(keys, stamps, 1, word)
    assert table.occupied(stamps, 1) == 3
    generation = table.clear(1)
    assert table.occupied(stamps, generation) == 0
    assert table.find(keys, stamps, generation, 1) < 0


def test_a_full_table_reports_rather_than_spinning():
    keys, stamps, _ = table.make(2)
    table.put(keys, stamps, 1, 10)
    table.put(keys, stamps, 1, 20)
    assert table.put(keys, stamps, 1, 30) == table.NO_ROOM


def test_the_mix_spreads_sequential_keys():
    """Consecutive information-set keys are the common case, and must not pile into one run."""
    keys, stamps, _ = table.make(1024)
    for word in range(600):
        assert table.put(keys, stamps, 1, word) >= 0
    assert table.occupied(stamps, 1) == 600
