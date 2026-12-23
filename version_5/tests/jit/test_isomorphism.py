"""
Suit isomorphism (DESIGN.md §6.3, §3.7).

Three properties, and the third is the one §3.7 says fails quietly.

  * **the counts** match §3.6, which is a complete statement about the index *range*;
  * **relabelling suits changes nothing**, which is the definition of the equivalence;
  * **the round trip inverts**, exhaustively at the mini size.

The last one is why the algorithm was replaced rather than tidied. A wrong inverse does not raise:
it returns a legal holding, the right shape of the wrong hand, and every consumer agrees with it.
So it is checked over every class at a size where "every" is affordable, rather than sampled at a
size where it is not.
"""
from itertools import combinations, permutations

import numpy as np
import pytest

from version_5.src.jit import isomorphism as iso
from version_5.src.rules.cards import deck_of, rank_of, suit_of
from version_5.src.rules.size import MINI, STANDARD, Size


def indexer(size, held):
    """The tables and scratch one kernel call needs, plus a closure that does it."""
    sizes, offsets, spans, table = iso.tables(held, size.suits, size.ranks)
    scratch = np.zeros((6, max(size.suits * size.ranks, size.ranks + size.suits)), dtype=np.int64)
    cards = np.zeros(held, dtype=np.int64)

    def index(holding):
        cards[:] = list(holding)
        return int(iso.index_of(cards, held, size.suits, size.ranks, sizes, offsets, table, scratch))

    return index, (sizes, offsets, spans, table, scratch)


# --- the range ----------------------------------------------------------------------------------

@pytest.mark.parametrize('held, want', [(2, 169), (4, 16_432), (5, 134_459), (6, 962_988)])
def test_the_class_counts_are_the_ones_section_three_six_records(held, want):
    """A complete statement about the index range, and the cheapest check that the layout is right."""
    assert iso.count(held, STANDARD.suits, STANDARD.ranks) == want


def test_a_shape_is_a_partition_of_the_holding_over_the_suits():
    for held in (2, 4, 6):
        for sizes in iso.shapes_of(held, 4, 13):
            assert sum(sizes) == held
            assert list(sizes) == sorted(sizes, reverse=True), 'shapes are canonical, so sorted'
            assert len(sizes) == 4


def test_the_shapes_tile_the_index_range_without_gap_or_overlap():
    """Dense is the claim (§6.3): every index names a class and every class has one index."""
    got = iso.layout(6, 4, 13)
    at = 0
    for shape in got:
        assert shape.offset == at, 'a gap or an overlap between shapes'
        at += shape.span
    assert at == iso.count(6, 4, 13)


# --- the equivalence ------------------------------------------------------------------------------

@pytest.mark.parametrize('held', [2, 4])
def test_relabelling_the_suits_does_not_change_the_index(held):
    """
    The definition. Exactly two rules read a suit and neither cares which (§3.3), so a holding and
    its relabelling are the same holding -- and if the index disagreed, the collapse would be a
    lossy approximation rather than the exact one §10.4 claims.
    """
    index, _ = indexer(STANDARD, held)
    rng = np.random.default_rng(0)
    for _ in range(300):
        holding = tuple(rng.choice(STANDARD.deck, size=held, replace=False).tolist())
        want = index(holding)
        for mapping in permutations(range(STANDARD.suits)):
            moved = tuple(rank_of(c, STANDARD) * STANDARD.suits + mapping[suit_of(c, STANDARD)]
                          for c in holding)
            assert index(moved) == want


def test_holdings_that_differ_by_more_than_suits_get_different_indices():
    index, _ = indexer(STANDARD, 4)
    assert index((0, 4, 8, 12)) != index((0, 4, 8, 16)), 'different ranks, different class'


# --- the round trip, exhaustively -----------------------------------------------------------------

@pytest.mark.parametrize('held', [2, 4])
def test_every_holding_maps_into_the_range_and_every_class_is_hit(held):
    """
    Exhaustive over the mini deck: every holding lands in `[0, count)`, and every index is reached.
    Together those say the map is onto, which with the count says it is a bijection on classes.
    """
    index, _ = indexer(MINI, held)
    seen = set()
    for holding in combinations(deck_of(MINI), held):
        got = index(holding)
        assert 0 <= got < iso.count(held, MINI.suits, MINI.ranks)
        seen.add(got)
    assert len(seen) == iso.count(held, MINI.suits, MINI.ranks), 'some class was never produced'


@pytest.mark.parametrize('held', [2, 4])
def test_unindex_returns_a_holding_of_the_class_it_was_given(held):
    """
    §3.7's quiet failure, asserted exhaustively. `unindex` returns *a* representative rather than the
    holding that was indexed -- there are many -- so the property is that indexing it comes back.
    """
    index, (sizes, offsets, spans, table, scratch) = indexer(MINI, held)
    out = np.zeros(held, dtype=np.int64)
    for want in range(iso.count(held, MINI.suits, MINI.ranks)):
        written = iso.unindex(want, held, MINI.suits, MINI.ranks,
                              sizes, offsets, spans, table, scratch, out)
        assert written == held
        holding = tuple(int(c) for c in out)
        assert len(set(holding)) == held, f'{holding} repeats a card'
        assert all(0 <= c < MINI.deck for c in holding)
        assert index(holding) == want


def test_the_round_trip_holds_on_the_full_deck_too():
    """Sampled at the standard size, where exhaustive is 20 million and the mini check is the proof."""
    index, (sizes, offsets, spans, table, scratch) = indexer(STANDARD, 6)
    out = np.zeros(6, dtype=np.int64)
    rng = np.random.default_rng(1)
    total = iso.count(6, STANDARD.suits, STANDARD.ranks)
    for want in rng.integers(0, total, size=2000):
        iso.unindex(int(want), 6, STANDARD.suits, STANDARD.ranks,
                    sizes, offsets, spans, table, scratch, out)
        holding = tuple(int(c) for c in out)
        assert len(set(holding)) == 6
        assert index(holding) == int(want)


def test_a_smaller_game_uses_the_same_code():
    """§7.2: the mini game is a setting, not a second implementation."""
    small = Size(ranks=6, suits=3, dealt=4, kept=2, jack=None)
    index, _ = indexer(small, 2)
    seen = {index(h) for h in combinations(deck_of(small), 2)}
    assert len(seen) == iso.count(2, small.suits, small.ranks)
