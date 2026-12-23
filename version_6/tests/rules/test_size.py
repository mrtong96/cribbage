"""
The game's dimensions (M0, DESIGN.md §3.1).

What is pinned here is the one piece of arithmetic `Size` carries: what a rank adds to the running
count. It is cached per deck shape, so the tests check the table against `value_of` itself rather
than against hand-written numbers -- a table that agreed with a list of constants and disagreed
with the rule would be the duplication §6.5 forbids, passing.

`biggest` gets its own case because §4.4a leans on it: it is the top rank's value and not `court`,
and the two only part at the reduced sizes.
"""
import pytest

from version_6.src.jit.cards import value_of
from version_6.src.rules.size import CRAMPED, MINI, NARROW, STANDARD as S, Size, TINY

SIZES = (TINY, MINI, CRAMPED, NARROW, S)


@pytest.mark.parametrize('size', SIZES)
def test_the_value_table_is_the_rule_and_not_a_copy_of_it(size):
    """Every rank of the deck, against `jit/cards.value_of`, which is the only statement of it."""
    for rank in range(size.ranks):
        assert size.value(rank) == int(value_of(rank, size.court))


@pytest.mark.parametrize('size', SIZES)
def test_a_rank_the_deck_does_not_have_raises(size):
    """
    There is no such card, so every answer is wrong and the loud one is better.

    A negative rank is the case worth naming: it indexes a table from the end and would come back
    as some other rank's value, which is §3.7's failure that reports nothing.
    """
    for rank in (-1, size.ranks, size.ranks + 5):
        with pytest.raises(ValueError):
            size.value(rank)


@pytest.mark.parametrize('size', SIZES)
def test_the_biggest_card_is_the_top_rank_and_not_the_court(size):
    """What a go is measured against (§4.4a). They agree at the standard size and part below it."""
    assert size.biggest == size.value(size.ranks - 1)
    assert size.biggest == min(size.ranks, size.court)


def test_the_court_caps_the_value_and_the_ranks_above_it_tie():
    """Ten, jack, queen and king are four ranks worth ten, which is why rank is not value."""
    assert [S.value(rank) for rank in range(8, 13)] == [9, 10, 10, 10, 10]
    assert S.biggest == 10 and S.ranks == 13


def test_sizes_differing_only_outside_the_deck_shape_still_value_alike():
    """The table is keyed on what the answer depends on, so the jack and the target do not split it."""
    assert Size(target=61).value(11) == S.value(11)
    assert Size(ranks=6, court=4, jack=None).value(5) == 4
