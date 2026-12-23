"""
The game's dimensions (DESIGN.md §3.1).

`Size` exists so that the mini game is the same code at a smaller setting rather than a parallel
package (§7.2), so what is tested here is that the parameterization is honest: that the standard
game is the default, that a small one is coherent, and that an incoherent one is refused rather than
producing a deck nobody can deal from.
"""
import pytest

from version_5.src.rules.size import MINI, STANDARD, Size


def test_the_standard_game_is_the_default():
    """Cribbage, not a configuration of it. A default that needed arguments would invite drift."""
    assert Size() == STANDARD
    assert (STANDARD.ranks, STANDARD.suits, STANDARD.deck) == (13, 4, 52)
    assert (STANDARD.dealt, STANDARD.kept, STANDARD.thrown) == (6, 4, 2)
    assert STANDARD.target == 121


def test_the_derived_counts_follow_from_the_dimensions():
    assert STANDARD.crib == 4, 'two thrown by each of two players'
    assert STANDARD.shown == 5, 'four kept, counted with the starter'
    assert STANDARD.unseen == 46, 'the deck less the six a player can see'


def test_a_card_has_two_numeric_meanings_and_they_disagree_on_the_court():
    """
    §3.1's quiet danger. `value` is the running count; the rank index is pairs and runs. They agree
    for the first nine ranks and part company for exactly three, which is why storing one integer
    per card gets one of the two facts wrong.
    """
    assert [STANDARD.value(r) for r in range(13)] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]
    assert STANDARD.value(9) == STANDARD.value(12), 'a ten and a king both count ten'
    assert 9 != 12, 'and they are still different ranks'


def test_a_small_deck_needs_no_court_cap():
    """The cap is a rule about ranks above ten, and a five-rank deck has none."""
    assert [MINI.value(r) for r in range(5)] == [1, 2, 3, 4, 5]


def test_a_deck_with_no_jack_scores_nobs_vacuously():
    """
    Not a rule change and not a flag: the deck simply contains no card the rule can apply to. The
    alternative -- nobs landing on whatever sits at index ten of a five-rank deck -- is the
    rank confusion §3.3 exists to prevent.
    """
    assert MINI.jack is None
    assert STANDARD.jack == 10


def test_the_mini_game_can_actually_be_dealt():
    assert MINI.deck >= 2 * MINI.dealt + 1
    assert MINI.deck == 20


@pytest.mark.parametrize('kwargs, complaint', [
    ({'ranks': 0}, 'at least one rank'),
    ({'suits': 0}, 'at least one rank'),
    ({'kept': 6}, 'fewer than dealt'),
    ({'kept': 0}, 'more than none'),
    ({'ranks': 3, 'suits': 2, 'jack': None}, 'cannot deal'),
    ({'jack': 13}, 'is not a rank'),
    ({'target': 0}, 'is not a score'),
    ({'limit': 10}, 'below the scoring count'),
])
def test_an_incoherent_size_is_refused_at_construction(kwargs, complaint):
    """
    Refused where it is built, not where it is used. A `Size` is carried through every kernel
    signature (§6.6), so a bad one surfaces as a shape error deep in a solver if it is allowed out.
    """
    with pytest.raises(ValueError, match=complaint):
        Size(**kwargs)


def test_a_size_is_frozen_and_hashable():
    """
    Frozen so no solver adjusts the game underneath another; hashable so it can key a cache and sit
    beside an artifact as the digest that says what the artifact is for (§6.7).
    """
    with pytest.raises(Exception):
        STANDARD.ranks = 5
    assert len({STANDARD, Size(), MINI}) == 2
