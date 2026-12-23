"""
Cards, and the two numeric meanings that disagree for exactly three ranks (DESIGN.md §3.1).

§3.7 lists value-versus-rank among the rules most likely to be got wrong quietly, because an
implementation storing one integer per card gets one of the two facts wrong and still passes most
tests. These pin both meanings separately.
"""
from collections import Counter

import pytest

from version_4.src.rules import cards as cards_module
from version_4.src.rules.cards import DECK, KEPT, MAX_PIPS, Card, Rank, Suit, card, hand


# --- pips and order are different numbers --------------------------------------------------

def test_face_cards_are_ten_pips_and_three_distinct_ranks():
    """The disagreement a single integer per card cannot represent."""
    faces = (Rank.JACK, Rank.QUEEN, Rank.KING)
    assert {rank.pips for rank in faces} == {MAX_PIPS}
    assert len({rank.order for rank in faces}) == 3


def test_ace_is_low_and_the_king_has_no_successor():
    assert Rank.ACE.order == 0
    assert Rank.ACE.pips == 1
    assert Rank.KING.order == len(Rank) - 1
    # runs do not wrap: past the king is off the end, not back to the ace (§3.1)
    assert Rank.KING.order + 1 not in {rank.order for rank in Rank}


def test_pips_run_one_to_ten():
    assert [rank.pips for rank in Rank] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]


def test_order_is_a_dense_zero_based_position():
    assert sorted(rank.order for rank in Rank) == list(range(len(Rank)))


def test_rank_value_is_a_symbol_not_a_number():
    """
    `.value` is the display symbol precisely so it cannot be mistaken for either meaning.

    If it ever becomes an int, one of `pips` or `order` has silently acquired a second name and
    the guarantee this module exists for is gone.
    """
    assert all(isinstance(rank.value, str) for rank in Rank)


def test_a_card_forwards_both_meanings():
    assert card('KH').pips == 10
    assert card('KH').order == Rank.KING.order


# --- suits ---------------------------------------------------------------------------------

def test_suits_are_unordered():
    """Nothing in cribbage ranks suits against each other, so no order is defined."""
    with pytest.raises(TypeError):
        Suit.CLUBS < Suit.SPADES


# --- the deck ------------------------------------------------------------------------------

def test_the_deck_is_fifty_two_distinct_cards():
    assert len(DECK) == 52
    assert len(set(DECK)) == 52
    assert {c.rank for c in DECK} == set(Rank)
    assert {c.suit for c in DECK} == set(Suit)


def test_each_rank_appears_in_all_four_suits():
    assert set(Counter(c.rank for c in DECK).values()) == {len(Suit)}


def test_the_deck_order_is_fixed():
    """A seeded shuffle is only reproducible if what it shuffles is (§7.3.4)."""
    assert DECK is cards_module.DECK and len(set(DECK)) == len(DECK)


# --- cards as values -----------------------------------------------------------------------

def test_cards_are_hashable_and_unordered():
    assert len({card('5H'), card('5H')}) == 1
    with pytest.raises(TypeError):
        card('5H') < card('6H')


def test_cards_are_immutable():
    with pytest.raises(Exception):
        card('5H').rank = Rank.SIX


# --- the parser ----------------------------------------------------------------------------

def test_the_parser_round_trips():
    assert card('5H') == Card(Rank.FIVE, Suit.HEARTS)
    assert card('TS') == Card(Rank.TEN, Suit.SPADES)
    assert repr(card('AC')) == 'AC'


def test_hands_parse_as_written():
    assert hand('5H 5S 5D JC') == tuple(card(t) for t in ('5H', '5S', '5D', 'JC'))
    assert len(hand('5H 5S 5D JC')) == KEPT


@pytest.mark.parametrize('bad', ['10H', '5', 'XH', '5X', ''])
def test_the_parser_rejects_nonsense(bad):
    """Ten is `T`, never `10`, so every card is exactly two characters."""
    with pytest.raises(ValueError):
        card(bad)
