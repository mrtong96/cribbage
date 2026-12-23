"""
The canonical round trip (DESIGN.md §3.7, §6.3).

§3.7 lists the mapping back to physical cards among the rules that fail quietly, and it is the
right place to be nervous: a canonical form that is un-applied wrongly returns a perfectly legal
discard — the correct pair *of the wrong hand*. Nothing downstream would notice. So the tests here
are mostly about the permutation, not the values.

Anything needing the solved distribution is marked slow, because it costs a full solve.
"""
import random
from itertools import permutations

import numpy as np
import pytest

from version_4.src.discard.nodes import THROWS, nodes
from version_4.src.discard.serving import SolvedDiscards, canonical_view
from version_4.src.policy.policy import Policy
from version_4.src.rules.cards import DECK, RANKS, SUITS, Card, hand, rank_of, suit_of
from version_4.src.rules.seats import Seat

HANDS = [hand('5H 5S 5C JD 2H 9S'), hand('AH 2H 3H 4H 5H 6H'),
         hand('KH KS QC QD JH JS'), hand('AS 3D 7C 9H TS KD')]


def relabel(cards, mapping):
    """The same holding under a permutation of the suits."""
    return tuple(Card(card.rank, mapping[card.suit]) for card in cards)


# --- the permutation ------------------------------------------------------------------------------

@pytest.mark.parametrize('six', HANDS)
def test_the_view_returns_the_players_own_cards(six):
    """Permuted, never substituted — these are the cards that will actually be thrown."""
    _, ordered = canonical_view(six)
    assert sorted(ordered, key=repr) == sorted(six, key=repr)


@pytest.mark.parametrize('six', HANDS)
def test_the_view_lines_up_with_its_node(six):
    """
    Position by position. The solver returns a value for canonical slot *i*, and the caller throws
    `ordered[i]` — so if the ranks disagree at any position the wrong card goes to the crib.
    """
    node, ordered = canonical_view(six)
    canonical = nodes().cards[node].astype(int)
    assert [c.rank.order for c in ordered] == [rank_of(x) for x in canonical]


@pytest.mark.parametrize('six', HANDS)
def test_the_view_preserves_which_cards_share_a_suit(six):
    """
    The only thing suits mean to cribbage (§3.6). Two cards are in the same canonical suit exactly
    when they were in the same physical one — a relabelling, never a regrouping.
    """
    node, ordered = canonical_view(six)
    canonical = suit_of(nodes().cards[node].astype(int))
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            assert (ordered[i].suit is ordered[j].suit) == (canonical[i] == canonical[j])


def test_every_relabelling_lands_on_one_node():
    """
    All 24 suit permutations of a hand pose the same problem and must reach the same node — that
    is what the 962,988 reduction claims (§3.6).
    """

    for six in HANDS:
        found = {canonical_view(relabel(six, dict(zip(SUITS, order))))[0]
                 for order in permutations(SUITS)}
        assert len(found) == 1


def test_random_hands_all_resolve():
    generator = random.Random(0)
    for _ in range(200):
        six = tuple(generator.sample(DECK, 6))
        node, ordered = canonical_view(six)
        assert 0 <= node < len(nodes())
        assert set(ordered) == set(six)


def test_a_short_hand_is_refused():
    with pytest.raises((KeyError, IndexError, ValueError)):
        canonical_view(hand('5H 5S 5C'))


# --- values ---------------------------------------------------------------------------------------

@pytest.mark.slow
def test_values_cover_every_throw():
    served = SolvedDiscards()
    priced = served.values(Seat.DEALER, HANDS[3])
    assert len(priced) == len(THROWS) == 15
    assert all(len(pair) == 2 for pair in priced)
    assert all(pair <= set(HANDS[3]) for pair in priced)


@pytest.mark.slow
def test_rate_follows_the_callers_option_order():
    """
    `Policy` builds its own option list and reads the returned array positionally, so a value in
    the wrong slot is a discard of the wrong pair.
    """
    served = SolvedDiscards()
    six = HANDS[3]
    options = Policy.throws(six)
    values = served.rate(Seat.PONE, six, options)
    priced = served.values(Seat.PONE, six)
    assert len(values) == len(options)
    for option, value in zip(options, values):
        assert value == pytest.approx(priced[frozenset(option)])


@pytest.mark.slow
def test_a_relabelled_hand_is_valued_identically():
    """Suits are worth nothing beyond flushes and nobs, so the same problem must price the same."""
    served = SolvedDiscards()
    six = HANDS[3]
    mapping = dict(zip(SUITS, (SUITS[1], SUITS[0], SUITS[3], SUITS[2])))
    first = sorted(served.values(Seat.DEALER, six).values())
    second = sorted(served.values(Seat.DEALER, relabel(six, mapping)).values())
    assert first == pytest.approx(second, abs=1e-4)


@pytest.mark.slow
def test_the_dealer_prices_a_hand_above_the_pone():
    """Same cards, same throws; the crib and heels simply go to whoever scores them."""
    served = SolvedDiscards()
    for six in HANDS:
        assert max(served.values(Seat.DEALER, six).values()) > \
               max(served.values(Seat.PONE, six).values())


@pytest.mark.slow
def test_the_dealer_throws_its_fives_and_the_pone_keeps_them():
    """
    The strategy this whole stage exists to produce, on a hand built to force the choice.

    Holding three fives and junk, the dealer should be happy to send fives to its own crib and the
    pone should not.
    """
    served = SolvedDiscards()
    six = hand('5H 5S 5C 2D 8C KH')
    fives = {card for card in six if card.rank.order == 4}

    def best(seat):
        priced = served.values(seat, six)
        return max(priced, key=priced.get)

    assert len(best(Seat.DEALER) & fives) > len(best(Seat.PONE) & fives)
