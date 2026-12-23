"""
Suit-rotation canonicalization (DESIGN.md §3.6, §3.7).

The claim under test is not "this reduces the space" but that the reduction is **exact** — §12.4
lists it among the things that look like approximations and are not. So the central case here
scores a holding, relabels its suits, scores it again, and requires the two to agree: that is the
property the whole reduction rests on, and asserting it is stronger than asserting a count.

The counts themselves are exhaustive and slow. The 4-card figure is pinned as a `slow` test
because it is the one small enough to finish, and it reproduces §3.6's 16,432 exactly.
"""
import random
from collections import Counter
from itertools import combinations

import pytest

from version_4.src.rules.cards import DECK, Card, card, hand
from version_4.src.rules.canonical import (
    SUIT_MAPS, canonical_form, canonicalize, equivalent, restore,
)
from version_4.src.rules.scoring import score_show


def relabel(cards, mapping):
    return tuple(Card(c.rank, mapping[c.suit]) for c in cards)


# --- why the reduction is exact ------------------------------------------------------------

@pytest.mark.parametrize('held,starter', [
    ('5H 5S 5D JC', '5C'),        # the 29 hand: nobs depends on a suit match
    ('2C 4C 6C 8C', '9C'),        # a five-card flush
    ('2C 4C 6C 8C', '9D'),        # a four-card flush the starter misses
    ('3C 3D 4H 5S', 'KD'),        # runs and pairs, no suit content
    ('JH 2C 4D 6S', '8H'),        # nobs alone
])
def test_scoring_is_invariant_under_relabelling_suits(held, starter):
    """
    The justification for the whole reduction (§3.6), tested rather than asserted.

    Suits enter cribbage only through the flush and his nobs, and both ask whether suits are
    *equal* rather than which suits they are. So permuting every suit in a holding and its starter
    together must leave the score untouched — including the flush and nobs components, which are
    the only ones that could possibly notice.
    """
    held_cards, cut = hand(held), card(starter)
    baseline = score_show(held_cards, cut)
    for mapping in SUIT_MAPS:
        moved = score_show(relabel(held_cards, mapping), *relabel((cut,), mapping))
        assert moved == baseline


def test_crib_scoring_is_invariant_too():
    """The crib's five-card flush rule is suit-sensitive in the same relabelling-safe way."""
    held, cut = hand('2C 4C 6C 8C'), card('9C')
    baseline = score_show(held, cut, is_crib=True)
    for mapping in SUIT_MAPS:
        assert score_show(relabel(held, mapping), *relabel((cut,), mapping),
                          is_crib=True) == baseline


# --- the canonical form --------------------------------------------------------------------

def test_relabelled_holdings_share_a_representative():
    original = hand('5H 5S 5D JC')
    for mapping in SUIT_MAPS:
        assert canonical_form(relabel(original, mapping)) == canonical_form(original)
        assert equivalent(relabel(original, mapping), original)


def test_the_representative_is_stable_under_reordering():
    """A holding is a set of cards; the order it arrives in must not change its class."""
    cards = list(hand('5H 5S 5D JC'))
    baseline = canonical_form(tuple(cards))
    rng = random.Random(0)
    for _ in range(20):
        rng.shuffle(cards)
        assert canonical_form(tuple(cards)) == baseline


def test_holdings_that_differ_by_more_than_suits_are_not_equivalent():
    assert not equivalent(hand('5H 5S 5D JC'), hand('5H 5S 5D QC'))
    assert not equivalent(hand('2C 4C 6C 8C'), hand('2C 4C 6C 8D'))


def test_a_representative_has_the_same_ranks():
    """
    Relabelling touches suits only, so the rank multiset is preserved exactly.

    Compared as a `Counter` rather than a sorted list because `Rank` is deliberately unordered
    (§7.2) — sorting it raises, which is the type system refusing to pick one of the two numeric
    meanings on the caller's behalf.
    """
    original = hand('5H 5S 5D JC')
    assert Counter(c.rank for c in canonical_form(original)) == Counter(c.rank for c in original)


# --- §3.7's round trip ---------------------------------------------------------------------

def test_the_mapping_leads_back_to_the_physical_cards():
    """
    §3.7 requires the canonicalization *and* the way back: a solver picks canonical positions and
    the player has to be told which real cards to throw.
    """
    original = hand('5H 5S 5D JC')
    canonical, sources = canonicalize(original)
    assert len(sources) == len(original)
    assert sorted(sources) == list(range(len(original)))
    for position, source in enumerate(sources):
        assert canonical[position].rank is original[source].rank


def test_restore_maps_chosen_positions_back():
    original = hand('5H 5S 5D JC')
    canonical, sources = canonicalize(original)
    chosen = (0, 2)
    physical = restore(chosen, sources)
    assert {original[i].rank for i in physical} == {canonical[i].rank for i in chosen}


# --- the counts §3.6 records ---------------------------------------------------------------

def test_a_sample_of_four_card_holdings_collapses():
    """A fast sanity check that the reduction actually reduces; the exact count is `slow`."""
    sample = list(combinations(DECK[:16], 4))
    classes = {canonical_form(combo) for combo in sample}
    assert 0 < len(classes) < len(sample)


@pytest.mark.slow
def test_four_card_suit_rotations_match_the_design():
    """
    §3.6's 16,432, computed exhaustively over all 270,725 four-card holdings.

    The five- and six-card figures are the same computation at 10x and 75x the size, which is
    hours in Python — they are left to the compiled path that will need them (§15).
    """
    classes = {canonical_form(combo) for combo in combinations(DECK, 4)}
    assert len(classes) == 16_432
