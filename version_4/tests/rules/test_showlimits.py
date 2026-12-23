"""
The show and crib ceilings (DESIGN.md §8.2.1), brute-forced through the real engine.

Split out of `test_limits.py`, which had grown to cover three modules. §16.3's rule is that
`src/rules/showlimits.py` is tested by `tests/rules/test_showlimits.py` and nowhere else, so that
"is this module covered?" is answerable by looking rather than by searching.

The checks do not compare one search against another of its own kind. They replay every starter —
and for the crib, every opposing pair — through **`scoring.py` itself** and take the maximum. That
discipline has already caught the class of error this file guards: a ceiling built as the sum of
independent maxima rather than the maximum of the sum, which overstated the pone by four points and
the dealer by five.
"""
from itertools import combinations

import pytest

from version_4.src.rules.cards import DECK, RANKS, SUITS, Card, Rank
from version_4.src.rules.scoring import score_show
from version_4.src.rules.seats import Seat
from version_4.src.rules.showlimits import all_keys, crib_limit, crib_limits, show_limit

#: four kings score almost nothing; A A 2 2 is the pegging maximum; 5 5 5 J is the 29-hand;
#: A 3 5 7 is low, spread out, and can be suited
POOR = (12, 12, 12, 12)
PEG_BEST = (0, 0, 1, 1)
SHOW_BEST = (4, 4, 4, 10)
SPREAD = (0, 2, 4, 6)


def cards_for(ranks, offset=0):
    """Concrete cards for a rank multiset, suits rotated so repeated ranks stay distinct."""
    return tuple(Card(RANKS[rank], SUITS[(index + offset) % len(SUITS)])
                 for index, rank in enumerate(ranks))


# --- the show, brute-forced over real cards -----------------------------------------------------

@pytest.mark.parametrize('ranks,suited', [
    (SHOW_BEST, False), (PEG_BEST, False), (POOR, False), (SPREAD, False), (SPREAD, True),
])
def test_show_limits_match_brute_force(ranks, suited):
    """
    The pone's ceiling is their show alone, so every starter can simply be tried.

    `A 3 5 7` runs both suited and unsuited: the flush is the only difference between the two, so
    whatever gap appears is the flush's worth and nothing else.
    """
    held = (tuple(Card(RANKS[r], SUITS[0]) for r in ranks) if suited else cards_for(ranks))
    best = max(score_show(held, cut).total for cut in DECK if cut not in held)
    assert show_limit(ranks, suited, Seat.PONE) == best


def test_the_flush_is_worth_exactly_four():
    """Suited and unsuited differ by the flush and nothing else (§3.3)."""
    assert show_limit(SPREAD, True, Seat.PONE) == show_limit(SPREAD, False, Seat.PONE) + 4


def test_the_twenty_nine_hand_is_the_ceiling():
    """`5 5 5 J` against the matching five is cribbage's maximum, and the table must know it."""
    assert show_limit(SHOW_BEST, False, Seat.PONE) == 29


# --- the key space ---------------------------------------------------------------------------------

def test_a_key_is_a_holding_and_whether_it_could_be_suited():
    """
    §8.2.1: a rank multiset alone is not enough. Four distinct ranks in mixed suits can never make
    a flush, so crediting every distinct-rank keep with one overstates its ceiling by four.
    """
    keys = all_keys()
    assert len(keys) == 2535
    assert all(len(set(ranks)) == 4 for ranks, suited in keys if suited)


def test_a_repeated_rank_can_never_be_suited():
    """Two cards of one rank must differ in suit, which is why the count is 2,535 and not 3,640."""
    assert not any(suited for ranks, suited in all_keys() if len(set(ranks)) < 4)


# --- the crib -----------------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize('thrown', [(4, 4), (12, 12), (0, 12)])
def test_crib_limits_match_brute_force(thrown):
    """
    The crib ceiling given two thrown cards, checked against every other pair and every starter.

    This is the pone's only defensive lever: throwing `5 5` can hand the dealer a 30-point crib
    where `A K` caps it at 16.
    """
    fixed = cards_for(thrown)
    rest = [c for c in DECK if c not in fixed]
    best = 0
    for pair in combinations(rest, 2):
        crib = (*fixed, *pair)
        for cut in rest:
            if cut in pair:
                continue
            heels = 2 if cut.rank is Rank.JACK else 0
            best = max(best, score_show(crib, cut, is_crib=True).total + heels)
    assert crib_limit(thrown) == best


def test_throwing_fives_is_the_most_dangerous_pair():
    """§8.2.3's lever, and the reason the pone has one at all."""
    assert crib_limit((4, 4)) > crib_limit((0, 12))


def test_every_thrown_pair_has_a_ceiling():
    """The 91 unordered rank pairs a player can throw, each with a bound the pone can act on."""
    table = crib_limits()
    assert len(table['pairs']) == len(table['best']) == 91
    assert table['best'].min() > 0
