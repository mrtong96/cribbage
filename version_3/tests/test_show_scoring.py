"""
Conformance tests for the show (the count) against the ACC ruleset.

These are written before `version_3/src/core/scoring.py` exists: they are the specification
that milestone 1 has to satisfy. The API they pin down is

    scoring.score_show(hand, starter, is_crib=False) -> int
    scoring.score_breakdown(hand, starter, is_crib=False) -> ShowScore
        .fifteens .pairs .runs .flush .nobs .total
    scoring.his_heels(starter) -> int

`score_breakdown` exists so a failure names the rule that broke instead of just a total.
"""
import itertools

import pytest

from version_3.src.core import cards, scoring
from version_3.tests.cases import (
    HIS_HEELS_STARTERS,
    IMPOSSIBLE_SHOW_SCORES,
    MAX_SHOW_SCORE,
    SHOW_CASES,
)


def parse(card_str: str) -> int:
    return int(cards.get_card_num(card_str[0], card_str[1]))


def parse_hand(hand: tuple[str, ...]) -> list[int]:
    return [parse(c) for c in hand]


@pytest.mark.parametrize('case', SHOW_CASES, ids=lambda c: c.name)
def test_show_breakdown(case):
    """Each scoring rule in isolation, so a failure points at the rule that is wrong."""
    got = scoring.score_breakdown(parse_hand(case.hand), parse(case.starter), is_crib=case.is_crib)
    assert (got.fifteens, got.pairs, got.runs, got.flush, got.nobs) == (
        case.fifteens, case.pairs, case.runs, case.flush, case.nobs
    ), 'fields are (fifteens, pairs, runs, flush, nobs)'


@pytest.mark.parametrize('case', SHOW_CASES, ids=lambda c: c.name)
def test_show_total(case):
    got = scoring.score_show(parse_hand(case.hand), parse(case.starter), is_crib=case.is_crib)
    assert got == case.total


@pytest.mark.parametrize('starter_str,expected', HIS_HEELS_STARTERS)
def test_his_heels_is_separate_from_the_show(starter_str, expected):
    """
    His heels (2 to the dealer when the cut is a Jack) is scored at the cut, not in the show.
    version_2 folded it into the crib score, which inflates every dealer crib EV by a
    constant. It is a game-level term and belongs outside the 5-card scorer.
    """
    assert scoring.his_heels(parse(starter_str)) == expected


def test_show_does_not_include_his_heels():
    """`four_fives_28` has a Jack starter; the show is 28, not 30."""
    case = next(c for c in SHOW_CASES if c.name == 'four_fives_28')
    assert scoring.his_heels(parse(case.starter)) == 2
    assert scoring.score_show(parse_hand(case.hand), parse(case.starter)) == 28


def test_hand_order_does_not_matter():
    """Scoring must not depend on the order the 4 kept cards are handed in."""
    for case in SHOW_CASES:
        hand = parse_hand(case.hand)
        starter = parse(case.starter)
        expected = scoring.score_show(hand, starter, is_crib=case.is_crib)
        for permutation in itertools.permutations(hand):
            assert scoring.score_show(list(permutation), starter, is_crib=case.is_crib) == expected


def test_nobs_and_his_heels_are_mutually_exclusive():
    """
    If the starter is the Jack of hearts, no hand can also hold the Jack of hearts, so nobs
    can never fire on a Jack starter. Cheap invariant that catches a suit-comparison slip.
    """
    for suit in cards.SUITS:
        starter = int(cards.get_card_num('J', suit))
        for other_suit in cards.SUITS:
            if other_suit == suit:
                continue
            hand = [int(cards.get_card_num('J', other_suit))] + [
                int(cards.get_card_num(rank, 'C')) for rank in ('2', '4', '6')
            ]
            assert scoring.score_breakdown(hand, starter).nobs == 0


@pytest.mark.slow
def test_no_hand_scores_an_impossible_total():
    """
    Exhaustive over all C(52,5) = 2,598,960 deals. 19, 25, 26 and 27 are unreachable
    (19 being the cribbage player's name for a zero hand), and 29 is the maximum.

    Fifteens, pairs and runs do not care which of the 5 cards is the starter; only flush and
    nobs do. So we only try all 5 starter positions when the combo could actually trigger
    one of those. Slow (~a couple of minutes). Run with `pytest -m slow`.
    """
    deck = [int(c) for c in cards.get_deck()]
    jack = cards.RANKS.index('J')
    seen = set()

    for combo in itertools.combinations(deck, 5):
        suits = [c >> 4 for c in combo]
        starter_matters = (
            any((c & 0xF) == jack for c in combo)
            or max(suits.count(s) for s in set(suits)) >= 4
        )
        positions = range(5) if starter_matters else (4,)
        for i in positions:
            hand = list(combo[:i] + combo[i + 1:])
            seen.add(scoring.score_show(hand, combo[i]))

    assert not (seen & IMPOSSIBLE_SHOW_SCORES)
    assert max(seen) == MAX_SHOW_SCORE
