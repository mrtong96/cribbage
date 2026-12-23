"""
Conformance tests for the play/pegging phase against the ACC ruleset.

version_2 has no pegging scorer at all, so this module is entirely new code — which makes it
the most likely place for a silent rules bug to poison every downstream EV. The API pinned
down here is

    pegging.score_play(pile_ranks, count=None) -> int
        Points for the card just played. `pile_ranks` is every rank played since the last
        reset, most recent last. `count` is the running total after the play; it is derivable
        from the pile, so it is optional and only passed by the hot loop.

    pegging.PeggingHand(dealer_ranks, non_dealer_ranks)
        .to_act        seat with a real decision to make (gos are advanced automatically)
        .legal_plays() ranks this seat may play without busting 31
        .count         current count
        .pile          ranks played since the last reset
        .is_done
        .points        [non_dealer_points, dealer_points]
        .play(rank)    play a card, score it, then advance through any gos/resets
        .events        [PegEvent(seat, points, reason)] with reason a PegReason
        .closed_on_thirty_one  whether the hand ran out on exactly 31

    pegging.NON_DEALER == 0, pegging.DEALER == 1     (matches the seat axis of peg_ev)

Gos are handled by the state machine rather than the caller: after `play`, the hand advances
until it reaches a seat that actually has a legal card, awarding go points and resetting the
count on the way. That keeps the learner's decision points free of forced moves.
"""
import random

import pytest

from version_3.src.core import cards, pegging
from version_3.tests.cases import (
    PEGGING_HAND_CASES,
    PLAY_SCORE_CASES,
    rank_of,
)


@pytest.mark.parametrize('case', PLAY_SCORE_CASES, ids=lambda c: c.name)
def test_score_play(case):
    pile = [rank_of(r) for r in case.pile]
    assert pegging.score_play(pile) == case.expected, case.why


@pytest.mark.parametrize('case', PLAY_SCORE_CASES, ids=lambda c: c.name)
def test_score_play_count_argument_is_consistent(case):
    """Passing the count explicitly must agree with deriving it from the pile."""
    pile = [rank_of(r) for r in case.pile]
    count = int(sum(cards.VALUES[r] for r in pile))
    assert pegging.score_play(pile, count) == pegging.score_play(pile)


@pytest.mark.parametrize('case', PEGGING_HAND_CASES, ids=lambda c: c.name)
def test_pegging_hand(case):
    """
    Drive the forced sequence card by card. Asserting `to_act` before each play is the point
    of the test: it is what verifies the go bookkeeping and who leads after a reset, which is
    where the rules are easiest to get subtly wrong.
    """
    hand = pegging.PeggingHand(
        dealer_ranks=[rank_of(r) for r in case.dealer],
        non_dealer_ranks=[rank_of(r) for r in case.non_dealer],
    )

    for seat, rank_str in case.plays:
        rank = rank_of(rank_str)
        assert not hand.is_done, f'hand ended early, before {seat} played {rank_str}'
        assert hand.to_act == seat, (
            f'expected seat {seat} to act with count {hand.count}, got {hand.to_act}. {case.why}'
        )
        assert rank in hand.legal_plays(), f'{rank_str} should be legal at count {hand.count}'
        hand.play(rank)

    assert hand.is_done, 'sequence did not play out the whole hand'
    assert hand.points[pegging.DEALER] == case.dealer_points, case.why
    assert hand.points[pegging.NON_DEALER] == case.non_dealer_points, case.why


def test_non_dealer_leads():
    """ACC: the non-dealer always makes the opening lead."""
    hand = pegging.PeggingHand(dealer_ranks=[0, 1, 2, 3], non_dealer_ranks=[4, 5, 6, 7])
    assert hand.to_act == pegging.NON_DEALER


def test_count_never_exceeds_thirty_one():
    """Four tens against J-Q-K-K: every card is worth 10, so this is all gos and resets."""
    hand = pegging.PeggingHand(dealer_ranks=[9, 9, 9, 9], non_dealer_ranks=[10, 11, 12, 12])
    rng = random.Random(0)
    while not hand.is_done:
        hand.play(rng.choice(hand.legal_plays()))
        assert hand.count <= 31


# --------------------------------------------------------------------------------------
# invariants over random play — these catch bookkeeping drift that fixed cases miss
# --------------------------------------------------------------------------------------

def random_deal(rng: random.Random) -> tuple[list[int], list[int]]:
    """Deal 8 cards from a real deck and split them, so rank multiplicities stay legal."""
    deck = [int(c) & 0xF for c in cards.get_deck()]
    rng.shuffle(deck)
    return deck[:4], deck[4:8]


@pytest.mark.parametrize('seed', range(200))
def test_random_hand_invariants(seed):
    rng = random.Random(seed)
    dealer_ranks, non_dealer_ranks = random_deal(rng)
    hand = pegging.PeggingHand(dealer_ranks=dealer_ranks, non_dealer_ranks=non_dealer_ranks)

    played = []
    while not hand.is_done:
        legal = hand.legal_plays()
        assert legal, 'to_act must always have a legal play; gos are advanced automatically'
        rank = rng.choice(legal)
        played.append(rank)
        hand.play(rank)

    # every card is played exactly once
    assert sorted(played) == sorted(dealer_ranks + non_dealer_ranks)
    # somebody always scores the end of the hand: 1 for last card, or 2 for a closing 31
    assert sum(hand.points) >= 1
    # points are non-negative and the log agrees with the totals
    assert all(p >= 0 for p in hand.points)
    assert sum(event.points for event in hand.events) == sum(hand.points)


@pytest.mark.parametrize('seed', range(50))
def test_thirty_one_replaces_the_last_card_point(seed):
    """
    A hand that closes on exactly 31 scores 2 for the 31 and does NOT also score 1 for the
    last card. Any other hand scores exactly one last-card point. This is the easiest rule in
    the whole module to double-count, and a systematic +1 here would quietly bias every
    pegging EV the discard solver consumes.

    `events` carries a `PegReason`; the 2 for 31 lives inside the PLAY event, and
    `closed_on_thirty_one` records whether the hand ran out that way.
    """
    rng = random.Random(1000 + seed)
    dealer_ranks, non_dealer_ranks = random_deal(rng)
    hand = pegging.PeggingHand(dealer_ranks=dealer_ranks, non_dealer_ranks=non_dealer_ranks)
    while not hand.is_done:
        hand.play(rng.choice(hand.legal_plays()))

    last_card_events = [event for event in hand.events if event.reason is pegging.PegReason.LAST_CARD]
    assert len(last_card_events) == (0 if hand.closed_on_thirty_one else 1)
    assert all(event.points == 1 for event in last_card_events)
    # go points are worth exactly 1 each, and none is awarded at the end of the hand
    assert all(event.points == 1 for event in hand.events if event.reason is pegging.PegReason.GO)
