"""
A whole game (DESIGN.md §3.1, §3.4).

M1's acceptance is that a full game plays and replays bit-identically; the replay half lives in
`test_log.py`. What is asserted here is the part §7.2 says v3 got wrong seven times — that `Seat`
and `Person` are different things — plus the termination §5.3's DAG argument depends on.
"""
import random

import pytest

from version_4.src.game.driver import (
    HandRecord, _seating, deal_from, play_game,
)
from version_4.src.rules.hand import Phase, TARGET
from version_4.src.rules.seats import Player as Person
from version_4.src.rules.seats import Seat


class Simple:
    """A player with no strategy: the driver must not care how good its players are."""

    def discard(self, seat, six):
        return six[-2:]

    def play(self, seat, state):
        return state.legal_plays(seat)[0]


def both():
    return {person: Simple() for person in Person}


# --- seats versus people -------------------------------------------------------------------

def test_the_seating_maps_each_seat_to_a_different_person():
    for dealer in Person:
        seats = _seating(dealer)
        assert seats[Seat.DEALER] is dealer
        assert seats[Seat.PONE] is dealer.other
        assert len(set(seats.values())) == 2


def test_the_deal_alternates_every_hand():
    """§3.1. The seat flips; the people do not move."""
    record = play_game(both(), first_dealer=Person.FIRST, seed=3)
    dealers = [h.dealer for h in record.hands]
    assert dealers[0] is Person.FIRST
    for earlier, later in zip(dealers, dealers[1:]):
        assert later is earlier.other


def test_the_first_dealer_is_a_parameter():
    """
    §11.2.1's paired games swap exactly this and nothing else, so it cannot be decided internally.
    """
    for first in Person:
        assert play_game(both(), first_dealer=first, seed=3).hands[0].dealer is first


def test_the_crib_follows_the_deal():
    record = play_game(both(), seed=5)
    for hand_record in record.hands:
        crib = [a for a in hand_record.awards if a.phase is Phase.CRIB]
        assert all(a.seat is Seat.DEALER for a in crib)


def test_scores_belong_to_people_not_seats():
    """
    The distinction v3 spent seven bugs on: a score follows a person across the deal change.

    If scores were kept by seat they would swap every hand, and a game would never end.
    """
    record = play_game(both(), seed=11)
    assert set(record.scores) == set(Person)
    running = {person: 0 for person in Person}
    for hand_record in record.hands:
        for person in Person:
            assert hand_record.scores_after[person] >= running[person]
            running[person] = hand_record.scores_after[person]


# --- termination ---------------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(8))
def test_a_game_finishes_with_exactly_one_winner(seed):
    record = play_game(both(), seed=seed)
    assert record.winner is not None
    assert record.scores[record.winner] >= TARGET
    assert record.scores[record.winner.other] < TARGET


@pytest.mark.parametrize('seed', range(8))
def test_a_game_terminates_well_inside_the_guard(seed):
    """
    §5.3 proves every hand scores at least one point, so the score sum strictly increases.

    The guard in `play_game` exists only to turn a violated proof into an error instead of a
    hang; a real game should finish in an order of magnitude fewer hands than it allows.
    """
    record = play_game(both(), seed=seed)
    assert 1 <= record.length < 40


def test_nothing_is_scored_after_the_target_is_reached():
    """§3.4, at game level: the winning hand stops where it stops."""
    record = play_game(both(), seed=2)
    final = record.hands[-1]
    assert final.scores_after[record.winner] >= TARGET
    # the winning award is the last one recorded, not one somewhere in the middle
    winner_seat = next(s for s, p in _seating(final.dealer).items() if p is record.winner)
    assert final.awards[-1].seat is winner_seat


# --- the deal ------------------------------------------------------------------------------

def test_every_hand_uses_thirteen_distinct_cards():
    record = play_game(both(), seed=9)
    for hand_record in record.hands:
        deal = hand_record.deal
        used = (*deal.pone, *deal.dealer, deal.starter)
        assert len(used) == 13
        assert len(set(used)) == 13


def test_the_same_seed_deals_the_same_game():
    """Provenance is only worth recording if it determines the result (§7.3.4)."""
    first = play_game(both(), seed=42)
    second = play_game(both(), seed=42)
    assert [h.deal for h in first.hands] == [h.deal for h in second.hands]
    assert first.scores == second.scores


def test_different_seeds_deal_different_games():
    assert play_game(both(), seed=1).hands[0].deal != play_game(both(), seed=2).hands[0].deal


def test_a_deal_is_six_each_and_a_starter():
    deal = deal_from(random.Random(0))
    assert len(deal.pone) == 6 and len(deal.dealer) == 6
    assert deal.starter not in deal.pone and deal.starter not in deal.dealer


# --- what the record captures ---------------------------------------------------------------

def test_the_record_captures_decisions_not_only_outcomes():
    """
    §7.3.4: a log that held only the deal would need the policies back to mean anything.
    """
    record = play_game(both(), seed=4)
    hand_record: HandRecord = record.hands[0]
    assert set(hand_record.throws) == set(Seat)
    assert all(len(t) == 2 for t in hand_record.throws.values())
    assert hand_record.plays                       # the play order, card by card
    assert hand_record.awards


# --- starting somewhere other than nil-nil -------------------------------------------------

def test_a_game_can_start_at_a_score():
    """
    How an endgame claim gets measured at all (§18.6 W9). A model solved for one board is judged
    by games played *at* that board, and the top three boards hold 0.049% of the hand-boundary
    occupancy -- reaching one from nil-nil takes about two thousand hands.
    """
    record = play_game(both(), first_dealer=Person.FIRST, seed=3,
                       start={Person.FIRST: 118, Person.SECOND: 117})
    before = record.hands[0].scores_after
    assert before[Person.FIRST] >= 118 and before[Person.SECOND] >= 117
    assert sum(before.values()) > 118 + 117, 'the opening score was not carried in'


def test_starting_at_the_last_board_ends_in_one_hand():
    """
    At (120, 120) this follows from §5.3 alone: every hand awards at least one point, and whichever
    seat takes it crosses. That is what makes a corner board measurable rather than merely rare
    (§18.6 W9) -- a game started there is one hand, and all of it is on the band.

    **Deliberately not asserted at (119, 120) or (120, 119).** There the one-hand property is not a
    rule: pegging awards at least one point but both hands and the crib can all score zero, so a
    one-point hand is structurally possible, and one landing on the seat that needs two would leave
    the game alive at (120, 120). The measured kernel puts that at 1.5e-07 and it has never been
    observed, but rare is not the same as impossible, and a test asserting it would be asserting
    something the rules do not guarantee.
    """
    for seed in range(20):
        record = play_game(both(), first_dealer=Person.FIRST, seed=seed,
                           start={Person.FIRST: 120, Person.SECOND: 120})
        assert record.length == 1, f'seed {seed} played on past a decided board'


def test_the_default_is_still_nil_nil():
    """A `HandRecord` carries only `scores_after`, so the opening score is read off the first
    hand: whatever it awarded is the whole of it when the game began at nil-nil."""
    record = play_game(both(), first_dealer=Person.FIRST, seed=3)
    first = record.hands[0]
    awarded = sum(award.points for award in first.awards)
    assert sum(first.scores_after.values()) == awarded


def test_a_won_board_is_refused_rather_than_played():
    """A game that is already over has no legal continuation, and playing one silently would
    report a winner chosen by the deal rather than by the score."""
    with pytest.raises(ValueError, match='already a won game'):
        play_game(both(), seed=3, start={Person.FIRST: TARGET, Person.SECOND: 0})
