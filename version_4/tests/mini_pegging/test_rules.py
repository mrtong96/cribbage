"""
The shrunk game against the real one (DESIGN.md §7.4).

`mini/rules.py` is a **third** description of the pegging rules — after `rules/pegging.py` and the
compiled `kernel.py` — and it exists to be an oracle for the second. An oracle that disagrees with
the engine is worse than no oracle, so the load-bearing test here is the reduction: at cribbage
parameters, played through the same card sequence, this must produce the engine's awards exactly.

Everything else in the file checks that the *structure* survived shrinking. A toy that quietly
dropped the go, the reset, or longest-run-wins would still run and would validate the wrong game —
and those are precisely the rules §3.7 lists as failing quietly.
"""
import random
from math import comb

import pytest

from version_4.src.mini_pegging.rules import (CRIBBAGE, Game, State, advance, deals, legal, opening, play,
                                      score_lay)
from version_4.src.rules.cards import RANKS, SUITS, Card
from version_4.src.rules.pegging import opening_state
from version_4.src.rules.pegging import play as engine_play
from version_4.src.rules.seats import Seat

SEATS = (Seat.PONE, Seat.DEALER)


def physical(ranks):
    """Give a rank multiset distinct suits, so the engine has real cards to play."""
    used: dict[int, int] = {}
    out = []
    for rank in ranks:
        out.append(Card(RANKS[rank], SUITS[used.get(rank, 0)]))
        used[rank] = used.get(rank, 0) + 1
    return tuple(out)


def deal(generator, game=CRIBBAGE):
    deck = list(game.deck)
    generator.shuffle(deck)
    return tuple(sorted(deck[:game.hand])), tuple(sorted(deck[game.hand:2 * game.hand]))


# --- the reduction ------------------------------------------------------------------------------

def test_it_reproduces_the_engine_award_for_award():
    """
    The test the oracle rests on. Both play the same cards; every award must match, in total and
    per seat, or a toy measurement means nothing about the real game.
    """
    generator = random.Random(0)
    for _ in range(600):
        first, second = deal(generator)
        mini = opening(CRIBBAGE, first, second)
        engine = opening_state(physical(first), physical(second))
        mini_points = [0, 0]
        engine_points = {Seat.PONE: 0, Seat.DEALER: 0}

        while not mini.done:
            if not legal(CRIBBAGE, mini):
                mini, awards = advance(CRIBBAGE, mini)
                for seat, points in awards:
                    mini_points[seat] += points
                continue

            assert SEATS[mini.turn] is engine.turn, 'the two disagree about whose turn it is'
            rank = generator.choice(legal(CRIBBAGE, mini))

            mini, awards = play(CRIBBAGE, mini, rank)
            for seat, points in awards:
                mini_points[seat] += points

            card = next(c for c in engine.legal_plays() if c.rank.order == rank)
            engine, engine_awards = engine_play(engine, card)
            for award in engine_awards:
                engine_points[award.seat] += award.points

        assert engine.is_done
        assert mini_points == [engine_points[Seat.PONE], engine_points[Seat.DEALER]]


def test_the_default_parameters_are_the_real_game():
    assert (CRIBBAGE.ranks, CRIBBAGE.copies, CRIBBAGE.hand) == (13, 4, 4)
    assert (CRIBBAGE.limit, CRIBBAGE.target, CRIBBAGE.cap) == (31, 15, 10)


def test_pips_cap_the_way_cribbage_does():
    """Ten through king are all worth ten, which is why the cap is a parameter and not a shrink."""
    assert [CRIBBAGE.pips(r) for r in (0, 4, 9, 10, 11, 12)] == [1, 5, 10, 10, 10, 10]
    assert Game(ranks=5, cap=10).pips(4) == 5


# --- the structure survives shrinking ---------------------------------------------------------------

@pytest.mark.parametrize('series,total,want', [
    ([4, 4], 10, 2),
    ([4, 4, 4], 15, 6 + 2),
    ([0, 1, 2], 6, 3),
    ([0, 1, 2, 3], 10, 4),
    ([2, 0, 1], 6, 3),
    ([0, 1, 2, 2], 9, 2),
    ([5, 0, 1], 9, 0),
])
def test_scoring_matches_the_engines_terms(series, total, want):
    assert score_lay(CRIBBAGE, tuple(series), total) == want


def test_the_longest_run_wins():
    assert score_lay(CRIBBAGE, (4, 2, 3, 1), 10) == 4


def test_the_target_scales_with_the_game():
    """A shrunk game keeps a target sum; it is just a smaller one."""
    small = Game(ranks=4, copies=4, hand=2, limit=11, target=7)
    assert score_lay(small, (2, 3), 7) == small.per_target
    assert score_lay(small, (2, 3), 8) == 0


def test_the_limit_pays_instead_of_the_go():
    """§3.7's second quiet failure, at toy scale: reaching the limit pays two, never two plus one."""
    # ranks 1 and 3 so the two cards neither pair nor run: the limit award stands alone
    small = Game(ranks=4, copies=4, hand=1, limit=6, target=99)
    state = opening(small, (1,), (3,))
    state, _ = play(small, state, 1)              # count 2
    state, closing = play(small, state, 3)        # count 6 == limit, and both hands empty
    assert sum(points for _, points in closing) == small.per_limit
    assert state.done


def test_the_player_who_did_not_lay_last_leads_the_next_series():
    """Getting this backwards hands the lead to the wrong seat for the rest of the hand (§3.7)."""
    # every card is worth four against a limit of five, so one lay jams the count for both
    small = Game(ranks=4, copies=4, hand=2, limit=5, target=99)
    state = opening(small, (3, 3), (3, 3))
    state, awards = play(small, state, 3)          # seat 0 lays; neither seat can follow
    assert awards == ((0, small.per_go),)
    assert state.total == 0 and state.turn == 1, 'the other seat should lead the fresh series'


def test_a_declining_seat_is_recorded_rather_than_inspected():
    """
    `declined` is history, not a look at the opponent's cards — the clairvoyance §9.1 forbids.
    """
    small = Game(ranks=4, copies=4, hand=2, limit=6, target=99)
    state = opening(small, (0, 0), (3, 3))
    state, _ = play(small, state, 0)               # count 1
    state, _ = play(small, state, 3)               # count 5; seat 0 can still play an ace
    assert state.declined == (False, False)


# --- the deal enumeration --------------------------------------------------------------------------

def test_every_deal_is_counted_with_its_multiplicity():
    """
    Suits never score in the play, but they still decide how *likely* a holding is. A toy that
    weighted rank multisets uniformly would not be the game it claims to shrink.
    """
    for game in (Game(3, 4, 2, 9), Game(4, 4, 2, 11), Game(4, 2, 2, 9)):
        total = sum(weight for _, _, weight in deals(game))
        assert total == comb(game.cards, game.hand) * comb(game.cards - game.hand, game.hand)


def test_deals_never_exceed_the_supply_of_a_rank():
    game = Game(3, 2, 2, 9)
    for first, second, _ in deals(game):
        for rank in set(first + second):
            assert (first + second).count(rank) <= game.copies


def test_the_enumeration_is_small_enough_to_solve():
    """The whole premise: these games are exhaustible where cribbage is not."""
    assert sum(1 for _ in deals(Game(4, 4, 3, 13))) < 1000
    assert sum(1 for _ in deals(CRIBBAGE.__class__(5, 4, 3, 15))) < 2000
