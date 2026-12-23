"""
The production belief tree against an exact answer (DESIGN.md §4.6, §7.4).

`pegging/exploit.py` produces `δ_peg` through a belief tree, a pruning threshold and a truncated
population, and until `mini_pegging/` existed none of the three had ever been checked against a known
result — cribbage is far too large to have one. This file closes that: the **same** production code
is pointed at a game small enough to solve exactly, and must agree with `mini_pegging/exact.py` to machine
precision.

It has already earned its place. The first run disagreed, and the cause was a real bug in
`opening_belief`: it took stage 1's *marginal* over opponent holdings and masked out the infeasible
ones, rather than reweighting by what the responder's own cards remove from the deck. Holding two
aces, it believed the opponent also held two aces four times too often — total variation 0.198 over
the whole belief. That is the same error the deal sampler had (§10.1), in a second place, and no
amount of testing against simulation would have found it because the simulation shared the mistake.
"""
import numpy as np
import pytest

from version_4.src.mini_pegging.exact import (by_lay, by_lay_source, exploitability,
                                              setting_for, uniform, uniform_source)
from version_4.src.mini_pegging.rules import Game, deals
from version_4.src.pegging.exploit import (Responder, availability, measure_seat, opening_belief)
from version_4.src.rules.seats import Seat

SEATS = {0: Seat.PONE, 1: Seat.DEALER}

TINY = Game(3, 4, 2, 9, target=5)
SMALL = Game(4, 4, 2, 11, target=7)
WIDER = Game(4, 4, 3, 13, target=7)


def compare(game, seat_slot, policy, source):
    """Exact exploitability and what the production tree says, on the same game and policy."""
    setting = setting_for(game)
    truth = exploitability(game, policy(game), seat_slot)
    responder = Responder(None, temperature=1e-9, setting=setting, source=source(game))
    got = measure_seat(responder, SEATS[seat_slot], size=len(setting.holdings))
    return truth, got


# --- the bridge -----------------------------------------------------------------------------------

@pytest.mark.parametrize('game', [TINY, SMALL, WIDER], ids=['tiny', 'small', 'wider'])
@pytest.mark.parametrize('seat_slot', [0, 1])
def test_the_production_tree_matches_the_exact_answer(game, seat_slot):
    """
    The whole point. Same game, same policy, whole population, no pruning that bites — so any
    disagreement is the tree itself.
    """
    truth, got = compare(game, seat_slot, by_lay, by_lay_source)
    assert got.best_response == pytest.approx(truth.best_response, abs=1e-9)
    assert got.policy == pytest.approx(truth.policy, abs=1e-9)
    assert got.gap == pytest.approx(truth.gap, abs=1e-9)


@pytest.mark.parametrize('seat_slot', [0, 1])
def test_it_matches_on_a_uniform_policy_too(seat_slot):
    """A second policy, so the agreement is not an accident of one value function."""
    truth, got = compare(TINY, seat_slot, uniform, uniform_source)
    assert got.gap == pytest.approx(truth.gap, abs=1e-9)


def test_the_two_agree_on_a_game_with_no_decisions():
    """Every play forced: exploitability is exactly zero, and both must say so."""
    forced = Game(3, 4, 1, 9, target=5)
    truth, got = compare(forced, 0, by_lay, by_lay_source)
    assert truth.gap == 0.0
    assert got.gap == pytest.approx(0.0, abs=1e-12)


# --- the belief, which is what was wrong ------------------------------------------------------------

def test_the_belief_is_the_true_conditional():
    """
    Not the marginal with impossible holdings removed. Holding two of a rank makes a third much
    less likely — graded, not merely capped — and that is the difference between a belief and a
    prior.
    """
    setting = setting_for(TINY)
    mine = (0, 0)
    built = {hand: weight
             for hand, _, weight in opening_belief(mine, setting.prior, setting.flush,
                                                   Seat.PONE, setting)}

    joint: dict = {}
    for first, second, weight in deals(TINY):
        if first == mine:
            joint[second] = joint.get(second, 0.0) + weight
    total = sum(joint.values())

    for hand, weight in joint.items():
        assert built.get(hand, 0.0) == pytest.approx(weight / total, abs=1e-12)


def test_availability_grades_rather_than_gates():
    """
    The correction itself. Sharing no rank costs nothing; needing more copies than remain is
    impossible; in between it is a ratio, which is exactly what the old mask threw away.
    """
    assert availability((0, 0), (1, 2), copies=4) == pytest.approx(1.0)
    assert availability((0, 0, 0, 0), (0, 1), copies=4) == 0.0
    # two of four aces gone, so a single ace is half as likely as from a full deck
    assert availability((0, 0), (0, 1), copies=4) == pytest.approx(0.5)
    # and a *pair* of aces is much rarer than half
    assert availability((0, 0), (0, 0), copies=4) < 0.25


def test_the_old_masking_belief_disagreed_with_the_truth():
    """
    Records the size of the bug so the fix cannot quietly regress: masking by feasibility alone
    put a fifth of the belief mass in the wrong place.
    """
    setting = setting_for(TINY)
    mine = (0, 0)
    masked = {}
    for index, keep in enumerate(setting.holdings):
        if all((mine + keep).count(rank) <= TINY.copies for rank in set(mine + keep)):
            masked[keep] = setting.prior[index, 1]
    scale = sum(masked.values())
    masked = {hand: weight / scale for hand, weight in masked.items()}

    truth = {hand: weight for hand, _, weight in
             opening_belief(mine, setting.prior, setting.flush, Seat.PONE, setting)}
    drift = 0.5 * sum(abs(masked.get(hand, 0.0) - truth.get(hand, 0.0))
                      for hand in set(masked) | set(truth))
    assert drift > 0.15


# --- the population, which is the next thing to measure ------------------------------------------------

def test_truncating_the_population_is_measurable_here():
    """
    §4.6 quotes `δ_peg` over the 150 likeliest holdings a seat; nothing has ever said what that
    truncation costs. On a shrunk game the full population is enumerable, so the two can be
    compared directly — which is what makes this the next question worth asking of the real one.
    """
    setting = setting_for(WIDER)
    responder = Responder(None, temperature=1e-9, setting=setting,
                          source=by_lay_source(WIDER))
    full = measure_seat(responder, Seat.PONE, size=len(setting.holdings))
    part = measure_seat(responder, Seat.PONE, size=max(len(setting.holdings) // 4, 1))
    assert full.holdings > part.holdings
    assert np.isfinite(part.gap)
