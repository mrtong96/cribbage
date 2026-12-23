"""
The oracle, checked the blunt way (DESIGN.md §4.6, §7.4).

`mini/exact.py` exists to judge `pegging/exploit.py`, so it has to be trustworthy on its own terms
first. Its correctness rests on one argument — that with the opponent's strategy fixed, maximizing
over belief states gives the true best response — and that argument is standard, load-bearing, and
easy to get subtly wrong. Two of the bugs found in the production belief tree this milestone were
exactly of that kind.

So the central test does not reason. It **enumerates every deterministic strategy the responder
has**, plays each against every deal, and takes the maximum. That number and the tree's must agree
exactly. Where the strategy count explodes the check is dropped rather than weakened.
"""
import itertools

import pytest

from version_4.src.mini_pegging.exact import (exploitability, greedy, pure_strategies, uniform, value_of)
from version_4.src.mini_pegging.rules import Game, State, deals, legal, opening

TINY = Game(3, 4, 2, 9, target=5)
SMALL = Game(4, 4, 2, 11, target=7)


def brute_force(game, policy, seat):
    """Max over every pure responder strategy — the ground truth."""
    sets = pure_strategies(game, policy, seat)
    keys = list(sets)
    return max(value_of(game, policy, seat, dict(zip(keys, choice)))
               for choice in itertools.product(*(sets[key] for key in keys)))


# --- the oracle against brute force ---------------------------------------------------------------

@pytest.mark.parametrize('game,name,seat', [
    (TINY, 'uniform', 0), (TINY, 'uniform', 1),
    (TINY, 'greedy', 0), (TINY, 'greedy', 1),
    (SMALL, 'greedy', 0),
])
def test_the_belief_tree_finds_the_true_best_response(game, name, seat):
    """
    The test the oracle rests on, and the one the production tree has never had.

    A responder that maximizes over beliefs must do exactly as well as the best deterministic
    strategy chosen with hindsight over the whole tree — no better, and no worse.
    """
    policy = uniform(game) if name == 'uniform' else greedy(game)
    assert exploitability(game, policy, seat).best_response == pytest.approx(
        brute_force(game, policy, seat), abs=1e-9)


def test_the_enumeration_is_a_real_enumeration():
    """If the strategy space were trivially small the check above would prove little."""
    sets = pure_strategies(TINY, greedy(TINY), 1)
    combinations = 1
    for options in sets.values():
        combinations *= len(options)
    assert len(sets) >= 9 and combinations >= 500


# --- what exploitability has to satisfy ---------------------------------------------------------------

@pytest.mark.parametrize('seat', [0, 1])
def test_a_best_response_is_never_worse_than_the_policy(seat):
    """The property that makes it a gap: maximizing cannot lose to averaging."""
    for policy in (uniform(TINY), greedy(TINY)):
        assert exploitability(TINY, policy, seat).gap >= -1e-12


def test_a_better_policy_is_harder_to_exploit():
    """
    Taking the points in front of you is not optimal, but it is much better than not looking —
    and exploitability has to see that or it is measuring nothing.
    """
    loose = exploitability(TINY, uniform(TINY), 1).gap
    tight = exploitability(TINY, greedy(TINY), 1).gap
    assert tight < loose


def test_a_game_with_no_decisions_is_exactly_unexploitable():
    """
    The degenerate oracle. One card each, so every play is forced: every policy is optimal and the
    gap is *exactly* zero, not approximately. Catches a responder that gains from nothing.
    """
    forced = Game(3, 4, 1, 9, target=5)
    for seat in (0, 1):
        assert exploitability(forced, uniform(forced), seat).gap == 0.0


def test_the_two_seats_are_measured_separately():
    """§2.2 reports `δ_peg` per seat and as a sum; they are not interchangeable."""
    first = exploitability(TINY, greedy(TINY), 0)
    second = exploitability(TINY, greedy(TINY), 1)
    assert first.seat == 0 and second.seat == 1
    assert first.best_response != second.best_response


def test_it_reports_the_population_it_enumerated():
    """
    §4.6: this is a search over an enumerated population, not a sample, so the population is part
    of the number. Here it is *every* holding, which is the whole point.
    """
    gap = exploitability(TINY, greedy(TINY), 0)
    holdings = {first for first, _, _ in deals(TINY)}
    assert gap.holdings == len(holdings)
    assert 'exhaustive' in str(gap)


# --- the policies used as subjects ------------------------------------------------------------------

def test_uniform_spreads_over_the_legal_ranks():
    state = opening(TINY, (0, 1), (1, 2))
    weights = uniform(TINY)(state, 0)
    assert set(weights) == set(legal(TINY, state, 0))
    assert sum(weights.values()) == pytest.approx(1.0)


def test_greedy_takes_the_points_on_offer():
    # laying the 2 makes the target of five; the other card scores nothing
    state = State(((1, 0), (2,)), series=(2,), total=3, turn=0, last=1)
    weights = greedy(TINY)(state, 0)
    assert weights.get(1, 0.0) == pytest.approx(1.0)
