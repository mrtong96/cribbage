"""
§12's review record, and the rule that decides whether a number is said out loud.

The arithmetic here is trivial; what is not is **which unit a cost is gated against**. `epsilon` is
measured in whatever unit the model optimised -- win probability inside the band, points on the EV
fallback -- so comparing a points cost to a win-probability exploitability is a category error that
produces a plausible number and suppresses real mistakes. Most of this file is about that.
"""
import math

import pytest

from version_5.src.trainer.review import (POINTS, WIN, Cost, Doubt, Review, Reviewing,
                                          given_up, totals)


def review(chosen, costs, unit=WIN, epsilon=0.0, kind='discard'):
    """A review over `costs` given as `(action, win, points, error)`, best first."""
    return Review(kind=kind, board=(0, 0), seat=None, chosen=chosen,
                  costs=tuple(Cost(a, w, p, e) for a, w, p, e in costs),
                  unit=unit, epsilon=epsilon)


# --- the units ---------------------------------------------------------------------------------

def test_a_cost_carries_both_units_and_knows_which_one_is_real():
    """
    §12.4: both on every decision. But the win column does not exist off a solved board, and
    `nan` says so where zero would claim the alternative was just as good.
    """
    priced = Cost((0, 1), 0.02, 0.3)
    assert priced.priced and priced.amount(WIN) == 0.02 and priced.amount(POINTS) == 0.3

    absent = Cost((0, 1), float('nan'), 0.3)
    assert not absent.priced
    assert math.isnan(absent.amount(WIN))
    assert absent.amount(POINTS) == 0.3


def test_a_points_only_review_is_gated_on_points_and_not_on_an_absent_win_column():
    """
    **The regression this file exists for.** An earlier version tested the win column always, so a
    review with no solved board -- where that column is absent -- found every cost to be zero and
    reported nothing at all, including one worth 2.2 points against an epsilon of 0.095.
    """
    got = review(chosen=(5, 17),
                 costs=[((4, 5), float('nan'), 0.0, 0.0),
                        ((5, 17), float('nan'), 2.209, 0.0)],
                 unit=POINTS, epsilon=0.09534)
    assert got.given_up() == pytest.approx(2.209)
    assert got.reportable(), 'a 2.2 point mistake above a 0.095 bar must be reported'


def test_the_same_numbers_in_the_other_unit_are_not_reportable():
    """The bar is the model's own exploitability, so the unit has to match or the test is nonsense."""
    got = review(chosen=(5, 17),
                 costs=[((4, 5), 0.0, 0.0, 0.0), ((5, 17), 0.002, 2.209, 0.0)],
                 unit=WIN, epsilon=0.09534)
    assert got.given_up() == pytest.approx(0.002)
    assert not got.reportable(), '0.002 of win probability is under a 0.095 exploitability'


# --- what is worth saying ------------------------------------------------------------------------

def test_the_best_action_is_not_a_mistake():
    got = review(chosen=(4, 5), costs=[((4, 5), 0.0, 0.0, 0.0), ((0, 1), 0.02, 0.3, 0.0)])
    assert got.took_best and not got.reportable()
    assert got.cost.win == 0.0


def test_a_tie_is_not_a_mistake():
    """
    A different action worth exactly the same is a genuine indifference, not an error.

    It is not `took_best` -- the learner did choose otherwise -- and it must still not be reported,
    which is the case that separates "did something different" from "did something worse".
    """
    got = review(chosen=(0, 1), costs=[((4, 5), 0.0, 0.0, 0.0), ((0, 1), 0.0, 0.0, 0.0)])
    assert not got.took_best
    assert got.given_up() == 0.0
    assert not got.reportable()


def test_nothing_under_the_boards_own_exploitability_is_reported():
    """
    §12.5: below `epsilon` the model cannot tell these apart either, so neither should a learner.

    This is the source of doubt §8.6 records per board, and it is why a board's exit gap is kept
    rather than discarded once it has converged.
    """
    under = review(chosen=(0, 1), costs=[((4, 5), 0.0, 0.0, 0.0), ((0, 1), 0.0008, 0.1, 0.0)],
                   epsilon=0.001)
    over = review(chosen=(0, 1), costs=[((4, 5), 0.0, 0.0, 0.0), ((0, 1), 0.0400, 0.9, 0.0)],
                  epsilon=0.001)
    assert not under.reportable() and over.reportable()


def test_a_sampled_cost_inside_its_own_error_is_not_reported():
    """
    §12.6's rule with a number in it: Monte Carlo gives a standard error, so "do not report a cost
    below its own uncertainty" becomes a test rather than a hedge.
    """
    noisy = review(chosen=(0, 1), costs=[((4, 5), 0.0, 0.0, 0.0), ((0, 1), 0.01, 0.2, 0.008)])
    sharp = review(chosen=(0, 1), costs=[((4, 5), 0.0, 0.0, 0.0), ((0, 1), 0.01, 0.2, 0.001)])
    assert not noisy.reportable(), '0.010 +/- 0.008 has not been resolved'
    assert sharp.reportable()


def test_an_unpriced_cost_is_never_reported():
    """`nan` propagates to "not shown" rather than to a comparison that is false for every operator."""
    got = review(chosen=(0, 1),
                 costs=[((4, 5), float('nan'), 0.0, 0.0), ((0, 1), float('nan'), 0.3, 0.0)],
                 unit=WIN)
    assert math.isnan(got.given_up())
    assert not got.reportable()


def test_a_cost_not_among_the_alternatives_is_an_error_rather_than_a_zero():
    """A chosen action the advisor never priced means the two disagree about the legal set."""
    got = review(chosen=(9, 9), costs=[((4, 5), 0.0, 0.0, 0.0)])
    with pytest.raises(KeyError):
        got.cost


# --- the wrapper ---------------------------------------------------------------------------------

class Fixed:
    """A player with a fixed answer, so the wrapper's delegation is observable."""

    def __init__(self, throw=(0, 1), card=4):
        self.throw, self.card, self.seeds = throw, card, []

    def reseed(self, seed):
        self.seeds.append(seed)
        return self

    def discard(self, state):
        return self.throw

    def choose(self, state):
        return self.card


class Advisor:
    """Prices the discard and declines the play, which is §13.3's drill configuration."""

    def __init__(self):
        self.asked = []

    def discard(self, state, chosen):
        self.asked.append(('discard', chosen))
        return review(chosen=chosen, costs=[((4, 5), 0.0, 0.0, 0.0), (chosen, 0.02, 0.3, 0.0)])

    def choose(self, state, chosen):
        self.asked.append(('play', chosen))
        return None


class View:
    """The bit of `PlayerState` the wrapper touches."""

    def __init__(self, legal):
        self.legal = legal


def test_the_wrapper_delegates_the_decision_untouched():
    """
    §13.2: it prices the position, records, then delegates **untouched**.

    The whole contract is that reviewing cannot change what is played -- so the answer coming back
    has to be the player's own, whatever the advisor said about it.
    """
    player = Fixed(throw=(7, 8), card=11)
    wrap = Reviewing(player, Advisor())
    assert wrap.discard(View(())) == (7, 8)
    assert wrap.choose(View((11, 12))) == 11
    assert len(wrap.reviews) == 1, 'the discard was priced'


def test_a_forced_lay_is_not_a_decision_and_is_not_priced():
    """§5.10: one legal card chose nothing, and counting it would inflate the session's coverage."""
    wrap = Reviewing(Fixed(), Advisor())
    wrap.choose(View((4,)))
    assert wrap.forced == 1 and not wrap.reviews and not wrap.advisor.asked


def test_a_declined_decision_is_counted_rather_than_swallowed():
    """
    A discard-only advisor is a legitimate configuration, but a session report that did not say
    which decisions went unpriced would imply a review that never happened.
    """
    wrap = Reviewing(Fixed(), Advisor())
    wrap.discard(View(()))
    wrap.choose(View((4, 5)))
    assert len(wrap.reviews) == 1 and wrap.unpriced == 1
    assert 'not priced' in repr(wrap)


def test_the_session_total_adds_over_decisions():
    """
    §12.1: a whole hand's cost is the sum of its per-decision costs -- the same decomposition
    `epsilon` uses, which is why a review is recorded per decision and not per hand.
    """
    wrap = Reviewing(Fixed(), Advisor())
    for _ in range(3):
        wrap.discard(View(()))
    win, points = wrap.total()
    assert win == pytest.approx(0.06) and points == pytest.approx(0.9)
    assert len(wrap.mistakes) == 3


def test_a_partly_priced_session_reports_the_part_it_knows():
    """
    **The regression this exists for.** A real session at the standard size prices one hand inside
    the swept band and seven outside it, so seven of its eight hands have no win column -- and an
    earlier total summed `nan` into the win figure and reported `nan W` for the whole game. That is
    correct arithmetic and a useless report, because the partly swept lattice is the ordinary case.

    The points total must survive intact, the win total must cover exactly the decisions that have
    one, and the count of those decisions is part of the answer rather than a diagnostic.
    """
    reviews = [review(chosen=(4, 5), costs=[((4, 5), 0.02, 0.3, 0.0)]),
               review(chosen=(6, 7), costs=[((6, 7), float('nan'), 1.5, 0.0)]),
               review(chosen=(8, 9), costs=[((8, 9), float('nan'), 2.0, 0.0)])]
    win, points, reached = totals(reviews)
    assert points == pytest.approx(3.8), 'the teachable unit is known for every decision'
    assert win == pytest.approx(0.02) and reached == 1


def cost_of(points, epsilon=0.0, win=0.0):
    """A review where the chosen action gave up `points`, against a bar of `epsilon`."""
    return review(chosen=(6, 7),
                  costs=[((4, 5), 0.0, 0.0, 0.0), ((6, 7), win, points, 0.0)],
                  unit=POINTS, epsilon=epsilon)


def test_the_headline_is_the_sum_of_the_decisions_it_showed():
    """
    **The reconciliation.** A report that lists three mistakes worth 4.07 and then announces 6.16
    sends the reader hunting for 2.09 they never gave up. The missing part is every cost under the
    board's own bar -- which §12.5 says is not a cost at all, because the model cannot tell it
    from zero, and a dozen of them added together is accumulated model error wearing a total.
    """
    got = [cost_of(2.47, epsilon=0.018), cost_of(1.58, epsilon=0.018),
           cost_of(0.02, epsilon=0.018)] + [cost_of(0.001, epsilon=0.018) for _ in range(12)]
    shown = [one for one in got if one.reportable()]
    assert len(shown) == 3, 'the twelve are under the bar and are never printed'

    line = given_up(got)
    assert f'{sum(one.given_up() for one in shown):.2f} pts' in line
    assert '4.07 pts' in line and '3 of 15' in line
    # and the raw decomposition is still available to a caller that wants it (§12.1)
    assert totals(got)[1] == pytest.approx(4.082)


def test_a_session_with_nothing_above_the_bar_says_that():
    """Zero reportable is a real state -- a good session -- and not an empty one."""
    got = [cost_of(0.001, epsilon=0.018) for _ in range(9)]
    assert given_up(got) == 'nothing above the bar, over 9 decision(s)'


def test_the_win_column_reports_how_many_decisions_it_reached():
    """§12.8: `W` exists only where a solved board supplied it, so a total in it is over a subset."""
    got = [review(chosen=(6, 7), costs=[((4, 5), 0.0, 0.0, 0.0), ((6, 7), 0.05, 1.0, 0.0)]),
           review(chosen=(6, 7), unit=POINTS,
                  costs=[((4, 5), float('nan'), 0.0, 0.0), ((6, 7), float('nan'), 1.0, 0.0)])]
    line = given_up(got)
    assert '2 of 2 decision(s)' in line and 'W across 1 priced against a board' in line


def test_an_empty_session_is_not_an_error():
    """`sum` over no decisions is zero, and nothing was above a bar nothing was measured against."""
    assert totals([]) == (0, 0, 0)
    assert given_up([]) == 'nothing above the bar, over 0 decision(s)'


def test_reseeding_reaches_the_wrapped_player():
    """§9.2: a reviewed session still has to be replayable."""
    player = Fixed()
    Reviewing(player, Advisor()).reseed(17)
    assert player.seeds == [17]
