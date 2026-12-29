"""
What a review says (DESIGN.md §4.6b, version_5 §12.4-12.5): both units, each from its own best, and
nothing reported below its own bar -- gated in the unit the answering model optimised.
"""
import math

import pytest

from version_6.src.trainer import review
from version_6.src.trainer.review import POINTS, WIN, Cost, Doubt, Review


def _review(chosen, points, win=None, epsilon=0.0, error=0.0):
    unit = WIN if win else POINTS
    costs = review.costs_of(points, win)
    if error:
        costs = tuple(Cost(one.action, one.win, one.points, error) for one in costs)
    return Review('discard', (0, 0), None, chosen, review.ranked(costs, unit), unit,
                  Doubt.NONE if win else Doubt.FALLBACK, epsilon)


def test_each_unit_is_measured_from_its_own_best_and_is_never_negative():
    got = {one.action: one for one in review.costs_of({(1,): 2.0, (2,): 1.5, (3,): -1.0},
                                                      {(1,): 0.40, (2,): 0.45, (3,): 0.10})}
    assert got[(1,)].points == 0.0 and math.isclose(got[(1,)].win, 0.05)
    assert got[(2,)].win == 0.0 and got[(2,)].points == 0.5
    assert all(one.win >= 0 and one.points >= 0 for one in got.values())


def test_the_best_action_is_the_one_its_own_unit_ranks_first_and_disagreement_is_visible():
    points = {(1,): 2.0, (2,): 1.5}
    win = {(1,): 0.40, (2,): 0.45}
    at_board = _review((1,), points, win)
    assert at_board.best == (2,) and not at_board.took_best and at_board.disagree
    away = _review((1,), points)
    assert away.best == (1,) and away.took_best and not away.disagree


def test_a_cost_under_the_board_s_epsilon_is_not_a_mistake_and_one_above_it_is():
    points = {(1,): 2.0, (2,): 1.0}
    win = {(1,): 0.50, (2,): 0.49}
    assert not _review((2,), points, win, epsilon=0.02).reportable()
    assert _review((2,), points, win, epsilon=0.005).reportable()


def test_the_gate_is_in_the_unit_the_model_optimised_so_points_alone_still_report():
    """version_5's defect: gating on the win column found every fallback cost zero."""
    got = _review((2,), {(1,): 3.0, (2,): 0.8})
    assert got.unit == POINTS and not got.cost.priced
    assert got.reportable() and got.severity == 'blunder'


def test_a_sampled_cost_inside_twice_its_error_is_noise():
    points = {(1,): 1.0, (2,): 0.7}
    assert not _review((2,), points, error=0.2).reportable()
    assert _review((2,), points, error=0.1).reportable()


def test_actions_compare_by_their_cards_and_not_their_order():
    got = _review((5, 2), {(2, 5): 1.0, (1, 3): 0.0})
    assert got.took_best and got.cost.points == 0.0


def test_the_tally_is_two_systems_and_reconciles_with_what_is_shown():
    at_board = _review((2,), {(1,): 2.0, (2,): 1.0}, {(1,): 0.6, (2,): 0.5})
    fallback = _review((2,), {(1,): 2.0, (2,): 1.5})
    quiet = _review((2,), {(1,): 2.0, (2,): 1.9}, {(1,): 0.6, (2,): 0.599}, epsilon=0.01)
    win, points, reached = review.totals([at_board, fallback, quiet])
    assert reached == 2 and math.isclose(win, 0.101) and math.isclose(points, 1.6)
    got = review.tally([at_board, fallback, quiet], hands=2).splitlines()
    assert got == [
        'points, where the EV model answers: +0.50 pts given up in all (+0.25 a hand), '
        '1 inaccuracy in 1 decision(s)',
        '  blunders: 0, +0.00 pts', '  mistakes: 1, +0.50 pts', '  inside the band: 0, +0.00 pts',
        '  by decision: discards +0.50 pts over 1',
        'win rate, where a board model answers: +0.1010 W given up in all, 2 inaccuracies in 2 '
        'decision(s)',
        '  blunders: 1, +0.1000 W', '  mistakes: 0, +0.0000 W', '  inside the band: 1, +0.0010 W',
        '  by decision: discards +0.1010 W over 2'], 'points do not count where W answers'


def test_errors_are_named_in_chess_terms_each_unit_by_its_own_objective():
    blunder = _review((2,), {(1,): 1.0, (2,): 0.0})
    mistake = _review((2,), {(1,): 0.9, (2,): 0.0})
    hidden = _review((2,), {(1,): 1.5, (2,): 0.0}, epsilon=2.0)
    noisy = _review((2,), {(1,): 0.4, (2,): 0.0}, error=0.3)
    best = _review((1,), {(1,): 0.9, (2,): 0.0})
    got = (blunder, mistake, hidden, noisy, best)
    assert [one.severity for one in got] == \
        ['blunder', 'mistake', 'inaccuracy', 'inaccuracy', 'best'], 'a blunder is a mistake first'
    assert [one.shown for one in got] == [True, True, False, False, False]
    points = {(1,): 0.0, (2,): 3.0}
    assert _review((2,), points, {(1,): 0.60, (2,): 0.54}).severity == 'blunder'
    assert _review((2,), points, {(1,): 0.60, (2,): 0.57}).severity == 'mistake', \
        'at a board the line is five points of win probability, whatever the points say'


def test_a_split_best_in_win_probability_is_no_error_whatever_it_costs_in_points():
    got = _review((1,), {(1,): 0.0, (2,): 2.0}, {(1,): 0.6, (2,): 0.5})
    assert got.took_best and not got.erred and got.severity == 'best'
    assert got.cost.points == 2.0


class _Player:
    name = 'p'

    def __init__(self, answers):
        self.answers, self.seeds = list(answers), []

    def reseed(self, value):
        self.seeds.append(value)

    def choose(self, state):
        return self.answers.pop(0)


class _State:
    def __init__(self, starter, legal=()):
        self.starter, self._legal = starter, legal

    def legal(self):
        return self._legal


class _Advisor:
    def __init__(self):
        self.asked = []

    def review(self, state, chosen):
        self.asked.append(chosen)
        return None if state.starter is not None else _review(chosen, {(1,): 1.0, (2,): 0.0})


def test_the_wrapper_hands_back_the_player_s_own_choice_and_counts_what_it_could_not_price():
    player, advisor = _Player([(2,), 7, 9]), _Advisor()
    wrapped = review.Reviewing(player, advisor)
    wrapped.reseed(11)
    assert wrapped.choose(_State(None)) == (2,)
    assert wrapped.choose(_State(4, legal=(7,))) == 7, 'a forced lay is played and not priced'
    assert wrapped.choose(_State(4, legal=(9, 10))) == 9
    assert player.seeds == [11] and advisor.asked == [(2,), 9]
    assert (len(wrapped.reviews), wrapped.forced, wrapped.unpriced) == (1, 1, 1)
    assert wrapped.shown == wrapped.reviews


def test_a_sampled_deviation_is_an_inaccuracy_whatever_its_sign_but_never_a_credit():
    costs = (Cost(5, math.nan, -0.3, 0.2), Cost(3, math.nan, 0.0, 0.0), Cost(7, math.nan, 2.0, 0.1))
    def at(chosen):
        return Review('lay', (0, 0), None, chosen, review.ranked(costs, POINTS), POINTS,
                      Doubt.FALLBACK, reference=3)
    assert at(3).best == 3 and at(3).took_best and at(3).severity == review.BEST
    cheaper = at(5)
    assert cheaper.erred and cheaper.given_up() == -0.3 and cheaper.severity == review.INACCURACY
    assert not cheaper.shown, 'a card the worlds preferred is never told as a mistake'
    assert at(7).severity == review.BLUNDER
    words = review.tally([at(3), at(7), cheaper])
    assert cheaper.charged() == 0.0 and at(7).charged() == 2.0
    assert '+2.00 pts given up in all' in words, 'a card the worlds preferred is not a credit'
    assert "within noise of the model's own card, reading better (not counted): 1, -0.30 pts" in words
    assert 'blunders: 1, +2.00 pts' in words and 'lays +2.00 pts over 3' in words


def test_a_recheck_names_a_model_gap_which_is_told_and_never_charged():
    def at(points, error, recheck):
        costs = (Cost(3, math.nan, 0.0, 0.0), Cost(5, math.nan, points, error))
        return Review('lay', (0, 0), None, 5, review.ranked(costs, POINTS), POINTS,
                      Doubt.FALLBACK, reference=3, recheck=recheck)
    gap = at(-0.4, 0.05, (-0.4, 0.05, 3000))
    assert gap.gap and gap.severity == review.GAP and gap.shown and gap.charged() == 0.0
    noise = at(-0.05, 0.05, (-0.05, 0.05, 3000))
    assert not noise.gap and noise.severity == review.INACCURACY and not noise.shown
    unchecked = at(-0.9, 0.2, None)
    assert not unchecked.gap, 'a first pricing selected for reading cheap is not evidence'
    words = review.tally([gap, noise])
    assert '+0.00 pts given up in all' in words
    assert ("model gaps, your lay beating the model's card on a recheck (not counted): 1, -0.40"
            in words)
    assert "within noise of the model's own card, reading better (not counted): 1, -0.05" in words


def _at(board, chosen, points, doubt=Doubt.FALLBACK, unit=POINTS, win=None):
    costs = review.costs_of(points, win)
    return Review('discard', board, None, chosen, review.ranked(costs, unit), unit, doubt)


def test_past_the_horizon_the_ev_model_s_blunder_is_shown_and_never_counted():
    """
    Hand 11 of the user's notes: dealer on 118 against a pone on 117 who counts out first, keeping
    for the pegging, called a blunder by the EV model the review fell back to. Past `HORIZON` that
    is the race and not an error, so it is told and no total counts it.
    """
    points = {(1, 2): 3.0, (3, 4): 1.94}
    late = _at((118, 117), (3, 4), points)
    assert late.endgame and late.severity == review.ENDGAME and late.shown
    assert not late.erred, 'so `tally`, the profile and its estimate leave it out'
    assert 'past 90' in review.tally([late]) and '+0.00 pts given up in all' in review.tally([late])


def test_the_horizon_is_either_seat_and_reads_the_board_at_the_deal():
    points = {(1, 2): 3.0, (3, 4): 1.94}
    assert _at((90, 90), (3, 4), points).severity == review.BLUNDER, 'at 90 the EV model still counts'
    assert _at((91, 10), (3, 4), points).endgame
    assert _at((10, 91), (3, 4), points).endgame
    assert _at((118, 117), (1, 2), points).severity == review.BEST, 'the best is still the best'


def test_a_board_model_s_review_counts_past_the_horizon_because_it_plays_the_race():
    win = {(1, 2): 0.70, (3, 4): 0.60}
    points = {(1, 2): 3.0, (3, 4): 1.94}
    solved = _at((120, 120), (3, 4), points, doubt=Doubt.NONE, unit=WIN, win=win)
    assert not solved.endgame and solved.erred and solved.severity == review.BLUNDER


def _lay(chosen, points, reach, error=0.0, reference=None):
    costs = review.costs_of(points)
    if error:
        costs = tuple(Cost(one.action, one.win, one.points, error) for one in costs)
    return Review('lay', (30, 40), None, chosen, review.ranked(costs, POINTS), POINTS,
                  Doubt.FALLBACK, reference=reference, reach=reach)


def test_confidence_is_how_often_the_model_s_play_reaches_it_in_three_tiers():
    points = {1: 3.0, 2: 2.4}
    assert _lay(2, points, None).confidence == review.STANDARD, 'a discard, or no reach, is standard'
    assert _lay(2, points, 1e-6).confidence == review.STANDARD
    assert _lay(2, points, 9.9e-7).confidence == review.LOW_CONFIDENCE
    assert _lay(2, points, 1e-7).confidence == review.LOW_CONFIDENCE
    assert _lay(2, points, 9.9e-8).confidence == review.UNRELIABLE


def test_low_confidence_is_counted_and_said_and_unreliable_is_told_and_never_counted():
    from version_6.src.gui.phrasing import describe
    from version_6.src.rules.size import CRAMPED
    points = {1: 3.0, 2: 2.4}
    low = _lay(2, points, 3e-7)
    assert low.erred and low.severity == review.MISTAKE
    assert 'low confidence: seldom reached' in describe(low, CRAMPED)
    assert 'e-0' not in describe(low, CRAMPED), 'the tier is said, the number is not'
    lost = _lay(2, points, 6e-8)
    assert not lost.erred and lost.severity == review.UNRELIABLE and lost.shown
    assert 'unreliable' in describe(lost, CRAMPED) and 'not counted' in describe(lost, CRAMPED)
    text = review.tally([low, lost])
    assert 'unreliable' in text and 'low confidence: 1' in text
    assert '+0.60 pts given up in all' in text, 'only the low-confidence one is counted'


def test_an_unreliable_review_measures_from_the_rollouts_best_not_the_untrained_card():
    """Note 2: the head's QS is untrained; the rollouts' 4H is the yardstick, either way round."""
    four, queen = 13, 47
    priced = (Cost(four, math.nan, -0.74, 0.04), Cost(queen, math.nan, 0.0, 0.04))
    took_model = Review('lay', (82, 87), None, queen, review.ranked(priced, POINTS), POINTS,
                        Doubt.FALLBACK, reference=queen, reach=6e-8)
    took_rollout = Review('lay', (82, 87), None, four, review.ranked(priced, POINTS), POINTS,
                          Doubt.FALLBACK, reference=queen, reach=6e-8)
    assert took_model.severity == review.UNRELIABLE
    assert took_model.behind_rollouts() == pytest.approx(0.74)
    assert took_rollout.severity == review.BEST, 'agreeing with the rollouts is not a gap'
    assert not took_model.erred and not took_rollout.erred
