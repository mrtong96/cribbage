"""
The discard priced in both units by two rungs (DESIGN.md §4.6b item 3).

What has to hold: each unit's best split is **exactly** the split that rung would have served, so
a review and a move cannot come apart; outside the band the review is in points and says so; and
wrapping both seats in review changes nothing about the game.
"""
import math

import pytest

from version_6.src.bot import field
from version_6.src.game import driver
from version_6.src.rules import deck
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import CRAMPED
from version_6.src.state.solver import SolverState
from version_6.src.trainer import advise, review
from version_6.src.trainer.review import POINTS, WIN, Doubt
from version_6.tests.conftest import BOARD


@pytest.fixture(scope='module')
def paged(walked):
    ev, into, _ = walked
    return field.open_field(ev, CRAMPED, into)


def _seen(board, seat, seed):
    deck.seed(seed)
    cards, _ = deck.deal(CRAMPED)
    return SolverState.at_discard(CRAMPED, cards.pone, cards.dealer, board).project(seat)


@pytest.mark.parametrize('seat', [Seat.PONE, Seat.DEALER])
def test_at_a_covered_board_each_unit_s_best_is_the_split_that_rung_serves(paged, seat):
    advisor = advise.Advisor(paged)
    for seed in range(6):
        seen = _seen(BOARD, seat, seed)
        got = advisor.discard(seen, paged.blind.choose(seen))
        assert got.unit == WIN and got.doubt is Doubt.NONE and got.standing.played == 2
        assert got.epsilon == (0.0125 if seat is Seat.PONE else 0.0250)
        assert len(got.costs) == math.comb(CRAMPED.dealt, CRAMPED.thrown)
        assert all(one.priced and one.win >= 0 and one.points >= 0 for one in got.costs)
        #: costs and not identities, because a tie is served as a coin flip between equals
        cost = {one.action: one for one in got.costs}
        assert cost[review.key(paged.blind.choose(seen))].points == 0.0, 'points are the EV\'s'
        assert cost[review.key(paged.mounted(BOARD).choose(seen))].win == 0.0, 'W is the board\'s'
        assert got.costs[0].win == 0.0 and got.cost.points == 0.0


def test_outside_the_band_a_review_is_in_points_and_says_it_is_the_fallback(paged):
    advisor = advise.Advisor(paged)
    seen = _seen((30, 41), Seat.PONE, 2)
    chosen = paged.blind.choose(seen)
    got = advisor.discard(seen, chosen)
    assert got.unit == POINTS and got.doubt is Doubt.FALLBACK and not got.standing.solved
    assert all(not one.priced for one in got.costs)
    assert got.took_best and not got.reportable()


def test_reviewing_both_seats_does_not_change_the_game(paged, walked):
    ev, _, _ = walked
    other = field.open_field(ev, CRAMPED)

    def game(first, second):
        paged.reseed(1)
        other.reseed(2)
        return driver.play_game(first, second, CRAMPED, seed=4, board=BOARD)

    plain = game(paged, other)
    one = review.Reviewing(paged, advise.Advisor(paged, worlds=20))
    two = review.Reviewing(other, advise.Advisor(paged, worlds=20))
    assert game(one, two) == plain, 'reviewing reaches no stream a seat plays from'
    kinds = {got.kind for got in one.reviews + two.reviews}
    assert kinds == {'discard', 'lay'}


def test_every_lay_carries_the_model_s_own_reach_and_a_discard_none(paged):
    """
    The tier rides the whole hand: the reach only falls, and the tail adds no factor, so an
    unsettled window leaves the last three lays unsettled too.
    """
    advisor = advise.Advisor(paged, worlds=8, recheck=0)
    seen = _seen((30, 41), Seat.PONE, 2)
    assert advisor.discard(seen, paged.blind.choose(seen)).reach is None
    from version_6.src.trainer.rollout import Inconsistent
    from version_6.tests.trainer.test_rollout import _decision
    for lays in (1, 5):
        state = _decision(paged, (30, 41), lays=lays)
        try:
            got = advisor.lay(state, state.legal()[0])
        except Inconsistent:
            continue
        assert got.reach is not None and 0.0 <= got.reach <= 1.0
        assert got.reach == pytest.approx(paged.blind.line(state))
