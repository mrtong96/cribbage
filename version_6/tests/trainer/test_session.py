"""
A finished game, replayed and priced (DESIGN.md §4.6b item 5).

The load-bearing claim is that **reviewing a record afterwards is reviewing the game as it was
played**: every position the record yields is the one the driver showed the seat, and pricing
them later gives the reviews a live `Reviewing` wrapper gave at the table.
"""
import math

import pytest

from version_6.src.bot import field
from version_6.src.game import driver, log
from version_6.src.rules.seats import Player
from version_6.src.rules.size import CRAMPED
from version_6.src.trainer import advise, review, session
from version_6.src.trainer.review import POINTS, WIN, Cost, Doubt, Review
from version_6.tests.conftest import BOARD


class _Watching:
    """Plays as `player` and keeps every position it was shown, with its answer."""

    def __init__(self, player, who):
        self.player, self.who, self.seen = player, who, []

    def reseed(self, value):
        self.player.reseed(value)

    def choose(self, state):
        got = self.player.choose(state)
        self.seen.append((self.who, state, got))
        return got


@pytest.fixture(scope='module')
def game(walked):
    ev, into, _ = walked
    paged, other = field.open_field(ev, CRAMPED, into), field.open_field(ev, CRAMPED)
    paged.reseed(1)
    other.reseed(2)
    one, two = _Watching(paged, Player.FIRST), _Watching(other, Player.SECOND)
    record = driver.play_game(one, two, CRAMPED, seed=9, board=(100, 104))
    return paged, other, record, one.seen + two.seen


def test_a_record_yields_every_position_the_driver_showed_and_nothing_else(game):
    _, _, record, seen = game
    got = list(log.positions(record))
    assert len(got) == 2 * record.length + sum(len(one.lays) for one in record.hands)
    shown = sorted(((who.name, repr(state), repr(review.key(chosen)))
                    for who, state, chosen in seen))
    read = sorted(((at.player.name, repr(at.seen), repr(review.key(at.chosen))) for at in got))
    assert read == shown


def test_reviewing_the_record_gives_the_reviews_the_live_wrapper_gave(game):
    paged, other, record, _ = game
    advisor = advise.Advisor(paged, worlds=15)
    paged.reseed(1)
    other.reseed(2)
    one = review.Reviewing(paged, advisor)
    two = review.Reviewing(other, advisor)
    assert driver.play_game(one, two, CRAMPED, seed=9, board=(100, 104)) == record
    later = session.review_game(record, advisor)
    for who, live in ((Player.FIRST, one), (Player.SECOND, two)):
        assert [r.costs for r in later.reviews(who)] == [r.costs for r in live.reviews]
        mine = later.of(who)
        assert sum(one.forced for one in mine) == live.forced
        assert sum(not one.priced and not one.forced for one in mine) == live.unpriced


def test_one_player_s_review_is_only_their_decisions(game):
    paged, _, record, _ = game
    got = session.review_game(record, advise.Advisor(paged, worlds=10), players={Player.SECOND})
    assert got.decisions and {one.player for one in got.decisions} == {Player.SECOND}


def _r(cost, unit):
    points = {(1,): cost, (2,): 0.0} if unit == POINTS else {(1,): 0.0, (2,): 0.0}
    win = {(1,): cost, (2,): 0.0} if unit == WIN else None
    return Review('lay', BOARD, None, (2,), review.ranked(review.costs_of(points, win), unit),
                  unit, Doubt.NONE)


def test_the_worst_are_blunders_then_mistakes_each_against_its_own_unit_s_line():
    played = session.Session(None, [session.Decision(0, Player.FIRST, 'lay', one) for one in (
        _r(0.6, POINTS), _r(0.04, WIN), _r(3.0, POINTS), _r(0.01, WIN), _r(0.07, WIN))])
    got = [(one.unit, round(one.given_up(), 3), one.severity) for one in played.worst()]
    assert got == [(POINTS, 3.0, 'blunder'), (WIN, 0.07, 'blunder'), (WIN, 0.04, 'mistake'),
                   (POINTS, 0.6, 'mistake'), (WIN, 0.01, 'mistake')]


def test_a_summary_states_its_coverage_beside_its_numbers():
    played = session.Session(None, [
        session.Decision(0, Player.FIRST, 'discard', _r(0.03, WIN)),
        session.Decision(0, Player.FIRST, 'lay', _r(1.5, POINTS)),
        session.Decision(0, Player.FIRST, 'lay'),
        session.Decision(0, Player.FIRST, 'lay', forced=True)])
    line = played.summary(Player.FIRST)
    assert ('EV model answers: +1.50 pts given up in all (+1.50 a hand), 1 inaccuracy in 1 '
            'decision(s)') in line
    assert ('board model answers: +0.0300 W given up in all, 1 inaccuracy in 1 decision(s)'
            in line) and 'mistakes: 1, +0.0300 W' in line
    assert '1 not priced' in line and '1 forced' in line
    win, points, reached = played.totals()
    assert math.isclose(win, 0.03) and math.isclose(points, 1.5) and reached == 1


def test_cost_rows_survive_the_round_trip_through_a_file(game, tmp_path):
    """A profile stores the record and re-prices it, so a saved game must review identically."""
    paged, _, record, _ = game
    advisor = advise.Advisor(paged, worlds=10)
    back = log.load(log.save(record, tmp_path / 'g.json'))
    assert [one.costs for one in session.review_game(back, advisor).reviews()] == \
           [one.costs for one in session.review_game(record, advisor).reviews()]
    assert all(isinstance(one, Cost) for r in session.review_game(back, advisor).reviews()
               for one in r.costs)
