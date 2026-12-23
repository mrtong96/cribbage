"""
A player's folder (DESIGN.md §4.6b): games stored as hands, credited to the right seat whoever
dealt first, and an estimate that re-prices them to exactly what the live game would have summed.
"""
import math

import pytest

from version_6.src.bot import field
from version_6.src.game.view import Player
from version_6.src.gui.profile import (ELO_A_POINT_A_HAND, Profile, expected, measure_baseline,
                                      read_baseline, save_baseline, slug)
from version_6.src.gui.session import Session
from version_6.src.rules.size import CRAMPED
from version_6.src.trainer import review
from version_6.src.trainer.advise import Advisor
from version_6.tests.conftest import BOARD


@pytest.fixture(scope='module')
def seats(walked):
    ev, into, _ = walked
    return field.open_field(ev, CRAMPED, into), field.open_field(ev, CRAMPED)


def _played(seats, first, seed):
    one, two = seats
    one.reseed(seed)
    two.reseed(seed + 1)
    got = Session({Player.FIRST: two, Player.SECOND: one}, CRAMPED,
                  advisor=Advisor(one, worlds=10), seed=seed, first=first, board=BOARD,
                  watching=Player.FIRST)
    got.play()
    return got


def test_a_game_is_credited_to_the_person_whoever_dealt_first(seats, tmp_path):
    profile = Profile.open('Me Myself', root=tmp_path)
    assert profile.directory.name == 'me_myself'
    for first, seed in ((Player.FIRST, 3), (Player.SECOND, 4)):
        session = _played(seats, first, seed)
        entry = profile.record(session, Player.FIRST)
        assert entry['dealt_first'] is (first is Player.FIRST)
        assert entry['seat'] == ('FIRST' if first is Player.FIRST else 'SECOND')
        assert entry['won'] is (session.winner is Player.FIRST)
        assert profile.game(entry) == session.record
    again = Profile.open('me myself', root=tmp_path)
    assert [one['index'] for one in again.entries] == [1, 2]
    assert 'dealing first' in again.describe()


def test_the_estimate_re_prices_to_what_the_live_games_summed_in_both_systems(seats,
                                                                                tmp_path):
    profile = Profile.open('p', root=tmp_path)
    live_points, live_win, hands = 0.0, 0.0, 0
    for first, seed in ((Player.FIRST, 5), (Player.SECOND, 6), (Player.FIRST, 7)):
        session = _played(seats, first, seed)
        profile.record(session, Player.FIRST)
        mine = [r for r in session.mine(Player.FIRST) if r.erred]
        live_points += sum(r.given_up() for r in mine if r.unit == review.POINTS)
        live_win += sum(r.given_up() for r in mine if r.unit == review.WIN)
        hands += len(session.turns)
    one, _ = seats
    got = profile.estimate(Advisor(one, worlds=10))
    assert got['games'] == 3 and got['hands'] == hands
    assert math.isclose(got['points_a_hand'], live_points / hands, abs_tol=1e-12)
    assert math.isclose(got['win_a_game'], live_win / 3, abs_tol=1e-12)
    assert live_win > 0, 'these games start where the board model answers'
    assert got['implied'] == pytest.approx(
        min(1.0, max(0.0, expected(got['elo']) - got['win_a_game'])))
    assert got['error'] is not None and got['elo'] == pytest.approx(
        -got['points_a_hand'] * ELO_A_POINT_A_HAND)
    words = Profile.phrase(got)
    assert 'a hand given up to the bot' in words and 'of a win given up a game' in words


def test_a_baseline_is_measured_filed_under_its_field_and_subtracted(seats, tmp_path):
    one, two = seats
    measured = measure_baseline(one, two, CRAMPED, games=2, seed=3, worlds=10, board=BOARD)
    assert measured['model'] == one.name and measured['seat_games'] == 4
    assert measured['error'] is not None and measured['win_a_game'] == measured['win_a_game']
    profile = Profile.open('p', root=tmp_path)
    profile.record(_played(seats, Player.FIRST, 5), Player.FIRST)
    raw = profile.estimate(Advisor(one, worlds=10))
    assert raw['baseline'] is None and 'uncalibrated' in Profile.phrase(raw)
    save_baseline(dict(measured, model='another field', points_a_hand=9.0), root=tmp_path)
    assert profile.estimate(Advisor(one, worlds=10))['baseline'] is None, \
        'a baseline from other models must not calibrate this one'
    save_baseline(measured, root=tmp_path)
    assert read_baseline(one.name, root=tmp_path) == measured
    got = profile.estimate(Advisor(one, worlds=10))
    assert got['points_a_hand'] == pytest.approx(raw['points_a_hand'] - measured['points_a_hand'])
    assert got['win_a_game'] == pytest.approx(raw['win_a_game'] - measured['win_a_game'])
    assert got['elo'] == pytest.approx(-got['points_a_hand'] * ELO_A_POINT_A_HAND)
    assert 'calibrated: the bot gives up' in Profile.phrase(got)


def test_the_exchange_is_section_4_3k_s_and_the_curve_is_the_elo_curve():
    assert ELO_A_POINT_A_HAND == pytest.approx(101.08, abs=0.01)
    assert expected(0.0) == 0.5 and expected(-36) == pytest.approx(0.448, abs=0.001)


def test_a_name_with_nothing_usable_is_refused():
    with pytest.raises(ValueError):
        slug('!!!')
