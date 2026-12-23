"""
§13.7's folder of games, and the rule that makes it worth keeping.

**What is stored is hands, not mistakes.** A verdict is a statement about a policy, and version_5's
policy changes underneath the player continuously as the sweep advances -- so a profile that froze
its verdicts would hold a season of numbers meaning different things. The tests that matter here
are the ones that would still pass if that rule were broken in the obvious way, so they check the
consequence instead: the same game, re-priced by a different model, gives a different answer.
"""
import json

import pytest

from version_5.src.game import driver, log as logmod
from version_5.src.gui.profile import Entry, Profile, list_profiles, slug
from version_5.src.gui.session import Session
from version_5.src.ladder.rung import RandomPlayer
from version_5.src.rules.seats import Player, Seat
from version_5.src.rules.size import MINI as S
from version_5.src.trainer.review import WIN, Cost, Review


class Stub:
    """
    An advisor standing in for a model at a stated exploitability.

    `epsilon` is the dial, because that is what actually moves as the sweep advances: §12.5 refuses
    to report a cost under the board's own bar, so the same hand priced by a better-converged model
    yields more reportable decisions without any of the costs changing.
    """

    def __init__(self, cost, epsilon):
        self.cost = cost
        self.epsilon = epsilon

    def discard(self, state, chosen):
        got = tuple(sorted(int(c) for c in chosen))
        return Review(kind='discard', board=(0, 0), seat=state.seat, chosen=got,
                      costs=(Cost((-1, -1), 0.0, 0.0), Cost(got, self.cost, self.cost * 20)),
                      unit=WIN, epsilon=self.epsilon)

    def choose(self, state, chosen):
        return Review(kind='play', board=(0, 0), seat=state.seat, chosen=int(chosen),
                      costs=(Cost(-1, 0.0, 0.0), Cost(int(chosen), self.cost, self.cost * 10)),
                      unit=WIN, epsilon=self.epsilon)


def advisor(cost=0.05, epsilon=0.0):
    return lambda board, dealer: Stub(cost, epsilon)


def played(seed=5, cost=0.05):
    got = Session({Player.FIRST: RandomPlayer(S, seed=1), Player.SECOND: RandomPlayer(S, seed=2)},
                  size=S, advisor_for=advisor(cost), seed=seed, watching=Player.FIRST)
    got.play()
    return got


# --- the folder --------------------------------------------------------------------------------

def test_a_name_that_reduces_to_nothing_is_refused():
    """Mangling would silently merge two people's records, which is the one unrecoverable bug."""
    assert slug('  Mr Tong  ') == 'mr_tong'
    for bad in ('', '   ', '!!!'):
        with pytest.raises(ValueError):
            slug(bad)


def test_opening_a_profile_creates_its_tree(tmp_path):
    got = Profile.open('tester', root=tmp_path)
    assert (got.directory / 'games').is_dir()
    assert (got.directory / 'profile.json').exists()
    assert list_profiles(tmp_path) == ['tester']


def test_a_recorded_game_is_on_disk_before_its_line_is(tmp_path):
    """A crash between the two must leave a replayable game, not a line pointing at nothing."""
    got = Profile.open('tester', root=tmp_path)
    entry = got.record(played(), who=Player.FIRST, model='test')
    where = got.directory / entry.log
    assert where.exists()
    assert len(got.entries) == 1 and got.entries[0]['index'] == 1


def test_the_stored_game_replays(tmp_path):
    """§6.7: a log that cannot be re-run is a record of an argument nobody can check."""
    got = Profile.open('tester', root=tmp_path)
    session = played()
    entry = got.record(session, who=Player.FIRST)
    back = got.game(got.entries[0])
    assert back == session.record
    assert logmod.matches(logmod.replay(back), back)


def test_a_half_written_line_does_not_lose_the_season(tmp_path):
    """A killed session leaves one bad line; refusing to open would lose every good one."""
    got = Profile.open('tester', root=tmp_path)
    got.record(played(seed=5), who=Player.FIRST)
    with got.games_file.open('a') as handle:
        handle.write('{"index": 2, "half')
    again = Profile.open('tester', root=tmp_path)
    assert len(again.entries) == 1


def test_the_seat_travels_with_the_game(tmp_path):
    """
    A log holds both sides, so without the seat a replay attributes the opponent's decisions to
    the profile's owner -- §4.3's confusion, arriving months later.
    """
    got = Profile.open('tester', root=tmp_path)
    entry = got.record(played(), who=Player.SECOND)
    assert entry.seat == Player.SECOND.value
    assert got.entries[0]['seat'] == 'second'


# --- the totals --------------------------------------------------------------------------------

def test_the_totals_split_on_who_held_the_first_deal():
    """
    Blending them lets the deal read as skill, which is what a player tracking progress must not
    be shown (§13.7).
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        got = Profile.open('tester', root=tmp)
        for seed in (3, 4, 5):
            session = Session(
                {Player.FIRST: RandomPlayer(S, seed=1), Player.SECOND: RandomPlayer(S, seed=2)},
                size=S, advisor_for=advisor(), seed=seed, watching=Player.FIRST,
                first_dealer=Player.FIRST if seed % 2 else Player.SECOND)
            session.play()
            got.record(session, who=Player.FIRST)

        summary = got.summary()
        assert summary['games'] == 3
        assert summary['games_with_first_deal'] == 2
        assert summary['win_rate_with_first_deal'] is not None
        assert summary['win_rate_without_first_deal'] is not None
        assert 'with the first deal' in got.describe()


def test_the_line_records_what_was_shown_and_which_model_said_it(tmp_path):
    """§6.7: a verdict without the model that produced it cannot be compared to a later one."""
    got = Profile.open('tester', root=tmp_path)
    entry = got.record(played(cost=0.05), who=Player.FIRST, model='band-239')
    assert entry.model == 'band-239'
    assert entry.priced > 0 and entry.points_given_up > 0
    assert entry.reached == entry.priced, 'the stub prices both units on every decision'


# --- the rule ----------------------------------------------------------------------------------

def test_the_same_game_re_priced_by_a_different_model_gives_a_different_answer(tmp_path):
    """
    **The point of storing hands.** If verdicts were frozen at play time, this could not happen --
    and a season of them would be a mix of judgements from models that no longer exist.
    """
    got = Profile.open('tester', root=tmp_path)
    got.record(played(cost=0.05), who=Player.FIRST, model='then')

    # a coarse model cannot resolve a cost of 0.05 and reports nothing; a converged one can
    coarse = [s for _, s in got.review(advisor(0.05, epsilon=0.2))]
    settled = [s for _, s in got.review(advisor(0.05, epsilon=0.0))]
    assert len(coarse) == len(settled) == 1
    assert sum(len(one.mistakes) for one in coarse) == 0
    assert sum(len(one.mistakes) for one in settled) > 0

    # and the line written at play time is untouched by either, because it is a record of what
    # was shown rather than an answer anything reads
    assert got.entries[0]['model'] == 'then'


def test_leaks_pool_by_decision_and_by_role(tmp_path):
    """Inside one game the catalogue is noise; the question a season can answer is coarser."""
    got = Profile.open('tester', root=tmp_path)
    for seed in (3, 4):
        got.record(played(seed=seed), who=Player.FIRST)
    found = got.leaks(advisor(0.5, epsilon=0.0))
    assert found['hands'] > 0
    assert found['per_hand'], 'nothing was attributed'
    for key in found['per_hand']:
        assert ('dealing' in key or 'receiving' in key)
        assert ('discard' in key or 'play' in key)
