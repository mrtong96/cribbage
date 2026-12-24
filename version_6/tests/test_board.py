"""
The walk §4.3r's board models are trained along, and the two shapes it has to get right (M15).

A shell is where the walk's cost comes from and the descending order is what makes a board-aware
seat playable before the walk is finished, so both are pinned here rather than left to a run to
discover. **The ordering claim is the load-bearing one**: a hand only ever raises the score
total, so every board a game reaches from `B` sits in a shell already walked -- which is what
lets the duel field a board-aware model at `B` against successors that are themselves trained.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from version_6.src.rules.size import CRAMPED, MINI, STANDARD
from version_6.tools import board


def test_a_shell_holds_one_more_board_than_the_one_above_it():
    """`k + 1` boards in shell `k`, which is where the quadratic total comes from."""
    for size in (MINI, CRAMPED, STANDARD):
        for deep in range(6):
            assert len(board.shell(size, deep)) == deep + 1, (size, deep)


def test_shell_zero_is_the_target_corner_and_nothing_else():
    """The walk starts at the one board where both seats need a single point."""
    for size in (MINI, CRAMPED, STANDARD):
        assert board.shell(size, 0) == [(size.target - 1, size.target - 1)]


def test_every_board_in_a_shell_shares_one_total_and_is_on_the_board():
    """A shell is a diagonal, and a diagonal that runs off the board is clipped and not wrapped."""
    size = CRAMPED
    most = size.target - 1
    for deep in range(0, 2 * most + 1):
        got = board.shell(size, deep)
        assert got, deep
        assert len({sum(one) for one in got}) == 1, deep
        assert all(0 <= one <= most and 0 <= two <= most for one, two in got), deep
        assert len(set(got)) == len(got), deep


def test_the_shells_partition_the_board_exactly_once():
    """
    **Nothing is trained twice and nothing is missed**, which a walk cannot check for itself:
    it writes one artifact a board and a duplicate would overwrite rather than raise.
    """
    size = MINI
    most = size.target - 1
    seen = [one for deep in range(2 * most + 1) for one in board.shell(size, deep)]
    assert sorted(seen) == sorted((one, two) for one in range(most + 1)
                                  for two in range(most + 1))


def test_a_shell_is_reached_only_from_shells_already_walked():
    """
    **The ordering the duel rests on** (§4.3r). A hand awards at least one point to somebody, so
    a game at a board in shell `k` moves to a board in some shell below `k` and never back. That
    is what makes `bot/solved.Boarded` fieldable mid-walk: every successor is already trained.
    """
    size = MINI
    most = size.target - 1
    for deep in range(1, 2 * most + 1):
        for one, two in board.shell(size, deep):
            #: any award to either seat, which is every move a hand can make
            for gain, other in ((1, 0), (0, 1), (3, 2), (0, 7)):
                after = (min(one + gain, most), min(two + other, most))
                if after == (one, two):
                    continue
                deeper = 2 * most - sum(after)
                assert deeper < deep, (deep, (one, two), after)


def test_a_model_s_name_carries_the_board_that_fields_it():
    """A file name is how a walk is resumed, so the board has to be readable off it."""
    got = board.named('standard', '', (120, 118), 1)
    assert got == 'standard-b120-118-r01'
    assert board.named('standard', '-x', (7, 0), 12) == 'standard-x-b007-000-r12'
    #: and two boards of one shell never collide
    names = {board.named('standard', '', one, 1) for one in board.shell(STANDARD, 9)}
    assert len(names) == 10


def test_the_walk_takes_ten_cores_by_default():
    """§8.2's cap on this machine, which a driver carries rather than a caller remembering."""
    assert board.WORKERS == 10


@pytest.mark.parametrize('deep,boards', [(9, 45), (10, 55), (20, 210)])
def test_the_cost_of_a_walk_is_the_board_count_the_design_prices(deep, boards):
    """§4.3r's budget table, which is read off this and nothing else."""
    assert sum(len(board.shell(STANDARD, one)) for one in range(deep)) == boards
    assert np.array_equal(np.array(board.shell(STANDARD, 1)), np.array([(119, 120), (120, 119)]))


def _read(pone: float, dealer: float, pairs_: int = 1000):
    """A board's two readings whose scores are exactly `pone` and `dealer` over a half."""
    from version_6.src.ladder.pairs import Observation

    def one(edge):
        wins = round(edge * 2 * pairs_)
        return Observation('h', 'ev', (0, 0), (1.0,) * wins + (0.5,) * (pairs_ - wins), 0)
    return one(pone), one(dealer)


def test_the_walk_stops_only_when_no_seat_anywhere_takes_the_edge():
    """§4.3r's rule, at the threshold and either side of it."""
    assert board.EDGE == 0.005
    assert not board.walks({(120, 119): _read(0.004, 0.0), (119, 120): _read(0.0, 0.0035)})
    assert board.walks({(120, 119): _read(0.0, 0.005)}), 'at the threshold the walk goes on'
    assert board.walks({(120, 119): _read(0.0, 0.0), (119, 120): _read(0.006, -0.02)})


def test_one_seat_is_not_diluted_by_the_other_or_by_the_shell():
    """
    **Max over seats and boards, never a mean.** A pooled rule would stop here: the seats average
    0.003 and the shell's lopsided boards average far less, yet one seat takes 1.2%.
    """
    readings = {(120, 100 + at): _read(0.0, 0.0) for at in range(20)}
    readings[(120, 120)] = _read(0.006, 0.0)
    assert board.walks(readings)


def test_a_board_is_read_back_off_the_name_it_was_written_as():
    """The duel fields a model at the board its name carries, which is the one it was loaded at."""
    for one in board.shell(STANDARD, 9) + [(7, 0)]:
        for tag in ('', '-smoke'):
            assert board.board_of(f'runs/{board.named("mini", tag, one, 3)}.npz') == one


def test_duel_shards_tile_each_board_s_seeds_exactly():
    """Shards that lapped would replay decks and correlate what the rule treats as independent."""
    for many, parts in ((5_600, 10), (7, 10), (13, 4)):
        cuts = board._split(many, parts)
        assert cuts[0][0] == 0 and cuts[-1][1] == many
        assert all(hi == lo for (_, hi), (lo, _) in zip(cuts, cuts[1:]))
        assert all(hi > lo for lo, hi in cuts)


class _Walk(board.Walk):
    """`settle` with the training and the duels scripted: `gains[r]` is round r over round r-1."""

    def __init__(self, gains, rounds=0, pairs_=1000, against_ev=(0.0, 0.0), floor=1):
        self.got = SimpleNamespace(rounds=rounds, pairs=pairs_, min_rounds=floor)
        self.gains, self.against_ev = gains, against_ev
        self.finals, self.log = {}, []

    def train(self, board_, played):
        self.log.append(('train', played))

    def read(self, board_, played, against):
        self.log.append(('read', played, against))
        return _read(*(self.gains[played] if against == played - 1 else self.against_ev))

    def model(self, board_, played):
        return f'r{played}'

    def show(self, *_):
        pass


def test_a_board_trains_another_round_only_while_the_last_one_gained_the_edge():
    walk = _Walk({1: (0.07, 0.01), 2: (0.0, 0.006), 3: (0.004, -0.01)}, against_ev=(0.08, 0.02))
    got = walk.settle((120, 120))
    assert [one for one in walk.log if one[0] == 'train'] == [('train', 1), ('train', 2),
                                                              ('train', 3)]
    assert walk.finals == {(120, 120): 'r3'}, 'the last round trained is the one fielded'
    assert walk.log[-1] == ('read', 3, 0), 'the descent reads the final round against the EV model'
    assert got[0].score == pytest.approx(0.58)


def test_round_one_is_read_against_the_ev_model_and_not_read_twice():
    walk = _Walk({1: (0.001, 0.002)})
    got = walk.settle((119, 120))
    assert walk.log == [('train', 1), ('read', 1, 0)]
    assert walk.finals == {(119, 120): 'r1'}
    assert got[1].score == pytest.approx(0.502)


def test_a_board_trains_to_the_floor_even_when_an_early_round_falls_under_the_edge():
    """Round two's dip is the oscillation, not convergence: the edge is read from round three."""
    walk = _Walk({1: (0.07, 0.003), 2: (0.001, -0.05), 3: (0.002, 0.12), 4: (0.001, 0.002)},
                 floor=3)
    walk.settle((120, 119))
    assert [one[1] for one in walk.log if one[0] == 'train'] == [1, 2, 3, 4]
    assert walk.finals == {(120, 119): 'r4'}
    walk = _Walk({1: (0.001, 0.0), 2: (0.0, 0.001), 3: (0.0, 0.0)}, floor=3)
    walk.settle((120, 119))
    assert [one[1] for one in walk.log if one[0] == 'train'] == [1, 2, 3], \
        'a board under the edge throughout stops at the floor, not before it and not after'


def test_the_default_floor_is_three_rounds():
    assert board.MINIMUM == 3


def test_the_round_cap_stops_a_board_that_is_still_gaining():
    walk = _Walk({one: (0.05, 0.05) for one in range(1, 9)}, rounds=2)
    walk.settle((120, 120))
    assert [one[1] for one in walk.log if one[0] == 'train'] == [1, 2]
    assert walk.finals == {(120, 120): 'r2'}


def test_without_a_duel_a_board_trains_the_rounds_it_is_given():
    walk = _Walk({}, rounds=3, pairs_=0)
    assert walk.settle((120, 120)) is None
    assert walk.log == [('train', 1), ('train', 2), ('train', 3)]
    walk = _Walk({}, rounds=0, pairs_=0)
    walk.settle((120, 120))
    assert walk.log == [('train', 1)]
