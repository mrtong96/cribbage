"""
How often a policy's own play reaches a band (M14, §4.3q).

The measured values live in DESIGN.md. What is pinned here is the **reading**, because every
figure the tool reports is a different reduction of one array of boards and three of them are easy
to write as each other: entry counts a game once however long it stays in the band, visits counts
every boundary, and the endgame share is keyed to the leader rather than to the sum.

The symmetry test is the one that would catch a real defect. A record stores its board in the
hand's own pone/dealer order, which alternates with the deal, so any figure that is not symmetric
in the two scores would be reading a seat into a quantity that has none.
"""
import numpy as np
import pytest

from version_6.src.rules.size import STANDARD as S
from version_6.tools import occupancy


def _sample():
    """Two games, hand-built so every count below can be read off by eye."""
    boards = np.array([
        [0, 0], [10, 12], [100, 110], [118, 119],     # one game, four boundaries
        [0, 0], [60, 61],                             # a second, which never gets deep
    ], dtype=np.int64)
    return boards, np.array([4, 2], dtype=np.int64)


def test_entry_counts_a_game_once_and_visits_counts_its_boundaries():
    """The two figures differ exactly where a game stays in the band for more than one hand."""
    got = occupancy._reading(*_sample())
    #: `(100, 110)` sums to 210 and `(118, 119)` to 237, so one game of two is in a band at 210
    #: across two boundaries while the other never arrives
    assert got['entry-210'] == 0.5
    assert got['visits-210'] == 1.0
    #: at 231 only the deeper boundary qualifies, and entry is unchanged because it is one game
    assert got['entry-231'] == 0.5
    assert got['visits-231'] == 0.5


def test_entry_reads_the_last_boundary_because_a_score_never_decreases():
    """A game's deepest board is its final one, which is what makes entry a single comparison."""
    boards, lengths = _sample()
    sums = boards.sum(axis=1)
    at = np.concatenate(([0], np.cumsum(lengths)))
    for lo, hi in zip(at[:-1], at[1:]):
        assert sums[hi - 1] == sums[lo:hi].max()


def test_every_figure_is_symmetric_in_the_two_seats():
    """Exchanging the scores is not a different position, and no figure may notice."""
    boards, lengths = _sample()
    assert occupancy._reading(boards, lengths) == occupancy._reading(boards[:, ::-1], lengths)


def test_the_endgame_share_is_keyed_to_the_leader_and_not_to_the_sum():
    """`rem <= 12` is points before somebody wins, which is an L and not a diagonal."""
    #: sums to 120, so no band below 120 tells these apart -- but one is 12 from a win
    boards = np.array([[60, 60], [109, 11]], dtype=np.int64)
    got = occupancy._reading(boards, np.array([2], dtype=np.int64))
    assert got['endgame_share'] == 0.5
    assert S.target - boards[1].max() == occupancy.REMAINING


def test_the_corner_is_counted_only_at_the_board_itself():
    """`(120, 120)` and nothing adjacent to it, since 239 and 240 are different bands."""
    boards = np.array([[120, 120], [119, 120], [120, 119]], dtype=np.int64)
    got = occupancy._reading(boards, np.array([3], dtype=np.int64))
    assert got['corner_games'] == 1
    assert got['visits-239'] == 3.0


def test_shards_tile_the_pairs_they_are_given():
    """Every pair is played once: the shard bounds are a partition and not a sample."""
    for many, parts in ((20_000, 4), (7, 4), (3, 5)):
        cuts = occupancy._split(many, parts)
        assert cuts[0][0] == 0 and cuts[-1][1] == many
        assert all(one[1] == nxt[0] for one, nxt in zip(cuts, cuts[1:]))
        assert sum(hi - lo for lo, hi in cuts) == many


def test_a_win_rate_gain_converts_at_the_rating_scale_s_derivative():
    """0.00025 of win rate is the 0.17 points §4.3q reports for the corner, not 0.0017 or 17."""
    assert occupancy._elo(0.000235) == pytest.approx(0.163, abs=0.005)
    #: the scale is linear here and symmetric, which is what makes a bound multiply
    assert occupancy._elo(0.002) == pytest.approx(2 * occupancy._elo(0.001))
