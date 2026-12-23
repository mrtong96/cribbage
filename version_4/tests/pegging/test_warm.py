"""
Warm-starting one score's solve from another (§18.6 W1, W2).

Two kinds of check. The **accumulation** has to be exact and has to fail loudly if it ever stops
being single-valued, because the whole surrogate rests on a node key determining the running score
and a silent break there would value every leaf at the wrong board. The **grid** has to resolve the
target correctly at the edges, where `W` is 0 or 1 rather than a lookup, since that is precisely the
region §18.6 spends its budget in.

`distance` is checked for the property the donor rule needs rather than for a value: that it orders
donors the way the board does.
"""
import numpy as np
import pytest

from version_4.src.pegging import warm
from version_4.src.rules.hand import TARGET


class Fake:
    """A head node with only what `warm` reads."""

    def __init__(self, turn=0, acts=(), kids=(), points=(), leaf=None, shape=(1, 1),
                 last=-1, award=0.0, pass_to=-1, reset_to=-1):
        self.turn, self.acts, self.kids, self.points = turn, list(acts), list(kids), list(points)
        self.leaf, self.shape, self.last, self.award = leaf, shape, last, award
        self.pass_to, self.reset_to = pass_to, reset_to
        self.chance = np.ones(shape) / (shape[0] * shape[1])


def line(points, turns):
    """A single path of `len(points)` lays, so the accumulation is arithmetic."""
    nodes = []
    for step, (scored, turn) in enumerate(zip(points, turns)):
        nodes.append(Fake(turn=turn, acts=[0], kids=[step + 1], points=[scored]))
    nodes.append(Fake(leaf=0, shape=(2, 3)))
    return nodes


# --------------------------------------------------------------------------- accumulation

def test_the_accumulation_follows_whose_turn_it_was():
    """Points go to the seat that laid, which is the one thing a differential never had to know."""
    nodes = line([2, 3, 1], [warm.head.PONE, warm.head.DEALER, warm.head.PONE])
    got = warm.accumulated(nodes, 0)
    assert got[0].tolist() == [0, 0]
    assert got[1].tolist() == [2, 0]
    assert got[2].tolist() == [2, 3]
    assert got[3].tolist() == [3, 3]


def test_a_node_reachable_at_two_accumulations_raises():
    """
    Measured on the real tree as zero, and the surrogate is only sound while it stays zero. A change
    upstream that broke it would otherwise value leaves at a board no line ever reached.
    """
    join = Fake(leaf=0, shape=(1, 1))
    root = Fake(turn=warm.head.PONE, acts=[0, 1], kids=[1, 2], points=[2, 5])
    nodes = [root, Fake(turn=warm.head.PONE, acts=[0], kids=[3], points=[0]),
             Fake(turn=warm.head.PONE, acts=[0], kids=[3], points=[0]), join]
    with pytest.raises(ValueError, match='running score'):
        warm.accumulated(nodes, 0)


def test_the_go_point_goes_to_whoever_laid_last():
    """A reset awards the go, and which seat banks it is what the `W` grid is indexed by."""
    root = Fake(turn=warm.head.DEALER, acts=[], kids=[], points=[],
                last=warm.head.DEALER, award=1.0, reset_to=1)
    nodes = [root, Fake(leaf=0, shape=(1, 1))]
    assert warm.accumulated(nodes, 0)[1].tolist() == [0, 1]


# --------------------------------------------------------------------------- the grid

def test_the_grid_reads_the_win_table_away_from_the_target():
    win = np.random.default_rng(0).random((121, 121, 2))
    got = warm.grid(win, 40, 50)
    assert got[3, 7] == pytest.approx(win[43, 57, warm.NEXT])


def test_crossing_the_target_is_a_certainty_not_a_lookup():
    """`W` is 1 or 0 there, and reading the table instead would clamp at the last live row."""
    win = np.full((121, 121, 2), 0.5)
    got = warm.grid(win, 118, 118)
    assert got[3, 0] == 1.0, 'the pone reached the target'
    assert got[0, 3] == 0.0, 'the dealer reached the target'
    assert got[1, 1] == 0.5, 'neither did'


def test_both_crossing_is_resolved_to_the_pone():
    """The pone shows first (§3.4), so it is the better guess when the surrogate cannot know."""
    win = np.full((121, 121, 2), 0.5)
    assert warm.grid(win, 120, 120)[TARGET - 120, TARGET - 120] == 1.0


# --------------------------------------------------------------------------- weights, distance

def test_the_weights_are_a_distribution():
    nodes = line([1, 1], [warm.head.PONE, warm.head.DEALER])
    accum = warm.accumulated(nodes, 0)
    pairs = warm.pairs(nodes, accum, {0: np.zeros((2, 3))})
    got = warm.weights(nodes, pairs)
    assert got.shape == (warm.CAP + 1, warm.CAP + 1)
    assert got.sum() == pytest.approx(1.0)
    assert (got >= 0).all()


def test_distance_is_zero_to_itself_and_grows_with_the_board():
    """
    Not the value, which is arbitrary, but the ordering the donor rule needs: a score further away
    in the values a solve would see has to measure further.
    """
    win = np.linspace(0, 1, 121)[:, None, None] * np.ones((121, 121, 2))
    w = np.zeros((warm.CAP + 1, warm.CAP + 1))
    w[0:4, 0:4] = 1 / 16
    assert warm.distance(w, win, (60, 60), (60, 60)) == 0.0
    near = warm.distance(w, win, (60, 60), (61, 60))
    far = warm.distance(w, win, (60, 60), (70, 60))
    assert 0 < near < far


# --------------------------------------------------------------------------- the donor rule

def test_donors_are_only_offered_when_they_are_solved():
    """The sweep reads a donor's regrets, so offering an unsolved one is a crash or worse."""
    assert warm.donors(110, 110, solved=set()) == []
    got = warm.donors(110, 110, solved={(111, 110), (110, 111)})
    assert set(got) == {(111, 110), (110, 111)}


def test_donors_stay_on_the_board_and_exclude_the_target():
    got = warm.donors(120, 0, solved={(a, b) for a in range(121) for b in range(121)})
    assert all(0 <= a < 121 and 0 <= b < 121 for a, b in got)
    assert (120, 0) not in got


def test_choose_refuses_a_donor_past_the_threshold():
    """`theta` is the point of W2; a rule that always warm-starts is the thing being tested."""
    win = np.linspace(0, 1, 121)[:, None, None] * np.ones((121, 121, 2))
    w = np.zeros((warm.CAP + 1, warm.CAP + 1))
    w[0:4, 0:4] = 1 / 16
    solved = {(111, 110)}
    donor, gap = warm.choose(110, 110, solved, w, win, theta=1.0)
    assert donor == (111, 110)
    tight, same = warm.choose(110, 110, solved, w, win, theta=gap / 2)
    assert tight is None and same == pytest.approx(gap)


def test_reached_finds_the_first_checkpoint_under_a_level():
    rows = [(5, 0.04, 0.0, 1.0), (10, 0.02, 0.0, 2.0), (25, 0.008, 0.0, 3.0)]
    assert warm.reached(rows, 0.01) == 25
    assert warm.reached(rows, 0.05) == 5
    assert warm.reached(rows, 0.001) is None
