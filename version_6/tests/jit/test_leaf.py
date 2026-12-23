"""
The order-aware leaf (M6, DESIGN.md §5.6, §6.4).

**Checked against the oracle, which states §5.3's order independently.** §4.5 rule 3 forbids the
oracle from importing the model and therefore requires it to restate what it checks, so
`oracle.exact.resolve_in_order` is a second statement of the order written out longhand. A reference
that shared an implementation with the thing it checks could not disagree with it.

The case that matters is the double crossing: both seats would reach the target, the totals come out
the same whichever way you sum them, and the winner does not.
"""
import numpy as np
import pytest

from version_6.src.jit import hand as order, leaf
from version_6.src.oracle import exact
from version_6.src.rules.size import MINI, STANDARD as S


def resolved(heels, pegs, shows, board, size=S):
    """One outcome through the leaf, as a dict shaped like the oracle's."""
    block = np.zeros((16, 3), dtype=np.int64)
    rows = np.zeros((1, order.OUT_SLOTS), dtype=np.int64)
    peg_rows = np.array([[seat, points, 0] for seat, points in pegs] or [[0, 0, 0]],
                        dtype=np.int64)
    leaf.resolve_many(np.array([int(heels)], dtype=np.int64), peg_rows, len(pegs),
                      np.array([shows], dtype=np.int64), board, size.target,
                      np.zeros((64, 3), dtype=np.int64), rows)
    return dict(pone=int(rows[0, order.FINAL_PONE]), dealer=int(rows[0, order.FINAL_DEALER]),
                winner=int(rows[0, order.WINNER]), stopped=int(rows[0, order.STOPPED]))


def test_the_leaf_agrees_with_the_oracle_on_random_hands():
    """Two independent statements of §5.3's order, over boards that mostly decide the hand."""
    rng = np.random.default_rng(0)
    for _ in range(4000):
        heels = bool(rng.integers(0, 2))
        pegs = [(int(rng.integers(0, 2)), int(rng.integers(0, 8)))
                for _ in range(int(rng.integers(0, 4)))]
        shows = [int(rng.integers(0, 30)) for _ in range(3)]
        board = (int(rng.integers(80, 121)), int(rng.integers(80, 121)))
        assert resolved(heels, pegs, shows, board) == \
            exact.resolve_in_order(heels, pegs, shows, board, S)


def test_the_double_crossing_both_ways():
    """
    Summing gives the pone 121 and the dealer 125. The order gives the pone the game.

    Shift the board and the same shows give it to the dealer, on the row after the pone's.
    """
    first = resolved(False, [], [8, 10, 6], (113, 109))
    assert first['winner'] == 0 and first['pone'] == 121 and first['dealer'] == 109
    second = resolved(False, [], [4, 10, 6], (113, 115))
    assert second['winner'] == 1 and second['dealer'] == 125 and second['pone'] == 117


def test_a_summing_leaf_would_get_the_double_crossing_wrong():
    """The totals are identical; only the order separates them."""
    got = resolved(False, [], [8, 10, 6], (113, 109))
    summed = (113 + 8, 109 + 10 + 6)
    assert summed == (121, 125), 'both past the target if everything is paid'
    assert (got['pone'], got['dealer']) != summed, 'and the order does not pay everything'


def test_the_objective_is_a_parameter_and_the_kernel_does_not_know_which():
    """§4.3: one kernel, both objectives, and no component that works only under an affine one."""
    rows = np.zeros((2, order.OUT_SLOTS), dtype=np.int64)
    rows[0] = (123, 115, 0, 2)
    rows[1] = (119, 125, 1, 3)
    weights = np.ones(2)
    assert leaf.compile_leaf(leaf.points)(rows, weights, 2) == pytest.approx(1.0)
    assert leaf.compile_leaf(leaf.winner_takes)(rows, weights, 2) == pytest.approx(0.5)


def test_the_differential_cannot_see_an_order_bug_and_the_win_objective_can():
    """
    Why §5.6's checks run under `W` and not only under points.

    Two outcomes with the same differential and different winners. An affine objective reports one
    number for both, which is precisely why an order defect can hide under it.
    """
    pone_wins = np.array([[121, 115, 0, 1]], dtype=np.int64)
    dealer_wins = np.array([[115, 121, 1, 1]], dtype=np.int64)
    weights = np.ones(1)
    points = leaf.compile_leaf(leaf.points)
    wins = leaf.compile_leaf(leaf.winner_takes)
    assert points(pone_wins, weights, 1) == -points(dealer_wins, weights, 1)
    assert wins(pone_wins, weights, 1) == 1.0 and wins(dealer_wins, weights, 1) == 0.0


def test_collapse_merges_identical_outcomes_and_sums_their_weight():
    rows = np.array([[10, 20, -1, 7], [10, 20, -1, 7], [11, 20, -1, 7]], dtype=np.int64)
    weights = np.array([1.0, 2.0, 4.0])
    merged = np.zeros_like(rows)
    kept = np.zeros(3)
    assert leaf.collapse(rows, weights, 3, merged, kept) == 2
    assert kept[0] == 3.0 and kept[1] == 4.0


def test_collapse_keeps_the_crossing_seat_in_the_key():
    """
    Two outcomes with the same totals and different winners are **not** one outcome.

    Merging on totals alone is §5.6's error wearing a different hat: it is exactly the information
    a summing leaf throws away, reintroduced at the storage layer.
    """
    rows = np.array([[121, 121, 0, 1], [121, 121, 1, 1]], dtype=np.int64)
    weights = np.array([1.0, 1.0])
    merged = np.zeros_like(rows)
    kept = np.zeros(2)
    assert leaf.collapse(rows, weights, 2, merged, kept) == 2, 'they must not merge'


def test_a_weighted_mean_respects_its_weights():
    rows = np.array([[10, 0, -1, 1], [0, 10, -1, 1]], dtype=np.int64)
    points = leaf.compile_leaf(leaf.points)
    assert points(rows, np.array([3.0, 1.0]), 2) == pytest.approx((3 * 10 + 1 * -10) / 4)


def test_nobody_crossing_pays_everything():
    got = resolved(True, [(0, 2)], [4, 6, 8], (0, 0))
    assert got['winner'] == -1
    assert got['pone'] == 2 + 4 and got['dealer'] == 2 + 6 + 8, 'heels, then the shows'


@pytest.mark.parametrize('size', [MINI, S])
def test_the_leaf_agrees_with_the_oracle_at_reduced_sizes(size):
    rng = np.random.default_rng(3)
    for _ in range(500):
        shows = [int(rng.integers(0, 12)) for _ in range(3)]
        board = (int(rng.integers(size.target - 20, size.target)),
                 int(rng.integers(size.target - 20, size.target)))
        pegs = [(int(rng.integers(0, 2)), int(rng.integers(0, 5)))]
        assert resolved(False, pegs, shows, board, size) == \
            exact.resolve_in_order(False, pegs, shows, board, size)
