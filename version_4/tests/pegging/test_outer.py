"""
`peg_ev` out of the solved head, and the loop it closes (§18.5 V5, V6).

`discard/solve.py` has taken a `peg_ev` argument since §6.3 and has never been given one — it
defaults to zeros, which prices every keep as though it pegs like any other. These are the tests for
the value that fills it and the loop that carries it round.

The cheap checks are internal consistency: the chance-weighted mean of `peg_ev` **is** the root
value, by construction, and the dealer's column is the pone's negated. The expensive one is that the
loop runs at all, which is marked `slow` because a round is a discard solve and a hundred
regret-matching passes.
"""
import numpy as np
import pytest

from version_4.src.pegging import head, serving, tail
from version_4.src.score_histogram import by_keep

MODELS = 'version_4/resources/models/'


@pytest.fixture(scope='module')
def solved():
    weights = head.joint(head.served_keeps())
    nodes, root = head.build(weights)
    values, layout = tail.load()
    blocks = head.leaves(nodes, layout, values)
    table = serving.load(MODELS + 'peg_table.npz')
    return nodes, root, blocks, head.trained(nodes, table), weights


def test_peg_ev_has_the_shape_the_discard_solver_takes(solved):
    """It has to drop into `DiscardSolver.solve` unchanged, so it matches `by_keep.peg_ev` exactly."""
    nodes, root, blocks, frozen, weights = solved
    got = head.peg_ev(nodes, root, blocks, frozen, weights)
    sampled = by_keep.load(MODELS + 'by_keep.npz').peg_ev()
    assert got.shape == sampled.shape
    assert got.dtype == sampled.dtype


def test_the_weighted_mean_is_the_root_value(solved):
    """
    The identity that makes this a reduction rather than a second calculation: averaging the pone's
    column over the deal must give back the number the tree already scored.
    """
    nodes, root, blocks, frozen, weights = solved
    got = head.peg_ev(nodes, root, blocks, frozen, weights)
    live = weights.sum(axis=1)
    share = live / live.sum()
    assert float((got[:, head.PONE] * share).sum()) == pytest.approx(
        head.value(nodes, root, blocks, frozen), abs=1e-4)


def test_the_dealer_column_is_the_pone_column_negated(solved):
    """
    Every value in the tree is a differential *to the pone*, so the dealer's own side is its
    negation. Getting this backwards is the same mistake as the regret sign and just as quiet.
    """
    nodes, root, blocks, frozen, weights = solved
    got = head.peg_ev(nodes, root, blocks, frozen, weights)
    rows = weights.sum(axis=1)
    cols = weights.sum(axis=0)
    pone = float((got[:, head.PONE] * rows / rows.sum()).sum())
    dealer = float((got[:, head.DEALER] * cols / cols.sum()).sum())
    assert dealer == pytest.approx(-pone, abs=1e-3)


def test_it_measures_the_same_thing_the_sampler_does(solved):
    """
    `by_keep.peg_ev` estimates this from played hands. The two differ in level — one is exact over
    the head's keep joint, the other is sampled over whole hands — but a keep that pegs well in one
    has to peg well in the other, or they are not the same quantity.
    """
    nodes, root, blocks, frozen, weights = solved
    got = head.peg_ev(nodes, root, blocks, frozen, weights)
    sampled = by_keep.load(MODELS + 'by_keep.npz').peg_ev()
    for slot, mass in ((head.PONE, weights.sum(axis=1)), (head.DEALER, weights.sum(axis=0))):
        live = mass > 0
        assert np.corrcoef(got[live, slot], sampled[live, slot])[0, 1] > 0.95


def test_a_keep_that_cannot_be_dealt_is_left_at_zero(solved):
    """No mass, no opinion — a divide by the deal's weight has to survive a weight of nothing."""
    nodes, root, blocks, frozen, weights = solved
    got = head.peg_ev(nodes, root, blocks, frozen, weights)
    assert np.isfinite(got).all()
    dead = weights.sum(axis=1) == 0
    if dead.any():
        assert (got[dead, head.PONE] == 0.0).all()


def test_the_round_summary_reports_both_units():
    """A round carries `δ_discard` and the window gap together; §4.5's rows are not interchangeable."""
    from version_4.src import outer

    got = outer.Round(index=0, discard_gap=0.005, frozen_window=0.359, solved_window=0.03,
                      value=-1.17, moved=0.02, seconds=90.0)
    text = str(got)
    assert 'delta_discard' in text and '0.359' in text and '0.03' in text


def test_the_trail_records_why_it_stopped():
    """A loop with no stopping rule never fires; v3's outer loop stalled rather than converged."""
    from version_4.src import outer

    trail = outer.Trail()
    assert not trail.settled
    trail.stopped = 'peg_ev moved 0.00012, under 0.001'
    assert trail.settled


@pytest.mark.slow
def test_one_round_of_the_loop_runs_end_to_end():
    """
    The whole point of V6, at the smallest budget that still exercises every stage.

    Retraining is left off: it costs episodes and forces the tail table to be rebuilt, and what this
    checks is that the discard and the opening are wired to each other at all.
    """
    from version_4.src import outer

    trail = outer.run(rounds=1, iterations=4, discard_iterations=2, verbose=False)
    assert len(trail.rounds) == 1
    got = trail.rounds[0]
    assert got.frozen_window > 0.0
    assert got.solved_window >= 0.0
    assert got.moved > 0.0, 'peg_ev did not move from zeros, so nothing was wired'
