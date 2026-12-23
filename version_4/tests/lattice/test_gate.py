"""
The shape of §6.2's gate (DESIGN.md §6.2, §8.1.3).

The measurement exists to answer one question — *where* could a win-rate objective pay — and it has
a strong prior to be checked against. Far from the target `W` is very nearly affine in points, so
the two objectives must rank the fifteen throws the same way and the objective gap there must be
**zero**. It is not merely small: an affine transform cannot move an argmax.

That prediction is what makes the measurement trustworthy near the target, where there is no prior
to check against. It also only holds for `objective_gap`, which ranks both sides with the same
tables. `win_gap` compares against stage 1's exact enumeration and so carries the estimator's own
error as well — the difference between them is that error, and it is the larger term everywhere
except the endgame.
"""
import numpy as np
import pytest

from version_4.src.discard.serving import SolvedDiscards
from version_4.src.discard.win_values import Pricer
from version_4.src.lattice import gate, sweep
from version_4.src.rules.seats import Seat
from version_4.src.score_histogram import by_keep, ordered

MODELS = 'version_4/resources/models/'


@pytest.fixture(scope='module')
def pricers():
    main = by_keep.load(MODELS + 'by_keep.npz')
    hold = by_keep.load(MODELS + 'by_keep_holdout.npz')
    race = ordered.load(MODELS + 'ordered_race.npz')
    solved = sweep.load(MODELS + 'sweep_w.npz')
    return Pricer(main, race, solved), Pricer(hold, race, solved), main


def test_the_points_ranking_uses_the_same_tables(pricers):
    """
    The control. `Pricer.points` must be a mean over the very distributions `values` integrates,
    or it is not holding the estimator fixed and the split it licenses is meaningless.
    """
    choose, _, table = pricers
    keeps = np.argsort(-table.seen[:, 1])[:15]
    throws = np.arange(15) % table.thrown.shape[0]
    points = choose.points(Seat.DEALER, keeps, throws)
    assert points.shape == (15,)
    assert np.isfinite(points).all()
    # a dealer keeps its own crib, so the same keeps are worth more from that seat
    assert points.mean() > choose.points(Seat.PONE, keeps, throws).mean()


@pytest.fixture(scope='module')
def shape(pricers):
    choose, score, table = pricers
    points = SolvedDiscards(peg_ev=table.peg_ev())
    return gate.measure(gate.sample_deals(60, seed=11), points, choose, score,
                        stride=30, verbose=False)


def test_the_objective_gap_vanishes_far_from_the_target(shape):
    """
    The prediction that validates the whole measurement: `W` is affine in points out here, and an
    affine transform cannot reorder the throws. Anything much above zero would mean the pricing is
    inventing a difference where none exists.
    """
    hero, villain, _ = np.meshgrid(np.arange(121), np.arange(121), np.arange(2), indexing='ij')
    far = shape.measured & ((121 - np.maximum(hero, villain)) > 40)
    assert far.sum() > 10
    assert shape.objective_gap[far].mean() < 0.001


def test_the_objective_gap_appears_near_the_target(shape):
    """And it must not vanish everywhere, or there is nothing for §6.2 to gate on."""
    hero, villain, _ = np.meshgrid(np.arange(121), np.arange(121), np.arange(2), indexing='ij')
    close = shape.measured & ((121 - np.maximum(hero, villain)) <= 12)
    assert close.sum() > 2
    assert shape.objective_gap[close].mean() > shape.objective_gap[~close & shape.measured].mean()


def test_the_points_gap_is_non_negative(shape):
    """
    Points given up to chase win rate, so a negative value would be an indexing error. Unlike
    `epsilon` this involves no cross-fitting, so it is exact rather than noisy.
    """
    assert shape.points_gap[shape.measured].min() > -1e-9


def test_the_optimizer_bias_is_measured_not_assumed(shape):
    """
    Choices are made on one sample and scored on another. If that changed the answer materially the
    shape would be noise; it is reported so the claim rests on a number.
    """
    assert abs(shape.optimizer_bias) < 0.001


def test_it_round_trips(shape, tmp_path):
    path = tmp_path / 'gate.npz'
    gate.save(shape, path)
    back = gate.load(path)
    assert np.array_equal(np.nan_to_num(back.objective_gap), np.nan_to_num(shape.objective_gap))
    assert back.deals == shape.deals and back.stride == shape.stride


def test_epsilon_is_never_negative(shape):
    """
    The property that makes it an optimality gap: a win-rate optimiser can always fall back on the
    points choice, so it cannot do worse. Only cross-fit noise can push it below zero — the choice
    is made on one sample and scored on another — and that residual has to stay far below the
    signal or the measurement is not resolving anything.
    """
    seen = shape.measured
    assert shape.epsilon[seen].min() > -1e-3
    assert shape.epsilon[seen].max() > 10 * abs(min(shape.epsilon[seen].min(), 0.0))


def test_versus_stage1_is_not_an_optimality_gap(shape):
    """
    Guards the distinction the naming exists for. `versus_stage1` compares two *different*
    estimators, so unlike `epsilon` it carries no non-negativity guarantee — and a reader who
    treated it as a gap would be subtracting a shared sampling bias from a real effect.
    """
    assert shape.versus_stage1.shape == shape.epsilon.shape
    assert not np.allclose(np.nan_to_num(shape.versus_stage1), np.nan_to_num(shape.epsilon))
