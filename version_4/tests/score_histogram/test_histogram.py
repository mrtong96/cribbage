"""
The transition kernel `K` (DESIGN.md §7.1.1, §7.3.2).

`K` is what §8's whole sweep reads, so its invariants are load-bearing: a histogram that does not
sum to one silently rescales every `W`, and one without its origin is indistinguishable from a
stale one describing a policy that no longer exists.

The joint-versus-marginals question gets a *measurement* here rather than an assertion. §7.1.1 used
to claim the two seats were strongly negatively correlated and that marginals would change the
answer badly; both turned out false, and `independent_copy` exists so the real size of the
difference is checked rather than argued.
"""
from collections import Counter

import numpy as np
import pytest

from version_4.src.rules.build import rules_build
from version_4.src.score_histogram.histogram import (Origin, ScoreHistogram, TOLERANCE, expected,
                                                     from_counts, independent_copy)


def sample(**cells):
    """`{'p,d': count}` -> a histogram."""
    counts = Counter({tuple(int(v) for v in key.split(',')): count
                      for key, count in cells.items()})
    return from_counts(counts, Origin('probe', sum(counts.values()), 0))


# --- the invariants section 18.2 names ---------------------------------------------------------

def test_a_histogram_sums_to_one():
    histogram = sample(**{'2,10': 3, '8,4': 5, '0,24': 2})
    assert histogram.probability.sum() == pytest.approx(1.0)


def test_probabilities_that_do_not_sum_to_one_are_refused():
    """A rescaled `K` would rescale every `W` the sweep produces, without erroring anywhere."""
    with pytest.raises(ValueError, match='sum'):
        ScoreHistogram(np.array([0]), np.array([0]), np.array([0.5]), Origin('x', 1, 0))


def test_a_negative_probability_is_refused():
    with pytest.raises(ValueError, match='negative'):
        ScoreHistogram(np.array([0, 1]), np.array([0, 1]), np.array([1.5, -0.5]),
                       Origin('x', 1, 0))


def test_misaligned_arrays_are_refused():
    with pytest.raises(ValueError, match='align'):
        ScoreHistogram(np.array([0, 1]), np.array([0]), np.array([1.0]), Origin('x', 1, 0))


def test_an_empty_histogram_is_refused():
    with pytest.raises(ValueError, match='at least one'):
        from_counts(Counter(), Origin('x', 0, 0))


# --- provenance (section 7.3.2) -------------------------------------------------------------------

def test_the_origin_carries_the_policy_and_the_count():
    """
    Without them "a stale kernel is structurally identical to a fresh one" — same shape, same
    invariants, describing a strategy that no longer exists.
    """
    histogram = sample(**{'1,1': 1})
    assert histogram.origin.policy == 'probe'
    assert histogram.origin.samples == 1
    assert 'probe' in repr(histogram.origin)


def test_the_rules_build_travels_with_it():
    """§3.7's drift makes figures incomparable rather than dated, so the build is part of the data."""
    assert sample(**{'1,1': 1}).origin.build == rules_build()


def test_the_origin_is_required_not_optional():
    """§7.2: provenance is part of the data, so it cannot be omitted."""
    with pytest.raises(TypeError):
        ScoreHistogram(np.array([0]), np.array([0]), np.array([1.0]))


# --- shape and support ------------------------------------------------------------------------------

def test_the_support_is_what_actually_occurred():
    histogram = sample(**{'2,10': 3, '8,4': 5, '0,24': 2})
    assert histogram.support == 3
    assert histogram.span == (8, 24)


def test_it_is_sparse_rather_than_dense():
    """The dense grid a span implies is mostly empty, which is why the arrays are parallel."""
    histogram = sample(**{'0,0': 1, '40,55': 1})
    assert histogram.density < 0.01
    assert histogram.dense().shape == (41, 56)


def test_the_dense_form_agrees_with_the_sparse_one():
    histogram = sample(**{'2,10': 3, '8,4': 5})
    grid = histogram.dense()
    assert grid[2, 10] == pytest.approx(histogram.probability_of(2, 10))
    assert grid.sum() == pytest.approx(1.0)


# --- the joint, measured rather than asserted --------------------------------------------------------

def test_the_marginals_are_distributions():
    histogram = sample(**{'2,10': 3, '8,4': 5, '2,4': 2})
    assert sum(histogram.marginal(True).values()) == pytest.approx(1.0)
    assert sum(histogram.marginal(False).values()) == pytest.approx(1.0)


def test_an_independent_copy_keeps_the_means_and_drops_the_dependence():
    """
    What makes the marginal trap quiet: the result is a valid distribution with *exactly* the same
    means, differing only in the dependence. Nothing about its shape looks wrong.
    """
    histogram = sample(**{'2,10': 3, '8,4': 5, '0,24': 2})
    copy = independent_copy(histogram)
    assert copy.means == pytest.approx(histogram.means, abs=1e-6)
    assert abs(copy.correlation) < 1e-6
    assert abs(histogram.correlation) > 0.5


def test_correlation_is_zero_when_one_seat_never_varies():
    assert sample(**{'0,3': 1, '0,7': 1}).correlation == 0.0


# --- the sweep's inner loop ---------------------------------------------------------------------------

def test_expected_is_the_weighted_sum_the_sweep_performs():
    """§8's backward induction is this and nothing else, which is what keeps it policy-free."""
    histogram = sample(**{'1,2': 1, '3,4': 3})
    table = np.arange(50).reshape(5, 10).astype(float)
    assert expected(histogram, table) == pytest.approx(0.25 * table[1, 2] + 0.75 * table[3, 4])


def test_expected_against_a_constant_table_is_that_constant():
    """A distribution summing to one, checked through the path the sweep actually uses."""
    histogram = sample(**{'2,10': 3, '8,4': 5, '0,24': 2})
    assert expected(histogram, np.full((41, 41), 7.0)) == pytest.approx(7.0, abs=TOLERANCE)
