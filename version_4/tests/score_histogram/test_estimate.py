"""
Estimating `K` (DESIGN.md §7.1.3, §7.3.2).

The estimator is thin — it wires the compiled generator to the histogram — so what is worth testing
is the wiring and the two claims made about the result: that the origin identifies it, and that the
coverage figures say how far into the tail a run actually reached.

§7.1.3's whole difficulty is that the tail converges last while mattering most, so a run reporting
only its sample count has not said the useful thing. `Coverage` exists to say it, and `stability`
exists to put a number on the sampling error rather than assert it is small.
"""
import numpy as np
import pytest

from version_4.src.score_histogram.estimate import (Coverage, PLAY_TEMPERATURE, estimate,
                                                    machinery, stability)
from version_4.src.score_histogram.histogram import ScoreHistogram

pytestmark = pytest.mark.slow


@pytest.fixture(scope='module')
def parts():
    """The tables are large and slow to load; every test here shares one set."""
    return machinery()


# --- what comes back ------------------------------------------------------------------------------

def test_it_returns_a_histogram_and_its_coverage(parts):
    histogram, coverage = estimate(200_000, parts=parts, verbose=False)
    assert isinstance(histogram, ScoreHistogram)
    assert isinstance(coverage, Coverage)
    assert histogram.probability.sum() == pytest.approx(1.0)


def test_the_origin_names_the_policy_and_the_count(parts):
    """§7.3.2: without them a stale kernel is structurally identical to a fresh one."""
    histogram, _ = estimate(50_000, policy='probe', seed=3, parts=parts, verbose=False)
    assert histogram.origin.policy == 'probe'
    assert histogram.origin.samples == 50_000
    assert histogram.origin.seed == 3


def test_coverage_reports_how_far_into_the_tail_it_reached(parts):
    """A sample count alone says nothing about the part of `K` that decides games."""
    _, coverage = estimate(200_000, parts=parts, verbose=False)
    assert coverage.samples == 200_000
    assert coverage.support > 500
    assert 0 < coverage.rarest <= 1 / 200_000 * 1.001
    assert coverage.per_second > 0
    assert 'outcomes' in str(coverage)


def test_more_hands_reach_further(parts):
    """The support grows into the tail with the budget; that is the whole shape of the problem."""
    _, small = estimate(100_000, parts=parts, seed=1, verbose=False)
    _, large = estimate(2_000_000, parts=parts, seed=1, verbose=False)
    assert large.support > small.support
    assert large.rarest < small.rarest


# --- the hands themselves ----------------------------------------------------------------------------

def test_the_outcome_stays_inside_the_ceilings(parts):
    """§8.2.1 measured 49 for the pone and 77 for the dealer, exhaustively."""
    histogram, _ = estimate(500_000, parts=parts, verbose=False)
    high_pone, high_dealer = histogram.span
    assert high_pone <= 49 and high_dealer <= 77


def test_the_dealer_scores_more_on_average(parts):
    """The crib and heels both go to the dealer, so the gap is large and the sign is not subtle."""
    histogram, _ = estimate(500_000, parts=parts, verbose=False)
    pone, dealer = histogram.means
    assert dealer > pone + 4.0


def test_the_seats_are_barely_correlated(parts):
    """
    §7.1.1, corrected as measured: the totals are *weakly positive*, not strongly negative. A run
    reporting a large negative correlation would mean the seats had been crossed somewhere.
    """
    histogram, _ = estimate(1_000_000, parts=parts, verbose=False)
    assert -0.05 < histogram.correlation < 0.20


def test_a_seed_reproduces_a_run(parts):
    """§7.3.4: re-derivable, which for a sampled artifact means the seed has to be enough."""
    first, _ = estimate(100_000, seed=11, parts=parts, verbose=False)
    second, _ = estimate(100_000, seed=11, parts=parts, verbose=False)
    assert np.array_equal(first.pone, second.pone)
    assert np.array_equal(first.probability, second.probability)


def test_different_seeds_give_different_runs(parts):
    first, _ = estimate(100_000, seed=1, parts=parts, verbose=False)
    second, _ = estimate(100_000, seed=2, parts=parts, verbose=False)
    assert not np.array_equal(first.probability, second.probability)


# --- sampling error ------------------------------------------------------------------------------------

def test_stability_shrinks_with_the_budget(parts):
    """
    §4.6 says this error propagates into `W` amplified by the hands between `S` and the terminal,
    so it is measured rather than assumed. At 10M hands it came out at 0.0043.
    """
    coarse = stability(50_000, parts=parts)
    fine = stability(1_000_000, parts=parts)
    assert fine < coarse
    assert fine < 0.05


def test_the_play_is_served_cold_by_default():
    """§9.3.1 measured the trained-as-served temperature 213 Elo behind greedy."""
    assert PLAY_TEMPERATURE < 1e-6
