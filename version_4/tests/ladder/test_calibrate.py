"""
Calibration (DESIGN.md §11.3).

The calibration run itself is slow — a few hundred replications of a sized series — so what lives
here is its machinery plus one small end-to-end run. The recorded full-size result is in §11.3;
these tests exist so the harness that produced it cannot rot unnoticed.
"""
import numpy as np
import pytest

from version_4.src.ladder.bots import random_policy
from version_4.src.ladder.calibrate import (BAND, THRESHOLDS, Calibration, Row, _band, _renamed,
                                            self_play)

RANDOM = random_policy()


def row(observed, expected=0.05, replications=200):
    low, high = _band(expected, replications)
    return Row(1 - expected, expected, observed, low, high)


# --- the band ------------------------------------------------------------------------------------

def test_the_band_tightens_as_replications_grow():
    """
    A fixed tolerance would fail good runs or pass bad ones depending only on how many were done.
    """
    narrow = _band(0.05, 4000)
    wide = _band(0.05, 100)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_the_band_brackets_what_it_expects():
    low, high = _band(0.05, 200)
    assert low <= 0.05 <= high


def test_a_verdict_names_the_direction_it_failed_in():
    """
    The two failures are not interchangeable.

    Crossing too often means the ladder invents differences; too rarely means §11.3's pair counts
    are all underestimates. A bare pass/fail would hide which.
    """
    assert row(0.05).verdict == 'in band'
    assert row(0.40).verdict == 'anti-conservative'
    assert row(0.00).verdict == 'conservative'
    assert row(0.05).in_band and not row(0.40).in_band


def test_a_calibration_passes_only_when_every_row_does():
    def build(observed):
        return Calibration('probe', 200, 50, 0.5, np.full(200, 0.5),
                           tuple(row(o, 1 - t) for o, t in zip(observed, THRESHOLDS)))

    assert build([0.10, 0.05, 0.025]).passed
    assert not build([0.10, 0.05, 0.400]).passed


def test_the_thresholds_are_the_ones_results_get_read_against():
    assert THRESHOLDS == (0.90, 0.95, 0.975)
    assert BAND == 0.95


# --- the null ------------------------------------------------------------------------------------

def test_a_policy_is_renamed_so_it_can_face_itself():
    """A series whose two sides share a name has a zero rating gap by construction."""
    other = _renamed(RANDOM)
    assert other.name != RANDOM.name
    assert other.rate_lays is RANDOM.rate_lays


def test_self_play_centres_on_a_half():
    """
    The null has no favourite, so neither side may be.

    A pairing that shared one random stream, or reshuffled between halves, would still order a
    field correctly while failing exactly here.
    """
    outcome = self_play(RANDOM, replications=30, pairs=12, seed=4)
    assert outcome.mean == pytest.approx(0.5, abs=0.2)
    assert len(outcome.los) == 30
    assert np.all((outcome.los >= 0) & (outcome.los <= 1))


def test_self_play_splits_far_more_than_a_general_matchup():
    """
    Identical cards and swapped seats mean a policy facing itself usually takes one of each.

    Measured at 58%-82% against the 50% §11.3's worked table assumes — which makes runs *cheaper*
    than the design estimated, since the rate enters the pair count only through `(1 - d)`.
    """
    assert self_play(RANDOM, replications=20, pairs=16, seed=2).split_rate > 0.45


def test_a_calibration_reports_both_estimators():
    """
    Pooled is what the ladder publishes; pairwise is what §11.3 sizes with. Both must be checked.
    """
    for pooled in (True, False):
        outcome = self_play(RANDOM, replications=12, pairs=10, seed=6, pooled=pooled)
        assert ('pooled' if pooled else 'pairwise') in outcome.label
        assert len(outcome.rows) == len(THRESHOLDS)


def test_the_table_renders_every_row():
    text = self_play(RANDOM, replications=12, pairs=10, seed=6).table()
    assert 'threshold' in text and 'mean LOS' in text
    assert sum(line.strip().startswith('0.9') for line in text.splitlines()) == len(THRESHOLDS)


@pytest.mark.slow
def test_the_full_calibration_stays_in_band():
    """
    §18.2's acceptance criterion for M3, at the size §11.3's formula predicts.

    Recorded in §11.3: 200 runs of 49 pairs, every threshold in band for both estimators.
    """
    assert self_play(RANDOM, replications=200, pairs=49, seed=1).passed
