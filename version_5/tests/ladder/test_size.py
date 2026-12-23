"""
§9.5's sizing, checked against the table the design document states.

The formula is the cheap part. What this file holds is the two things version_4 got wrong with it:
sizing for the run whose *expectation* just reaches the threshold, and believing the arithmetic at a
split rate where it asks for two dozen pairs.
"""
import math

import pytest

from version_5.src.ladder import size as sizing


@pytest.mark.parametrize('split, edge, pairs, decisive', [
    (0.30, 0.02, 4735, 3314),
    (0.50, 0.02, 3382, 1691),
    (0.50, 0.01, 13528, 6764),
    (0.70, 0.01, 8117, 2435),
])
def test_it_reproduces_the_table_in_the_design_document(split, edge, pairs, decisive):
    """
    §9.5's four rows, to the pair.

    Pinned rather than recomputed because the table is quoted in §1.2 and §2.2 as well, and a
    formula that drifts from its own published numbers makes those quotes wrong somewhere nobody is
    looking.
    """
    got = sizing.pairs_for(edge, split, floor=0)
    assert (got.pairs, got.decisive) == (pairs, decisive)


def test_a_higher_split_rate_needs_fewer_pairs_not_more():
    """
    The direction is the opposite of the intuition the phrase "only decisive pairs carry
    information" suggests, and it is worth pinning because of that.

    A pair scores in `{0, 0.5, 1}`, so its variance at a win rate `p` is `p (1 - p) - d / 4`: a
    split contributes *nothing* to the spread, being exactly the mean when the matchup is even. So
    splits make the estimate of the mean tighter, and the budget scales with `1 - d` rather than
    with `1 / (1 - d)`. The decisive count then falls as `(1 - d) ** 2`, which is why the floor in
    the next test is on decisive pairs and not on played ones.
    """
    low = sizing.pairs_for(0.02, 0.0, floor=0)
    high = sizing.pairs_for(0.02, 0.75, floor=0)
    assert high.pairs == pytest.approx(low.pairs * 0.25, rel=0.01)
    assert high.decisive == pytest.approx(low.decisive * 0.0625, rel=0.02)


def test_power_costs_about_two_and_a_third_times_the_pairs():
    """
    §9.5: sizing for the expectation clears the threshold about half the time.

    The multiplier is `((z_alpha + z_beta) / z_alpha) ** 2` and is stated in the design document as
    "about 2.3x", which is the number a schedule was built on.
    """
    plain = sizing.pairs_for(0.02, 0.5, floor=0).pairs
    powered = sizing.pairs_for(0.02, 0.5, power=0.8, floor=0).pairs
    assert powered / plain == pytest.approx(2.29, abs=0.02)


def test_the_floor_is_on_decisive_pairs_and_binds_where_version_4_was_bitten():
    """
    At an 82% split rate the arithmetic asks for about twenty decisive pairs and means it.

    Twenty decisive pairs is a coin-flip story rather than a measurement, so the floor is what the
    caller actually gets -- and it is a floor on the *decisive* count, so at a high split rate it
    buys a great many played pairs to reach it.
    """
    bare = sizing.pairs_for(0.05, 0.82, floor=0)
    assert bare.decisive < 50 and not bare.floored

    got = sizing.pairs_for(0.05, 0.82)
    assert got.floored
    assert got.decisive == pytest.approx(sizing.FLOOR, abs=1)
    assert got.pairs > 5 * bare.pairs, 'the floor is reached by playing more, not by wishing'


def test_an_edge_of_zero_is_refused_rather_than_answered():
    """"How many pairs to detect no difference" has no answer, and a large number would read as one."""
    with pytest.raises(ValueError, match='edge'):
        sizing.pairs_for(0.0, 0.5)
    with pytest.raises(ValueError, match='split'):
        sizing.pairs_for(0.02, 1.0)


def test_resolvable_inverts_pairs_for():
    """For a budget that is fixed rather than a claim that is."""
    want = sizing.pairs_for(0.02, 0.5, floor=0)
    assert sizing.resolvable(want.pairs, 0.5) == pytest.approx(0.02, rel=1e-3)


def test_a_flat_allocation_is_what_this_exists_to_avoid():
    """
    §9.5: version_4 ran 200 pairs on every matchup in a field whose gaps differed by three orders
    of magnitude, when the formula wanted 22 for one of them.

    Scaled to fit rather than truncated, so a budget that cannot meet the need resolves less
    everywhere instead of abandoning some matchups silently.
    """
    matchups = {'wide': (0.40, 0.10), 'narrow': (0.01, 0.60)}
    got = sizing.allocate(matchups, budget=10_000, power=0.0, floor=0)
    assert got['narrow'] > 50 * got['wide']
    assert sum(got.values()) <= 10_000
    assert all(one >= 1 for one in got.values()), 'no matchup is silently dropped'
