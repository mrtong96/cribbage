"""
Sizing a run before it is run (DESIGN.md §4.6, §9.5).

**Only decisive pairs carry information**, so the arithmetic is about them and the answer is given
in pairs played. Everything here is one formula read two ways -- how many pairs an edge needs, and
what edge a budget can resolve -- plus the two guards that exist because version_4 shipped without
them: sizing for the expectation, which then clears its own threshold about half the time, and
believing the formula at a high split rate, where it asks for a couple of dozen pairs.
"""
import math

import pytest

from version_6.src.ladder import size


def test_a_smaller_edge_costs_more_pairs_and_a_higher_split_rate_costs_fewer():
    """
    **The second direction is the surprising one, and it is why `FLOOR` exists.**

    "Splits carry no information" suggests that a matchup which splits more should cost more, and
    the formula says the opposite: for a fixed edge *in mean score*, splits lower the variance of
    that mean, so fewer pairs reach the same statistic. Both readings are true and they are
    different parametrisations -- for a fixed edge per *decisive* pair, splits do cost more --
    and the formula is stated in the first.

    What makes that dangerous rather than merely surprising is where it ends: at a high split
    rate it asks for a couple of dozen pairs and means it. The floor is the guard, which is why
    it is disabled here to see the arithmetic underneath.
    """
    assert size.pairs_for(0.02, 0.0).pairs > size.pairs_for(0.05, 0.0).pairs
    assert size.pairs_for(0.05, 0.8, floor=0).pairs < size.pairs_for(0.05, 0.0, floor=0).pairs
    assert size.pairs_for(0.05, 0.9, floor=0).decisive < 30, 'and it ends somewhere unbelievable'
    assert size.pairs_for(0.05, 0.9).floored, 'which is the floor is for'
    assert size.pairs_for(0.05, 0.0).games == 2 * size.pairs_for(0.05, 0.0).pairs


def test_halving_the_edge_costs_four_times_the_pairs():
    """
    The square law, which is what makes a small claim expensive and is worth knowing before a run
    rather than after one.
    """
    coarse = size.pairs_for(0.04, 0.0, floor=0).pairs
    fine = size.pairs_for(0.02, 0.0, floor=0).pairs
    assert fine == pytest.approx(4 * coarse, rel=0.01)


def test_asking_for_power_costs_about_two_and_a_third_times_as_much():
    """
    §9.5's first failure mode. Sizing for the expectation produces a run that reaches its
    threshold about half the time, which is not what anybody means by sizing a run -- and the
    price of fixing it is a number worth seeing before agreeing to it.
    """
    plain = size.pairs_for(0.03, 0.0, floor=0).pairs
    powered = size.pairs_for(0.03, 0.0, power=0.8, floor=0).pairs
    assert powered / plain == pytest.approx(2.3, abs=0.05)


def test_the_floor_is_on_decisive_pairs_and_says_when_it_fired():
    """
    §9.5's second failure mode, and why the floor cannot be silent.

    At a high split rate the formula asks for a couple of dozen pairs and means it, and twenty
    decisive pairs is a story rather than a measurement. Because the floor is on *decisive* pairs
    it buys a great many played ones -- and `floored` is how a reader knows the number in front of
    them is no longer driven by the edge they asked about.
    """
    got = size.pairs_for(0.1, 0.9)
    assert got.floored and got.decisive >= size.FLOOR
    assert got.pairs == math.ceil(size.FLOOR / (1.0 - 0.9))
    assert not size.pairs_for(0.005, 0.0).floored, 'a demanding edge needs no floor'
    assert 'floored' in repr(got)


def test_a_budget_resolves_the_edge_it_was_sized_for():
    """
    The two readings are one formula, so they have to meet: sizing for an edge and then asking
    what that budget resolves gives back an edge no larger than the one asked for.
    """
    for edge in (0.01, 0.03, 0.1):
        for split, power in ((0.0, 0.0), (0.5, 0.0), (0.5, 0.8)):
            pairs = size.pairs_for(edge, split, power, floor=0).pairs
            assert size.resolvable(pairs, split, power) <= edge + 1e-12
    assert size.resolvable(4000, 0.5) < size.resolvable(1000, 0.5), 'more pairs resolve less'


def test_a_claim_with_no_edge_and_a_budget_with_no_pairs_are_refused():
    """
    "How many pairs to detect no difference" has no answer, and a large number would read as one.
    """
    for bad in (0.0, 1.5, -2.0):
        with pytest.raises(ValueError, match='edge'):
            size.pairs_for(bad, 0.5)
    with pytest.raises(ValueError, match='split rate'):
        size.pairs_for(0.05, 1.0)
    with pytest.raises(ValueError, match='positive number of pairs'):
        size.resolvable(0, 0.5)


def test_a_budget_is_spread_by_what_each_matchup_needs():
    """
    §9.5's allocation. version_4 ran 200 pairs on every matchup in a field whose gaps differed by
    three orders of magnitude, which spends most of a budget learning what was already known.
    """
    matchups = {'close': (0.01, 0.5), 'clear': (0.2, 0.5)}
    want = size.allocate(matchups, budget=10 ** 9, floor=0)
    assert want == {key: size.pairs_for(edge, split, floor=0).pairs
                    for key, (edge, split) in matchups.items()}
    assert want['close'] > 100 * want['clear']


def test_a_budget_too_small_shrinks_everything_rather_than_abandoning_some():
    """
    Scaled rather than truncated, so the shape of the need survives a budget that cannot meet it.
    A run that resolved two matchups and silently gave up on a third would report a field with a
    hole in it and no sign of where.
    """
    matchups = {'close': (0.01, 0.5), 'middling': (0.05, 0.5), 'clear': (0.2, 0.5)}
    full = size.allocate(matchups, budget=10 ** 9, floor=0)
    cramped = size.allocate(matchups, budget=1000, floor=0)
    assert sum(cramped.values()) <= 1000
    assert set(cramped) == set(matchups) and all(one >= 1 for one in cramped.values())
    assert (cramped['close'] / cramped['middling']) == pytest.approx(
        full['close'] / full['middling'], rel=0.05)
