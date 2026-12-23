"""
The compaction's support and projection (M9, DESIGN.md §4.4a).

Two guards, because getting this wrong is silent: **compacting and expanding is the identity**, and
**mass is preserved** across the projection. A support that is too tight drops probability a caller
never sees go, and returns values that are merely wrong.

The admissibility test is `jit/play.above_floor`, the predicate the kernel's own `consistent` reads,
so the support and the kernel cannot disagree about what a go ruled out.
"""
from math import comb

import numpy as np
import pytest

from version_6.src.jit import indexing
from version_6.src.model import support
from version_6.src.rules.size import MINI, NARROW, STANDARD as S


def test_the_floors_a_seat_can_be_left_with_are_bounded_by_the_biggest_card():
    """A seat with cards cannot decline while the room is at least `biggest`, so this is the range."""
    assert support.floors_reachable(S) == tuple(range(10))
    assert support.floors_reachable(MINI) == tuple(range(5)), 'a five-rank deck tops out at five'


def test_a_support_matches_the_closed_form_it_should_have():
    """
    A floor of `f` forbids the `f` lowest ranks, so what survives is multisets over the rest.

    Two derivations of one number: a disagreement means the predicate or the arithmetic is wrong.
    """
    for floor in support.floors_reachable(S):
        got = support.support_for(S, indexing.PEGGING, 4, floor)
        assert len(got) == comb(S.ranks - floor + 3, 4), f'floor {floor}'


def test_a_floor_of_zero_drops_nothing():
    got = support.support_for(S, indexing.PEGGING, 4, 0)
    assert len(got) == got.width and got.saving == 0.0


@pytest.mark.parametrize('size', [MINI, NARROW, S])
@pytest.mark.parametrize('rung', [indexing.PEGGING, indexing.FLUSH])
def test_compacting_and_expanding_is_the_identity(size, rung):
    for floor in support.floors_reachable(size):
        got = support.support_for(size, rung, size.kept, floor)
        for at in range(len(got)):
            assert got.compact(got.expand(at)) == at
        for whole in range(got.width):
            if got.admits(whole):
                assert got.expand(got.compact(whole)) == whole
            else:
                assert got.compact(whole) == -1


def test_a_masked_reach_loses_no_mass_and_an_unmasked_one_is_reported():
    """
    `carried` is the guard. A caller that has not masked finds out rather than losing it quietly.
    """
    got = support.support_for(S, indexing.PEGGING, 4, 3)
    unmasked = np.ones(got.width)
    assert got.carried(unmasked) > 0, 'the projection would drop real mass and says so'
    masked = np.array([1.0 if got.admits(at) else 0.0 for at in range(got.width)])
    assert got.carried(masked) == 0.0
    assert np.array_equal(got.restore(got.project(masked)), masked)


def test_the_support_agrees_with_the_kernel_about_what_a_floor_forbids():
    """One predicate, read from both sides. A second copy here is the next `binomials`."""
    from version_6.src.jit import awards as tariff, play as kernel
    rules = tariff.rules_of(S)
    for floor in (0, 2, 5):
        got = support.support_for(S, indexing.PEGGING, 4, floor)
        for at in range(0, got.width, 37):
            cards = indexing.unindex(S, indexing.PEGGING, 4, at)
            if cards is None:
                continue
            row = np.asarray(cards, dtype=np.int64)
            assert got.admits(at) == bool(kernel.above_floor(row, len(cards), floor, rules))


def test_a_class_this_deck_cannot_deal_is_dropped_too():
    """The support is what is *possible*, not merely what is permitted."""
    got = support.support_for(NARROW, indexing.PEGGING, 4, 0)
    assert len(got) == 1820 - 169, 'two suits cannot deal three or four of a rank'


def test_supports_are_shared_rather_than_built_per_node():
    """One per floor is what makes this cheap; one per node would not be."""
    first = support.support_for(S, indexing.PEGGING, 4, 2)
    assert support.support_for(S, indexing.PEGGING, 4, 2) is first


def test_a_tighter_floor_is_a_subset_of_a_looser_one():
    """Floors only rise, so a support can only narrow as a hand goes on."""
    for floor in range(1, 6):
        loose = support.support_for(S, indexing.PEGGING, 4, floor - 1)
        tight = support.support_for(S, indexing.PEGGING, 4, floor)
        assert {tight.expand(i) for i in range(len(tight))} <= \
               {loose.expand(i) for i in range(len(loose))}
