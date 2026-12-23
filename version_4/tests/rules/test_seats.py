"""
The three two-valued axes (DESIGN.md §7.2).

These are specification tests in §7.4's sense: they assert the design's contracts rather than any
layout, so they survive a refactor. They exist because v3's most repeated bug — seven separate
incidents, more than any other single cause — was a two-valued thing used as an integer.
"""
import pytest

from version_4.src.rules.seats import Player, Seat, Side

AXES = [Side, Seat, Player]


@pytest.mark.parametrize('kind', AXES)
def test_each_axis_has_exactly_two_members(kind):
    assert len(list(kind)) == 2


@pytest.mark.parametrize('kind', AXES)
def test_other_flips_and_is_an_involution(kind):
    first, second = list(kind)
    assert first.other is second
    assert second.other is first
    assert first.other.other is first


@pytest.mark.parametrize('kind', AXES)
def test_they_are_not_integers(kind):
    """
    The specific failure v3 hit repeatedly: a seat used as an array index.

    Indexing has to *raise* rather than quietly work, because a silent success is how a value
    written under one axis gets read under another.
    """
    member = list(kind)[0]
    with pytest.raises(TypeError):
        [0, 1][member]
    with pytest.raises(TypeError):
        int(member)


@pytest.mark.parametrize('kind', AXES)
def test_they_are_not_ordered(kind):
    first, second = list(kind)
    with pytest.raises(TypeError):
        first < second


def test_the_three_axes_are_mutually_incomparable():
    """`Side.HERO` and `Seat.DEALER` are not the same kind of thing, and their members know it."""
    assert Side.HERO != Seat.PONE
    assert Seat.DEALER != Player.FIRST
    assert Player.SECOND != Side.VILLAIN


def test_the_members_are_named_for_cribbage():
    """
    `PONE`, not `NON_DEALER` — the rename §7.5 asks for, pinned so it cannot drift back.
    """
    assert {seat.name for seat in Seat} == {'PONE', 'DEALER'}
    assert {side.name for side in Side} == {'HERO', 'VILLAIN'}
