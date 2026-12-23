"""
The two-valued axes (DESIGN.md §4.2, §13.1).

version_3 confused seat with role seven times, more than any other single cause in the project, so
what is tested here is not that the enums have two members -- it is that the ways they were confused
are now refused. An arithmetic flip, an implicit index, and a cast between axes all raise.
"""
import inspect

import pytest

from version_5.src.rules import seats
from version_5.src.rules.seats import (SEAT_SLOTS, Player, Seat, Side, seating, slot_of)


@pytest.mark.parametrize('axis', [Side, Seat, Player])
def test_each_axis_has_exactly_two_members_and_other_flips_between_them(axis):
    members = list(axis)
    assert len(members) == 2
    for member in members:
        assert member.other is not member
        assert member.other.other is member


@pytest.mark.parametrize('axis', [Side, Seat, Player])
def test_an_axis_cannot_be_used_as_an_index(axis):
    """
    Poisoned deliberately. Indexing an array by a seat is how version_3's confusions started, and
    `enum.Enum` refuses `<` and `+` on its own but not `__index__`.
    """
    for member in axis:
        with pytest.raises(TypeError, match='not an index'):
            [0, 1][member]


@pytest.mark.parametrize('axis', [Side, Seat, Player])
def test_an_axis_is_not_ordered_and_does_not_do_arithmetic(axis):
    first, second = list(axis)
    with pytest.raises(TypeError):
        first < second
    with pytest.raises(TypeError):
        first + 1


def test_the_axes_are_not_interchangeable():
    """
    `Side.HERO` and `Seat.DEALER` are not the same kind of thing, and the type is what says so --
    two-valued and tempting to store as 0/1 is exactly what they have in common.
    """
    assert Seat.PONE != Side.HERO
    assert Seat.DEALER != Player.FIRST
    assert len({Seat.PONE, Side.HERO, Player.FIRST}) == 3


def test_a_seat_becomes_a_slot_only_through_one_named_mapping():
    """
    `slot_of` is the deliberate conversion `__index__` refuses to do implicitly, and it appears once
    so that a search for it finds every place a seat becomes a position.
    """
    assert slot_of(Seat.PONE) == 0
    assert slot_of(Seat.DEALER) == 1
    assert SEAT_SLOTS == (Seat.PONE, Seat.DEALER)


def test_the_seating_maps_each_role_to_a_different_person():
    """§13.1's trap: the dealer is a *role* and it rotates, while a player is fixed for the game."""
    for dealer in Player:
        seats = seating(dealer)
        assert seats[Seat.DEALER] is dealer
        assert seats[Seat.PONE] is dealer.other
        assert len(set(seats.values())) == 2


def test_the_seating_is_the_only_place_the_two_axes_meet():
    """
    Stated as a test because it is the architectural claim: if a second mapping appears, the two can
    disagree, and version_3's symptom was two *identical* bots finishing 126-65 (§13.1).
    """
    sources = [inspect.getsource(fn) for name, fn in vars(seats).items()
               if inspect.isfunction(fn) and name != 'seating']
    for source in sources:
        assert 'Player.' not in source, 'a second place maps between Seat and Player'
