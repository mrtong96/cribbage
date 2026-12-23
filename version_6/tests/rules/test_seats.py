"""
The seat/person distinction, checked at the one place the two meet (DESIGN.md §4.2, §4.6).

**This is the cheapest test in the project and it guards the most expensive bug.** A seat used
where the dealing role was meant is silent at every level a test usually looks: the rules engine is
untouched, every card is accounted for, the deal alternates on screen, and every hand scores a
number the scorer agrees with. version_3 found it only as two identical bots finishing 126-65, and
§4.6's symmetry control is what finds it again -- but that control costs a ladder run, and these
assertions cost nothing and fail before the driver exists.

What they can and cannot do. `seating` is four lines of mapping, so checking it exhaustively is
checking it completely: both dealers, both seats, both directions. What that does **not** prove is
that `game/driver.py` calls it -- a driver that reimplements the mapping inline passes all of this
while being exactly the defect. That is the control's job, and the division is deliberate: one
answer here means the mapping is right, and one number there means it is the mapping being used.
"""
import operator

import pytest

from version_6.src.rules.seats import PLAYERS, SEAT_SLOTS, Player, Seat, seat_at, seating, slot_of


@pytest.mark.parametrize('axis', [Seat, Player])
def test_each_axis_has_exactly_two_members_and_other_swaps_them(axis):
    """
    `other` is an involution with no fixed point, which is what "two-valued" means operationally.

    Stated over the axis rather than over its members because `_Pair.other` unpacks the class into
    two names: an axis that grew a third member would raise there, and this is where that is said.
    """
    members = list(axis)
    assert len(members) == 2
    for one in members:
        assert one.other is not one
        assert one.other.other is one
    assert members[0].other is members[1]


def test_the_dealer_this_hand_is_the_player_the_hand_was_dealt_by():
    """`seating` read in the direction the driver reads it: hand it a dealer, get the roles."""
    for who in PLAYERS:
        got = seating(who)
        assert got[Seat.DEALER] is who
        assert got[Seat.PONE] is who.other


@pytest.mark.parametrize('dealer', PLAYERS)
def test_a_seating_gives_each_person_one_role_and_each_role_one_person(dealer):
    """A bijection, which a mapping that returned the same player twice would not be -- and that
    is the shape the §4.6 trap takes when the dealing role is read off a constant."""
    got = seating(dealer)
    assert set(got) == set(SEAT_SLOTS)
    assert set(got.values()) == set(PLAYERS)


def test_alternating_the_deal_alternates_the_roles_and_halves_them():
    """
    **§4.6's control in the form that needs no games.** The deal alternates, so over an even run of
    hands each person deals half of them and leads half of them. A mapping that lost the rotation
    gives one player every deal, and this counts that rather than inspecting it.
    """
    dealt = {who: 0 for who in PLAYERS}
    led = {who: 0 for who in PLAYERS}
    dealer = Player.FIRST
    for _ in range(10):
        got = seating(dealer)
        dealt[got[Seat.DEALER]] += 1
        led[got[Seat.PONE]] += 1
        dealer = dealer.other
    assert dealt == {who: 5 for who in PLAYERS}
    assert led == {who: 5 for who in PLAYERS}


def test_a_player_is_not_a_seat_and_neither_one_is_an_index():
    """
    The two axes do not compare equal and do not convert, which is the type doing the work the
    docstring describes. Indexing is refused as well: a kernel slot is reached through `slot_of`
    deliberately, and `array[seat]` is how the confusion starts rather than how it is caught.
    """
    assert Player.FIRST != Seat.PONE and Player.SECOND != Seat.DEALER
    for one in (Seat.PONE, Seat.DEALER, Player.FIRST, Player.SECOND):
        with pytest.raises(TypeError):
            operator.index(one)


def test_only_a_seat_carries_a_slot():
    """
    A seat round-trips through the kernels' array positions; a person has no position to go to.

    `Player` is named rather than numbered for this reason -- `slot_of(Player.FIRST)` returning
    `'first'` would be a string where an index was wanted, which fails at the array instead of
    indexing the wrong row of it.
    """
    for slot, seat in enumerate(SEAT_SLOTS):
        assert slot_of(seat) == slot and seat_at(slot) is seat
        assert seat.slot == slot
    assert not hasattr(Player.FIRST, 'slot')
    assert all(isinstance(one.value, str) for one in PLAYERS)
