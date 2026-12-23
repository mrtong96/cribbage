"""
The two-valued axes, as types that cannot be mixed (DESIGN.md §4.2, §13.1).

version_3 had two of these and confusing them produced seven separate bugs, more than any other
single cause in the project. They are all two-valued and all tempting to store as `0`/`1`:

  * `Side`   -- whose value is being written. `W` is the **hero's** probability of winning (§4.2).
  * `Seat`   -- which role a player holds *this hand*. Alternates every hand (§3.1).
  * `Player` -- which of the two people at the table. Fixed for a whole game.

None is an integer here, none is ordered, and none converts to either of the others. `Side.HERO` and
`Seat.DEALER` are not the same kind of thing, and the type is what says so.

**The specific trap, from §13.1.** Seats are fixed and roles rotate, so using a seat constant where
the dealing role was meant hands the crib, the second count and the pegging lead to the same seat
every hand. It is silent -- the rules engine is untouched, every card is accounted for, the deal
visibly alternates, and hands score plausibly -- and it surfaced in version_3 only as two *identical*
bots finishing 126-65. §13.1 records the cheap check that catches it.

`other()` is the only way to flip any of them, so a flip is always visible at the call site rather
than hidden inside an expression like `1 - seat`.
"""
from __future__ import annotations

import enum


class _TwoValued(enum.Enum):
    """
    Shared behaviour: no ordering, no arithmetic, no use as an index.

    `enum.Enum` already refuses `<` and `+`. What it does not refuse on its own is indexing, so
    `__index__` is poisoned explicitly -- indexing an array by a seat is precisely how version_3's
    confusions started, and raising is better than silently working.
    """

    def __index__(self):
        raise TypeError(
            f'{self!r} is not an index. Indexing an array by a seat or a side is how the '
            f'seat/role confusions start; map it to a slot deliberately instead.')

    @property
    def other(self):
        """The other one. The only way to flip."""
        members = list(type(self))
        return members[1] if self is members[0] else members[0]


class Side(_TwoValued):
    """Whose value a number is written from. Every `W` in this design is the hero's (§4.2)."""

    HERO = 'hero'
    VILLAIN = 'villain'


class Seat(_TwoValued):
    """
    The role a player holds this hand. The pone leads; the dealer takes the crib (§3.1).

    **The only dealer indicator in the design** -- there is no separate dealer bit, because two
    representations of one fact is how they come apart.
    """

    PONE = 'pone'
    DEALER = 'dealer'


class Player(_TwoValued):
    """Which person. Fixed for a whole game, while their `Seat` alternates every hand."""

    FIRST = 'first'
    SECOND = 'second'


#: the one place a `Seat` becomes an array position, named so that the mapping is searchable and
#: appears once. Anything wanting to index by seat goes through this rather than casting.
SEAT_SLOTS = (Seat.PONE, Seat.DEALER)


def slot_of(seat: Seat) -> int:
    """The array position for a seat. The deliberate mapping `__index__` refuses to do implicitly."""
    return SEAT_SLOTS.index(seat)


def seating(dealer: Player) -> dict[Seat, Player]:
    """
    Who holds which role this hand -- the only place `Seat` and `Player` meet (§13.1).

    One function rather than an inline expression, so that the mapping can be tested directly and so
    that a reader looking for "how does a person become a seat" finds exactly one answer.
    """
    return {Seat.DEALER: dealer, Seat.PONE: dealer.other}
