"""
The three two-valued axes, as three types that cannot be mixed (DESIGN.md §7.2).

v3 had two of these — seat and role — and confusing them produced seven separate bugs, more than
any other single cause in the project. v4 adds a third, so the count of ways to get it wrong goes
up rather than down:

  * `Side`   — whose value is being written. `W` is the HERO's probability of winning (§4.2).
  * `Seat`   — which role a player holds *this hand*. Alternates every hand (§3.1).
  * `Player` — which of the two people at the table. Fixed for a whole game.

All three are two-valued and all three are tempting to store as `0`/`1`. None of them is an
integer here, none is ordered, and none is convertible to either of the others: `Side.HERO` and
`Seat.DEALER` are not the same kind of thing and the type system is what says so.

`other()` is the only way to flip any of them (§4.2), so a flip is always visible at the call
site rather than hidden in an arithmetic expression like `1 - seat`.
"""
from __future__ import annotations

import enum


class _TwoValued(enum.Enum):
    """
    Shared behaviour: no ordering, no arithmetic, no integer conversion.

    `enum.Enum` already refuses `<` and `+`. What it does not refuse on its own is being used as
    an index, so `__index__` is explicitly poisoned — indexing an array by a seat is precisely how
    v3's confusions started, and the fix is that it raises instead of silently working.
    """

    @property
    def other(self):
        """The other member. The only supported way to flip one of these."""
        members = list(type(self))
        return members[1] if self is members[0] else members[0]

    def __index__(self):
        raise TypeError(
            f'{type(self).__name__} is not an index. Two-valued types are not integers here '
            f'(§7.2); if you need a slot, map it explicitly and name the mapping.'
        )

    def __repr__(self) -> str:
        return f'{type(self).__name__}.{self.name}'

    def __str__(self) -> str:
        return self.name.lower()


class Side(_TwoValued):
    """
    Whose value a quantity is written from.

    `W` is always the HERO's probability of winning, and `Δ_h` / `Δ_v` are that player's points
    and their opponent's (§4.2). Swapping sides swaps the scores *and* the seat, which is what
    §4.3's zero-sum identity says.
    """

    HERO = 'hero'
    VILLAIN = 'villain'


class Seat(_TwoValued):
    """
    Which role a player holds for the coming hand.

    The dealer takes the crib and counts second; the pone leads the play and counts first (§3.2,
    §3.3). This is a property of a *hand*, not of a player — it alternates every deal, which is
    why `Seat` and `Player` are different types.
    """

    PONE = 'pone'
    DEALER = 'dealer'


class Player(_TwoValued):
    """
    Which of the two people at the table.

    Fixed for a whole game, unlike `Seat`. The driver and the ladder need this to say who won;
    nothing in the solver does, which is the point of keeping it separate.
    """

    FIRST = 'first'
    SECOND = 'second'
