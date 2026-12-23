"""
The score lattice (DESIGN.md §4.2, §5.2, §5.3).

`S = (s_h, s_v, seat)` is a **complete** Markov state at every hand boundary — cribbage carries
nothing across one, so this is exact at 118–118 exactly as much as at 0–0 (§5.2). Live states are
both scores in `[0, 120]` times the two seats: **121 × 121 × 2 = 29,282**, small enough that
storage is never the constraint.

Two properties this module exists to make usable:

  * **the lattice is acyclic** (§5.3). At least one point is scored every hand, so `s_h + s_v`
    strictly increases and `by_total()` walks the states in an order where every successor is
    already computed. That is what makes §8's sweep one pass rather than an iteration;
  * **the zero-sum swap** (§4.3). `S.swapped` is the same position seen by the other player, and
    `W(S) + W(S.swapped) = 1` is the invariant §8.1 asserts on every state.

`seat` is a type and not an index (§7.2). Array storage needs a slot, so the mapping is written
out once here, named, and used nowhere else.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Seat

#: scores a live state can hold: 0 through 120. Reaching 121 ends the game (§3.4).
SCORES = TARGET

#: the two seats, in the fixed order used for array slots. The **only** place a seat becomes an
#: integer — §7.2 forbids it everywhere else, and forbidding it means naming the exception.
SEAT_SLOTS: tuple[Seat, ...] = (Seat.PONE, Seat.DEALER)
_SLOT_OF = {seat: slot for slot, seat in enumerate(SEAT_SLOTS)}

#: 121 x 121 x 2
LIVE_STATES = SCORES * SCORES * len(SEAT_SLOTS)


@dataclass(frozen=True, slots=True)
class LatticeState:
    """
    One hand-boundary state, written from the hero's side.

    `seat` is the role the **hero** holds for the coming hand; the villain holds the other.
    """

    hero: int
    villain: int
    seat: Seat

    def __post_init__(self) -> None:
        if not (0 <= self.hero < SCORES and 0 <= self.villain < SCORES):
            raise ValueError(
                f'({self.hero}, {self.villain}) is not live: a game ends at {TARGET} (§3.4)'
            )

    @property
    def total(self) -> int:
        """`s_h + s_v`, which strictly increases every hand — §5.3's induction order."""
        return self.hero + self.villain

    @property
    def swapped(self) -> LatticeState:
        """
        The same position from the villain's side (§4.3).

        Swaps the scores **and** the seat, because the deal alternates with the hand rather than
        with the player. Forgetting the seat half is the seat/role confusion that cost v3 seven
        bugs, so it is done here once and nowhere else.
        """
        return LatticeState(self.villain, self.hero, self.seat.other)

    @property
    def slot(self) -> int:
        """Position in a dense array. See `SEAT_SLOTS` for why this is the only such mapping."""
        return (self.hero * SCORES + self.villain) * len(SEAT_SLOTS) + _SLOT_OF[self.seat]

    def __repr__(self) -> str:
        return f'({self.hero}-{self.villain} {self.seat.name.lower()})'


def from_slot(slot: int) -> LatticeState:
    """The inverse of `LatticeState.slot`."""
    rest, seat_slot = divmod(slot, len(SEAT_SLOTS))
    hero, villain = divmod(rest, SCORES)
    return LatticeState(hero, villain, SEAT_SLOTS[seat_slot])


def all_states() -> Iterator[LatticeState]:
    """Every live state, in slot order."""
    for hero in range(SCORES):
        for villain in range(SCORES):
            for seat in SEAT_SLOTS:
                yield LatticeState(hero, villain, seat)


def by_total(descending: bool = True) -> Iterator[LatticeState]:
    """
    Every live state grouped by `s_h + s_v`, descending by default.

    This is §8.1's sweep order and the whole reason §5.3 matters: every successor of a state has a
    strictly larger total, so walking totals downwards guarantees each is computed before it is
    read. No convergence criterion, no second pass.
    """
    totals = range(2 * (SCORES - 1), -1, -1) if descending else range(2 * SCORES - 1)
    for total in totals:
        low = max(0, total - (SCORES - 1))
        for hero in range(low, min(total, SCORES - 1) + 1):
            villain = total - hero
            for seat in SEAT_SLOTS:
                yield LatticeState(hero, villain, seat)
