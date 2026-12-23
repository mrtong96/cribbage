"""
The play, readable (DESIGN.md §3.2, §6.5).

A mutable view of the kernel's three arrays, plus the public record of the hand. It holds the
arrays, names the seats, and turns award rows into something a failure can be read from.

**If a rule appears to be stated here, that is a bug**, and the fix is to move it into `jit/play.py`
rather than to keep both. Every method converts and calls.
"""
from dataclasses import dataclass

import numpy as np

from version_6.src.jit import awards as tariff
from version_6.src.jit import play as kernel
from version_6.src.jit.cards import rank_of
from version_6.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_6.src.rules.size import Size


@dataclass(frozen=True, slots=True)
class Award:
    """One scoring event during the play: who, how much, and which rule."""

    seat: Seat
    points: int
    reason: str


def _awards(block, n) -> tuple:
    """Award rows as something a failure can be read from."""
    return tuple(Award(SEAT_SLOTS[int(block[i, tariff.SEAT])], int(block[i, tariff.POINTS]),
                       tariff.PLAY_REASONS[int(block[i, tariff.REASON])]) for i in range(n))


class Play:
    """The play, mid-flight, as the kernel's three arrays plus the size they are read against."""

    __slots__ = ('size', 'rules', 'hands', 'series', 'state', '_block', '_history')

    def __init__(self, pone, dealer, size: Size):
        self.size = size
        self.rules = tariff.rules_of(size)
        self.hands, self.series, self.state = kernel.opening(pone, dealer, size)
        self._block = kernel.scratch_of(size)
        #: every lay this hand as `(seat slot, rank, the count it was laid onto)`, in order. Kept
        #: here because the kernel's `series` is cleared at each reset and nothing it computes needs
        #: the history -- but a policy does, and a solved head keys on what *each* seat has laid
        self._history: list = []

    @property
    def total(self) -> int:
        """The running count in the current series."""
        return int(self.state[kernel.TOTAL])

    @property
    def turn(self) -> Seat:
        """Who is to act. The turn only ever moves to a seat that can lay."""
        return SEAT_SLOTS[int(self.state[kernel.TURN])]

    @property
    def last(self) -> Seat | None:
        """Who laid the most recent card, or `None` at the start of a series."""
        got = int(self.state[kernel.LAST])
        return None if got == tariff.NOBODY else SEAT_SLOTS[got]

    @property
    def laid(self) -> tuple:
        """The **ranks** laid since the last reset, in order. The play reads no suit."""
        return tuple(int(r) for r in self.series[:int(self.state[kernel.SERIES_N])])

    @property
    def played(self) -> tuple:
        """Every card laid this hand so far, in order, across all series."""
        return tuple(card for _, card, _ in self._history)

    @property
    def public(self) -> tuple:
        """The whole public record: `(seat slot, rank, the count laid onto)` per lay, in order."""
        return tuple((seat, int(rank_of(card, self.size.suits)), onto)
                     for seat, card, onto in self._history)

    @property
    def floors(self) -> tuple:
        """
        Per seat slot, the largest card value that seat is proven not to hold (§4.4a).

        Public: a go is something both seats watched, so this says what the play has *proved* about
        a holding rather than what a prior suggests about it.
        """
        return (int(self.state[kernel.FLOOR_PONE]), int(self.state[kernel.FLOOR_DEALER]))

    @property
    def spent(self) -> bool:
        """Whether both hands are empty."""
        return bool(kernel.spent(self.hands))

    def held(self, seat: Seat) -> tuple:
        """What `seat` still holds. The driver may ask; a policy is handed a `PlayerState`."""
        row = self.hands[slot_of(seat)]
        return tuple(int(c) for c in row if c != tariff.EMPTY)

    def legal(self, seat: Seat) -> tuple:
        """
        The cards `seat` may lay without carrying the count past the limit.

        Through `jit.play.fits`, which is the rule. Deriving legality here in Python beside the
        compiled one is two implementations of one rule, which is what §6.5 forbids.
        """
        return tuple(card for card in self.held(seat)
                     if kernel.fits(self.total, int(rank_of(card, self.size.suits)), self.rules))

    def settle(self) -> tuple:
        """Close a series neither seat can continue, and return what that awarded."""
        n = kernel.settle(self.hands, self.state, self.rules, self._block)
        return _awards(self._block, n)

    def fits_at(self, seat: Seat, total: int) -> bool:
        """Whether `seat` holds any card that may be laid onto a count of `total`."""
        return any(kernel.fits(total, int(rank_of(card, self.size.suits)), self.rules)
                   for card in self.held(seat))

    def lay(self, card: int) -> tuple:
        """
        Lay one card for whoever is to act, and return what it scored, in order.

        Raises on an illegal card rather than letting the kernel write nonsense: the kernel trusts
        its caller so a solver's inner loop is not paying for a check it already made, and this is
        where that check lives instead.

        **The check is the lookup.** Finding the slot already establishes the seat holds the card,
        so the only thing left to ask is `fits` -- which is the same rule `legal` filters on. The
        earlier form rebuilt the whole legal tuple to test one card for membership and then scanned
        the hand again with `flatnonzero`, which is three passes to answer two questions.
        """
        seat = self.turn
        slot = int(kernel.slot_of_card(self.hands[slot_of(seat)], card))
        if slot < 0 or not kernel.fits(self.total, int(rank_of(card, self.size.suits)),
                                       self.rules):
            raise ValueError(f'{seat.name} cannot lay {card} onto a count of {self.total}')
        onto = self.total
        n = kernel.lay(self.hands, self.series, self.state, slot, self.rules, self._block)
        self._history.append((slot_of(seat), card, onto))
        return _awards(self._block, n)

    @classmethod
    def resume(cls, pone, dealer, size: Size, laid=(), turn: Seat = Seat.PONE,
               last: Seat = None, floors=(0, 0)) -> 'Play':
        """
        A play rebuilt at a mid-hand position, rather than wound forward from the lead.

        What a solver evaluating a node needs: the node fixes the public state and the holdings, and
        there may be no sequence of lays from the opening that produces exactly it -- the cards each
        seat has laid are gone from the deck, not from a hand this constructor can replay.

        **The caller owns the invariant `lay` maintains**, that the seat to act can act. A resumed
        position may break it, which is what `settle` exists to repair before the first lay.
        """
        got = cls(pone, dealer, size)
        got.series[:len(laid)] = np.asarray(laid, dtype=np.int64)
        got.state[kernel.SERIES_N] = len(laid)
        got.state[kernel.TOTAL] = sum(min(rank + 1, size.court) for rank in laid)
        got.state[kernel.TURN] = slot_of(turn)
        got.state[kernel.LAST] = tariff.NOBODY if last is None else slot_of(last)
        got.state[kernel.FLOOR_PONE], got.state[kernel.FLOOR_DEALER] = floors
        return got

    def copy(self) -> 'Play':
        """A branchable copy, for a solver that wants to try an action and back out."""
        got = object.__new__(Play)
        got.size, got.rules = self.size, self.rules
        got.hands = self.hands.copy()
        got.series = self.series.copy()
        got.state = self.state.copy()
        got._block = self._block.copy()
        got._history = list(self._history)
        return got

    def __repr__(self) -> str:
        return f'<Play count {self.total}, {self.turn.name} to act, laid {self.laid}>'
