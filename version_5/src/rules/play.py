"""
A readable surface over the compiled play (DESIGN.md §3.2, §6.5).

**There are no rules in this module.** Every rule about the play -- what scores, when a series ends,
who leads the next one -- is in `jit/play.py`, because that is the code a solver walks and §6.5
allows one implementation of each rule. This is a view: it holds the arrays, names the seats, and
turns award rows into something a test failure can be read from.

The distinction matters because a "readable version" of a rule is how a project ends up with two
that can disagree, which is what version_4 had and what version_5 is rebuilt to avoid. If a rule
appears to be here, it is a bug: move it down.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from version_5.src.jit import play as kernel
from version_5.src.rules.cards import rank_of
from version_5.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_5.src.rules.size import Size


@dataclass(frozen=True, slots=True)
class Award:
    """One scoring event, to one seat, with the reason it happened."""

    seat: Seat
    points: int
    reason: str


def of_rank(cards, rank: int, size: Size) -> int | None:
    """
    The first of `cards` holding this rank, or `None`. **A policy decides a rank; a table wants a
    card** (§3.2).

    The play reads no suit, so a seat holding two of a rank has two ways to play it that nothing
    downstream distinguishes -- which is why *first* is as good as any other choice and why the
    answer is one card rather than all of them.

    The Python face of `jit.play.slot_of_rank`, and it delegates rather than restating: the served
    trainer, the tail's tie-break and the bot's window all take this step, and four copies of a rule
    that maps a decision onto a card is four chances to map it onto a different one (§6.5).
    """
    row = np.asarray(cards, dtype=np.int64)
    at = int(kernel.slot_of_rank(row, rank, size.suits))
    return int(row[at]) if at >= 0 else None


def _awards(rows: np.ndarray, count: int) -> tuple[Award, ...]:
    """Award rows as objects, in the order the kernel wrote them (§5.3)."""
    return tuple(Award(SEAT_SLOTS[int(rows[i, kernel.SEAT])],
                       int(rows[i, kernel.POINTS]),
                       kernel.REASONS[int(rows[i, kernel.REASON])])
                 for i in range(count))


class Play:
    """
    The play, mid-flight, as the kernel's three arrays plus the size they are read against.

    Mutable, because the kernel writes in place. A solver wanting to branch snapshots the arrays;
    `copy` is here so a test can do the same without reaching into the representation.
    """

    __slots__ = ('hands', 'series', 'state', 'size', 'rules', '_awards', '_history')

    def __init__(self, pone, dealer, size: Size):
        self.size = size
        self.rules = kernel.rules_of(size)
        self.hands, self.series, self.state = kernel.opening(pone, dealer, size)
        self._awards = np.zeros((kernel.MAX_AWARDS, 3), dtype=np.int64)
        #: every lay this hand as `(seat slot, card, the count it was laid onto)`, in order. Kept here
        #: rather than in the kernel because the kernel's `series` is cleared at each reset (§3.2)
        #: and nothing it computes needs the history -- but a policy does.
        #:
        #: **All three parts are public and all three are needed** (§6.1). The card, because earlier
        #: series constrain what the opponent can still hold; *who* laid it, because a solved head
        #: keys on what each seat has laid and a served form that cannot say so cannot find its own
        #: node -- version_4's exact failure; and the count after, because that is what distinguishes
        #: a series that continued from one a go reset, with no rule restated to tell them apart.
        self._history: list[tuple[int, int, int]] = []

    @property
    def total(self) -> int:
        """The running count in the current series."""
        return int(self.state[kernel.TOTAL])

    @property
    def turn(self) -> Seat:
        return SEAT_SLOTS[int(self.state[kernel.TURN])]

    @property
    def last(self) -> Seat | None:
        """Who laid the most recent card, or `None` at the start of a series."""
        got = int(self.state[kernel.LAST])
        return None if got == kernel.NOBODY else SEAT_SLOTS[got]

    @property
    def laid(self) -> tuple[int, ...]:
        """
        The **ranks** laid since the last reset, in order -- what the current count is built from.

        Ranks rather than cards because the kernel stores ranks: §3.2 reads no suit during the play,
        so the suit of a laid card is public but never scored on.
        """
        return tuple(int(r) for r in self.series[:int(self.state[kernel.SERIES_N])])

    @property
    def played(self) -> tuple[int, ...]:
        """Every **card** laid this hand so far, in order, across all series."""
        return tuple(card for _, card, _ in self._history)

    @property
    def public(self) -> tuple[tuple[int, int, int], ...]:
        """
        The whole public record of the play: `(seat slot, rank, count laid onto)` per lay, in order.

        Ranks rather than cards because §3.2 reads no suit during the play, so this is what a solver
        keys on. `window.locate` replays it to find the node a served head should answer from.
        """
        return tuple((slot, rank_of(card, self.size), onto) for slot, card, onto in self._history)

    @property
    def gone(self) -> tuple[int, ...]:
        """
        The cards laid in *earlier* series this hand -- public, and no longer part of the count.

        `laid` and this together are the whole public record of the play. Separated because they are
        used differently: the count is built from the current series alone, while what has gone
        before constrains only what the opponent can still hold.
        """
        current = int(self.state[kernel.SERIES_N])
        return tuple(card for _, card, _ in self._history[:len(self._history) - current])

    @property
    def done(self) -> bool:
        return bool(kernel.spent(self.hands))

    def hand(self, seat: Seat) -> tuple[int, ...]:
        """What this seat still holds."""
        row = self.hands[slot_of(seat)]
        return tuple(int(card) for card in row if card != kernel.EMPTY)

    def legal(self, seat: Seat) -> tuple[int, ...]:
        """
        The cards this seat may lay without carrying the count past the limit.

        Through `jit.play.playable`, which is the rule. This used to re-derive legality here in
        Python beside the compiled one -- two implementations of one rule, which is precisely what
        §6.5 forbids and what version_4 kept being bitten by.
        """
        row = self.hands[slot_of(seat)]
        out = np.zeros(row.shape[0], dtype=np.int64)
        count = kernel.playable(row, self.total, self.rules, out)
        return tuple(int(card) for card in out[:count])

    def lay(self, card: int) -> tuple[Award, ...]:
        """
        Lay one card for whoever is to act, and return what it scored, in order.

        Raises on an illegal card rather than letting the kernel write nonsense: the kernel trusts
        its caller so that a solver's inner loop is not paying for a check it already made, and this
        is where that check lives instead.
        """
        seat = self.turn
        row = self.hands[slot_of(seat)]
        matches = np.nonzero(row == card)[0]
        if not len(matches):
            raise ValueError(f'{seat.name} does not hold {card}')
        if card not in self.legal(seat):
            raise ValueError(f'{seat.name} cannot lay {card} onto a count of {self.total}')
        # the count is taken *before* the kernel runs. Afterwards it reads zero wherever the series
        # closed -- and it closes on the limit, on a go and on the last card alike, so a replay
        # reading it afterwards could not tell 31 from a go awarded at 24
        before = self.total
        got = kernel.lay(self.hands, self.series, self.state,
                         int(matches[0]), self.rules, self._awards)
        self._history.append((slot_of(seat), int(card), before))
        return _awards(self._awards, got)
