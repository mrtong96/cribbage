"""
One hand from deal to award (DESIGN.md §3.4, §5.3).

Deals, takes each seat's discard, turns the starter, runs the play, and awards §5.3's events in
order. **The order lives in `jit/hand.py`** and this assembles the numbers it walks; a second
statement of the order here is what lets a wrapper and a kernel disagree about who won.

This is a state machine the driver drives, not a loop that plays itself: a hand does not know what a
policy is, and the seat to act is asked for a card from outside.
"""
from dataclasses import dataclass, field

import numpy as np

from version_6.src.jit import awards as tariff
from version_6.src.jit import hand as order
from version_6.src.rules import cards as reading
from version_6.src.rules import show as counting
from version_6.src.rules.play import Play
from version_6.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_6.src.rules.size import Size


@dataclass(frozen=True, slots=True)
class Deal:
    """What each seat was dealt, and who deals. The pone always leads the play."""

    pone: tuple
    dealer: tuple

    def of(self, seat: Seat) -> tuple:
        return self.pone if seat is Seat.PONE else self.dealer


@dataclass(slots=True)
class Hand:
    """One hand, from the deal to the last award."""

    deal: Deal
    size: Size
    board: tuple = (0, 0)
    starter: int | None = None
    crib: tuple = ()
    play: Play | None = None
    _kept: dict = field(default_factory=dict)
    _heels: bool = False

    def asked_to_discard(self, seat: Seat) -> tuple:
        """What `seat` holds while choosing its throw."""
        return self.deal.of(seat)

    def discard(self, seat: Seat, thrown) -> None:
        """Take `seat`'s throw into the crib, and keep what is left."""
        thrown = tuple(thrown)
        if len(thrown) != self.size.thrown:
            raise ValueError(f'{seat.name} throws {self.size.thrown} cards, got {len(thrown)}')
        held = self.asked_to_discard(seat)
        if any(card not in held for card in thrown):
            raise ValueError(f'{seat.name} cannot throw a card it was not dealt')
        if seat in self._kept:
            raise ValueError(f'{seat.name} has already discarded')
        self._kept[seat] = tuple(card for card in held if card not in thrown)
        self.crib = self.crib + thrown

    def turn_starter(self, card: int) -> tuple:
        """
        Cut `card`, awarding his heels if it is a jack. The play becomes available here.

        **His heels is the dealer's two for turning a jack**, and is not nobs -- which is one for
        *holding* the jack of the starter's suit and is counted at the show. Two rules, two times,
        one card.
        """
        if len(self._kept) != 2:
            raise ValueError('both seats discard before the starter is cut')
        if card in self.crib or any(card in kept for kept in self._kept.values()):
            raise ValueError('the starter cannot be a card somebody holds')
        self.starter = card
        self._heels = reading.is_jack(card, self.size)
        self.play = Play(self._kept[Seat.PONE], self._kept[Seat.DEALER], self.size)
        return self.heels

    @property
    def heels(self) -> tuple:
        """
        His heels as the cut awarded it, or `()`. Empty before the starter is cut.

        Here because `pegs` is the *play's* awards and the cut is not a lay, so a reader totalling
        a hand from its parts would otherwise be two points short with nothing to tell it so
        (`ladder/audit.py` is the reader). `resolve` and `ladder` pass the flag to the kernel
        rather than this, which is the same rule reaching the same tariff by the shorter route.
        """
        return ((Seat.DEALER, tariff.PER_HEELS, 'heels'),) if self._heels else ()

    def kept(self, seat: Seat) -> tuple:
        """What `seat` kept, once it has discarded."""
        return self._kept[seat]

    def shows(self) -> np.ndarray:
        """
        The three show totals, in the order §3.3 counts them: pone, dealer, crib.

        The crib is counted as a crib, so its flush needs the starter -- the one asymmetry a wrapper
        is most likely to drop by passing the same flag to all three.
        """
        if self.starter is None:
            raise ValueError('the starter is cut before anything is shown')
        return np.array([counting.score(self._kept[Seat.PONE], self.starter, self.size),
                         counting.score(self._kept[Seat.DEALER], self.starter, self.size),
                         counting.score(self.crib, self.starter, self.size, is_crib=True)],
                        dtype=np.int64)

    def resolve(self) -> dict:
        """
        Walk §5.3's order from the board and report where the hand ended.

        Everything the play awarded arrives in the order it was earned, so the only thing decided
        here is what surrounds it -- and that is what decides a hand near the target.
        """
        if self.play is None:
            raise ValueError('the starter is cut before a hand can be resolved')
        rows = np.zeros((len(self.play._history) * tariff.MAX_AWARDS + 8, 3), dtype=np.int64)
        n = 0
        for seat, points, reason in self.pegs:
            rows[n] = (slot_of(seat), points, tariff.PLAY_REASONS.index(reason))
            n += 1
        block = order.buffer(self.size)
        out = np.zeros(order.OUT_SLOTS, dtype=np.int64)
        order.resolve(self._heels, rows, n, self.shows(), self.board[0], self.board[1],
                      self.size.target, block, out)
        return {'pone': int(out[order.FINAL_PONE]), 'dealer': int(out[order.FINAL_DEALER]),
                'winner': (None if int(out[order.WINNER]) == tariff.NOBODY
                           else SEAT_SLOTS[int(out[order.WINNER])]),
                'stopped': int(out[order.STOPPED])}

    def ladder(self) -> tuple:
        """
        This hand's race, as `(ladder, pone, dealer)` -- see `jit/hand.ladder` for what it is.

        **Assembled through the same `sequence` `resolve` uses**, so the order a hand is scored in
        and the order the race is read from cannot come apart. That is §5.3's order stated once,
        which `jit/hand.py` says is the whole reason it lives in a kernel rather than in a wrapper.
        """
        if self.play is None:
            raise ValueError('the starter is cut before a hand can be resolved')
        rows = np.zeros((len(self.play._history) * tariff.MAX_AWARDS + 8, 3), dtype=np.int64)
        n = 0
        for seat, points, reason in self.pegs:
            rows[n] = (slot_of(seat), points, tariff.PLAY_REASONS.index(reason))
            n += 1
        block = order.buffer(self.size)
        rungs = np.zeros(self.size.target + 1, dtype=np.int64)
        n = order.sequence(self._heels, rows, n, self.shows(), block)
        pone, dealer = order.ladder(block, n, rungs)
        return rungs, int(pone), int(dealer)

    @property
    def pegs(self) -> tuple:
        """What the play awarded, in the order it was earned. Recorded as the driver lays."""
        return tuple(self._pegged)

    _pegged: list = field(default_factory=list)

    def over(self) -> bool:
        """
        Whether the cut or the play has carried a seat to the target, so no further card is laid.

        **The game ends the moment a peg reaches the target, mid-play** (§3.4), and `resolve`
        already stops the *count* there -- but the driver kept asking for lays until the play was
        spent, so a person who pegged out watched the bot lay its remaining cards.

        **A go is pending until the next lay settles it**: `lay` settles the series it closed only
        at the next card. So a go that reaches the target is read off a copy of the play, and only
        when it ends the game is it settled for real and recorded -- otherwise the play is left
        exactly as the next seat would have seen it.
        """
        if self.play is None:
            return False
        reached = list(self.board)
        for seat, points, _ in self.heels + self.pegs:
            reached[slot_of(seat)] += points
        if max(reached) >= self.size.target:
            return True
        for one in self.play.copy().settle():
            reached[slot_of(one.seat)] += one.points
        if max(reached) < self.size.target:
            return False
        for one in self.play.settle():
            self._pegged.append((one.seat, one.points, one.reason))
        return True

    def lay(self, card: int) -> tuple:
        """Lay one card and record what it pegged, so `resolve` can replay it in order."""
        got = self.play.settle() + self.play.lay(card)
        for one in got:
            self._pegged.append((one.seat, one.points, one.reason))
        if self.play.spent:
            for one in self.play.settle():
                self._pegged.append((one.seat, one.points, one.reason))
        return got
