"""
What one seat may legally see (DESIGN.md §6.1).

**The invariant: a policy handed one of these cannot reach the opponent's cards.** Not because it is
discouraged, but because the object holds no path to them -- only plain integers and tuples of them,
projected out of a solver state and cut loose from it. There is no live reference to the play, to
the deal, or to the state it came from, so there is nothing to reach *through*.

That mechanism is chosen because the failure it prevents does not look like one. A violation does
not raise, does not corrupt a game and does not show up in a log: it produces a stronger bot and a
meaningless rating, which is the worst shape a defect can take in a project whose output is a
measurement. §4.5 rule 4 makes it a property of the import graph as well -- `bot/` may name
`state.player` and never `state.solver`.

**`len()` of the opponent's holding is permitted and the cards are not.** How many cards they hold
is public: it follows from what has been laid.
"""
from dataclasses import dataclass

import numpy as np

from version_6.src.jit import awards as tariff
from version_6.src.jit import play as kernel
from version_6.src.jit import show as counting
from version_6.src.jit.cards import rank_of, value_of
from version_6.src.rules.seats import Seat, slot_of
from version_6.src.rules.size import Size


@dataclass(frozen=True, slots=True)
class PlayerState:
    """One seat's view: its own cards, the public record, and nothing reachable beyond them."""

    size: Size
    #: whose view this is -- the seat being asked to act
    seat: Seat
    #: this seat's own four cards as kept, which it chose and therefore knows
    kept: tuple
    #: this seat's own cards still in hand: `kept` less what it has laid
    held: tuple
    #: **this seat's own** throw to the crib. Its own half only: the other half is not public
    thrown: tuple
    #: the starter, public to both seats, or `None` before it is cut
    starter: int | None
    #: the ranks laid since the last reset, in order. Ranks because the play reads no suit
    laid: tuple
    #: every card laid this hand by either seat, in order. Public, and what constrains the deck
    gone: tuple
    #: the public running count
    total: int
    #: how many cards the opponent still holds. **A count, never the cards**
    opponent_cards: int
    #: per seat slot, the largest card value that seat is **proven** not to hold, `0` where nothing
    #: is proven. Raised whenever a seat declines to play: it held no card fitting the room then, so
    #: it holds none now, because cards do not reappear.
    #:
    #: **Public in the strictest sense** -- both seats watched the go -- so both entries are here
    #: and neither violates §6.1. This is the one thing a policy may know about the opponent's hand
    #: that is a proof rather than a prior.
    floors: tuple
    #: the public board, by seat slot
    scores: tuple
    #: the whole public record of the play: `(seat slot, rank, the count laid onto)` per lay
    public: tuple

    @property
    def owns_crib(self) -> bool:
        """Whether this seat deals, and so counts the crib."""
        return self.seat is Seat.DEALER

    @property
    def mine(self) -> int:
        """This seat's score."""
        return self.scores[slot_of(self.seat)]

    @property
    def theirs(self) -> int:
        """The opponent's score."""
        return self.scores[slot_of(self.seat.other)]

    @property
    def opponent_floor(self) -> int:
        """The largest card value the opponent is proven not to hold."""
        return self.floors[slot_of(self.seat.other)]

    @property
    def opponent_must_pass(self) -> bool:
        """
        Whether the opponent **certainly** cannot answer the current count.

        True where they hold nothing, or where their floor covers the room left. **False means
        unknown, not that they can answer** -- a floor proves what a seat lacks, never what it
        holds, so this is one-directional and a caller reading `False` as "they can play" is
        reading it backwards.
        """
        if self.opponent_cards == 0:
            return True
        return self.opponent_floor >= self.size.limit - self.total

    def opponent_could_hold(self, rank: int) -> bool:
        """Whether the opponent's floor leaves `rank` possible. Again one-directional."""
        return self.size.value(rank) > self.opponent_floor

    def legal(self) -> tuple:
        """
        The cards this seat may lay without carrying the count past the limit.

        Through `jit.play.fits`, which is the rule. Deciding legality here in Python beside the
        compiled one is two implementations of one rule.
        """
        rules = tariff.rules_of(self.size)
        return tuple(card for card in self.held
                     if kernel.fits(self.total, int(rank_of(card, self.size.suits)), rules))

    def would_award(self, card: int) -> tuple:
        """
        What laying `card` scores right now, as `(points, reason)`.

        Through the same `jit.play` primitives `lay` calls after it mutates, so a policy pricing a
        candidate and the kernel scoring the real thing cannot drift. Several awards collapse to
        their total with the highest-scoring reason named, because a policy ranks by points.

        **The go is included where it is provable and omitted where it is not.** A series closes on
        a go when neither seat can continue: this seat's half is known exactly from its own cards,
        and the opponent's half is known when `opponent_must_pass` holds. Where it does not, the go
        is left out rather than estimated -- version_5 omitted it unconditionally and said a policy
        wanting it "has to estimate it from `opponent_cards`, and calling that an estimate is the
        honest form". With a floor the common cases stop being an estimate.
        """
        if card not in self.legal():
            raise ValueError(f'{self.seat.name} cannot lay {card} onto a count of {self.total}')
        rules = tariff.rules_of(self.size)
        rank = int(rank_of(card, self.size.suits))
        after = self.total + int(value_of(rank, self.size.court))
        series = np.array(self.laid + (rank,), dtype=np.int64)
        block = np.zeros((tariff.MAX_AWARDS, 3), dtype=np.int64)
        n = int(kernel.award_for(series, len(series), after, rank, rules, block))

        points, reason, best = 0, '', 0
        for i in range(n):
            points += int(block[i, tariff.POINTS])
            if int(block[i, tariff.POINTS]) > best:
                best = int(block[i, tariff.POINTS])
                reason = tariff.PLAY_REASONS[int(block[i, tariff.REASON])]

        left = len(self.held) - 1
        if after == self.size.limit:
            return points + tariff.PER_LIMIT, 'limit'
        if left == 0 and self.opponent_cards == 0:
            return points + tariff.PER_GO, 'last card'
        mine_stuck = not any(kernel.fits(after, int(rank_of(one, self.size.suits)), rules)
                             for one in self.held if one != card)
        if mine_stuck and self._opponent_must_pass_at(after):
            return points + tariff.PER_GO, 'go'
        return points, reason

    def _opponent_must_pass_at(self, total: int) -> bool:
        """`opponent_must_pass`, asked about a count this seat has not reached yet."""
        if self.opponent_cards == 0:
            return True
        return self.opponent_floor >= self.size.limit - total

    def score(self, starter: int = None) -> int:
        """
        What this seat's hand counts at the show, over the cards it kept.

        `kept` rather than `held`: what a hand counts does not shrink as it is played out, and a
        policy asking what its show is worth is asking about the four cards it chose.
        """
        cut = self.starter if starter is None else starter
        if cut is None:
            raise ValueError('a show needs a starter')
        cards = np.array(sorted(self.kept), dtype=np.int64)
        counts, ranks = counting.scratch_of(self.size)
        return int(counting.score(cards, len(cards), cut,
                                  tariff.rules_of(self.size), counts, ranks, False))

    def unseen(self) -> tuple:
        """
        Every card this seat cannot account for: the deck less its own and everything public.

        What a belief is built over. It is a set of *cards* and carries no claim about which the
        opponent holds -- `floors` is the only thing here that says anything about that, and it says
        what they lack.
        """
        known = set(self.kept) | set(self.thrown) | set(self.gone)
        if self.starter is not None:
            known.add(self.starter)
        return tuple(card for card in range(self.size.deck) if card not in known)
