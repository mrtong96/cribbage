"""
Reviewing a game that has already been played (DESIGN.md §12.7, §13.2).

**Post-game review is the product.** In-game review is a debugging affordance and is allowed to be
slow; what a learner actually uses is a finished game, replayed, with every decision priced. So the
trainer reads a `GameRecord` rather than sitting inside a live driver, which is what makes any
reviewed hand reproducible and is why the log carries §6.7's provenance rules -- a log that cannot
be replayed against the model that produced it is a record of an argument nobody can re-run.

**The replay drives the same rules the game did.** `game.log.replay` already re-runs a record from
its own decisions to check that the rules reproduce the awards; this is that loop with an advisor
attached, so a review is priced against the position that actually occurred rather than against a
reconstruction of it. The decisions come from the record and the advisor only observes -- §13.2's
wrapper delegates untouched, and here there is nothing to delegate to but history.

**The advisor is built per hand, because the board moves.** A game passes about 9.08 hand
boundaries (§9.6) and a board-aware model is a different model at each of them: a different `G`, a
different exploitability, and possibly a different answer to whether that board was swept at all.
So this takes a factory rather than an advisor, and `advise.standing` is what a factory should
consult to fill in §12.5's doubt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from version_5.src.game.log import GameRecord
from version_5.src.rules import hand as rules_hand
from version_5.src.rules.seats import SEAT_SLOTS, Player, Seat, seating
from version_5.src.trainer.review import Reviewing, given_up, totals


class Recorded:
    """
    A player that replays what somebody already did.

    Not a policy: it answers from the record and has no opinion. That is what lets §13.2's wrapper
    price a human's game, a bot's game or a logged game through one path -- the thing being
    reviewed is a *decision*, and where it came from is not the reviewer's business.
    """

    __slots__ = ('thrown', 'order')

    def __init__(self, thrown, laid):
        self.thrown = thrown
        self.order = list(laid)

    def reseed(self, seed):
        return self

    def discard(self, state):
        return self.thrown[state.seat]

    def choose(self, state):
        """The next recorded card, which by construction is legal for whoever is to act."""
        return self.order.pop(0)


@dataclass(frozen=True, slots=True)
class Hand:
    """One reviewed hand: where it was played from, and what each decision cost."""

    index: int
    board: dict
    dealer: Player
    reviews: tuple
    unpriced: int = 0
    forced: int = 0

    @property
    def mistakes(self) -> tuple:
        return tuple(one for one in self.reviews if one.reportable())

    def __repr__(self) -> str:
        return (f'<hand {self.index} from {dict(self.board)}: {len(self.reviews)} priced, '
                f'{len(self.mistakes)} worth reporting>')


@dataclass(frozen=True, slots=True)
class Session:
    """A whole reviewed game, hand by hand."""

    hands: tuple
    record: GameRecord
    seat: Player | None = None

    @property
    def reviews(self) -> list:
        return [one for hand in self.hands for one in hand.reviews]

    @property
    def mistakes(self) -> list:
        return [one for hand in self.hands for one in hand.mistakes]

    def total(self) -> tuple[float, float]:
        """
        What was given up over the whole game, in both units.

        Costs add over decisions (§12.1), which is the same decomposition `epsilon` uses -- and the
        reason §13.2 records one term per decision rather than one per hand. `review.totals` owns
        the rule for the decisions no solved board reached, and `reached` says how many that was.
        """
        win, points, _ = totals(self.reviews)
        return win, points

    @property
    def reached(self) -> int:
        """
        How many decisions the win column reaches.

        **A session over a partly swept lattice is the ordinary case, not the exceptional one**, so
        this is part of the report rather than a diagnostic: `W` is the accurate unit (§12.4) and a
        total in it means nothing without the set of decisions it ran over.
        """
        return totals(self.reviews)[2]

    def worst(self, most: int = 5) -> list:
        """The decisions that cost the most, which is what a review screen opens on."""
        return sorted(self.mistakes, key=lambda one: -one.given_up())[:most]

    def __repr__(self) -> str:
        return (f'<session over {len(self.hands)} hands: {len(self.reviews)} priced, '
                f'{len(self.mistakes)} worth reporting, {given_up(self.reviews)}>')


def review_game(record: GameRecord, advisor_for, seat: Player = None) -> Session:
    """
    Replay a logged game and price every decision in it.

    `advisor_for(board, dealer)` returns the advisor for one hand, where `board` is
    `(pone score, dealer score)` **by seat for that hand** -- not by player, because the deal
    alternates and the pone of one hand is the dealer of the next (§5.6). Getting that join wrong
    is §4.3's seat/role confusion, and here it would price every second hand at the transpose of
    the board it was played from.

    `seat` reviews one player's decisions only, which is what a learner wants; `None` reviews both,
    which is what a debugger wants.
    """
    size = record.size
    running = dict(record.opening)
    out = []

    for at, original in enumerate(record.hands):
        seats = seating(original.dealer)
        board = {one: running[seats[one]] for one in SEAT_SLOTS}
        advisor = advisor_for((board[Seat.PONE], board[Seat.DEALER]), original.dealer)

        player = Recorded(original.thrown, original.laid)
        watched = Reviewing(player, advisor)
        # one wrapper, and the seats it is not reviewing answer from the record unwrapped -- so a
        # single-seat review costs a fraction of a both-seats one, which matters when the play is
        # sampled at a few hundred rollouts a decision (§12.6)
        asked = {one: (watched if seat is None or seats[one] is seat else player)
                 for one in SEAT_SLOTS}

        rules_hand.play(original.deal, board, size,
                        lambda state: asked[state.seat].discard(state),
                        lambda state: asked[state.seat].choose(state))
        out.append(Hand(at, board, original.dealer, tuple(watched.reviews),
                        watched.unpriced, watched.forced))
        running = dict(original.scores_after)

    return Session(tuple(out), record, seat)
