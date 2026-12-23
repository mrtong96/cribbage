"""
The play (DESIGN.md §3.2), which is where §3.7's quiet failures concentrate.

Three of them live in this module, and each is marked at the line that implements it:

  * **31 pays 2 *instead of* the go's 1**, not as well as it;
  * **the player who did not lay the last card leads the next series** after a reset;
  * **runs are order-insensitive over the last `k`**, longest wins, and an intervening card that
    does not fit breaks the sequence.

Awards are emitted **incrementally**, one at a time and in the order the rules give them, because
§3.4 says a game stops the instant someone reaches 121 — mid-series, mid-hand. A phase that
returned a total at the end could not express that, and it is the one rule with no v3 counterpart
to check against.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, replace

from version_4.src.rules.cards import Card
from version_4.src.rules.seats import Seat

#: the running count may never exceed this
MAX_COUNT = 31

#: the count that pays two on the way past
FIFTEEN = 15

#: the shortest sequence that scores as a run
MIN_RUN = 3

PER_FIFTEEN = 2
PER_THIRTY_ONE = 2
PER_PAIR = 2
PER_GO = 1


class Reason(enum.Enum):
    """
    Why points were awarded, in the vocabulary a review reads back (§13).

    `GO` and `LAST_CARD` are the same mechanism seen at different moments — the last player able
    to lay takes a point — and they are named apart only because a learner distinguishes them.
    Neither is ever awarded alongside `THIRTY_ONE`.
    """

    FIFTEEN = 'fifteen'
    THIRTY_ONE = 'thirty-one'
    PAIR = 'pair'
    RUN = 'run'
    GO = 'go'
    LAST_CARD = 'last card'


@dataclass(frozen=True, slots=True)
class Award:
    """One scoring event: who, how many, and why."""

    seat: Seat
    points: int
    reason: Reason

    def __repr__(self) -> str:
        return f'{self.seat.name} +{self.points} ({self.reason.value})'


def _pair_points(series: tuple[Card, ...]) -> int:
    """
    Two for a pair, six for a third, twelve for a fourth — counted as pairs, not special-cased.

    Only the cards at the tail of the current series count, so a matching rank separated by
    another card scores nothing.
    """
    if len(series) < 2:
        return 0
    rank = series[-1].rank
    run = 0
    for item in reversed(series):
        if item.rank is not rank:
            break
        run += 1
    return (run * (run - 1) // 2) * PER_PAIR if run >= 2 else 0


def _run_points(series: tuple[Card, ...]) -> int:
    """
    The longest run of three or more ending at the card just laid, in any order.

    §3.7's third quiet failure. The last `k` cards must be **distinct** ranks forming a
    consecutive block; a repeat breaks the sequence rather than extending it, and the *longest*
    qualifying `k` is what scores. Checking longest-first and returning immediately is what makes
    "longest wins" true rather than "first found wins".
    """
    for size in range(len(series), MIN_RUN - 1, -1):
        window = series[-size:]
        orders = {item.rank.order for item in window}
        if len(orders) == size and max(orders) - min(orders) == size - 1:
            return size
    return 0


@dataclass(frozen=True, slots=True)
class PlayState:
    """
    The play, mid-flight.

    Immutable: every transition returns a new state, so a solver can branch without copying by
    hand and a log can replay by re-applying moves (§7.3.4).
    """

    hands: dict[Seat, tuple[Card, ...]]
    #: cards laid since the last reset — the only ones pairs and runs may see
    series: tuple[Card, ...] = ()
    total: int = 0
    turn: Seat = Seat.PONE
    #: who laid the most recent card; takes the go or last-card point
    last_player: Seat | None = None

    @property
    def is_done(self) -> bool:
        return not any(self.hands.values())

    def legal_plays(self, seat: Seat | None = None) -> tuple[Card, ...]:
        """Cards that seat can lay without taking the count past 31."""
        seat = self.turn if seat is None else seat
        room = MAX_COUNT - self.total
        return tuple(c for c in self.hands[seat] if c.pips <= room)

    def anyone_can_play(self) -> bool:
        return any(self.legal_plays(seat) for seat in Seat)


def _without(hands: dict[Seat, tuple[Card, ...]], seat: Seat, played: Card):
    remaining = list(hands[seat])
    remaining.remove(played)
    return {**hands, seat: tuple(remaining)}


def play(state: PlayState, chosen: Card) -> tuple[PlayState, tuple[Award, ...]]:
    """
    Lay one card, and resolve whatever the rules award because of it.

    Returns the new state and the awards **in rules order**, so a caller checking for 121 after
    each one stops at the right moment (§3.4).
    """
    seat = state.turn
    if chosen not in state.legal_plays(seat):
        raise ValueError(f'{chosen} is not a legal play at count {state.total}')

    series = (*state.series, chosen)
    total = state.total + chosen.pips
    awards: list[Award] = []

    if total == FIFTEEN:
        awards.append(Award(seat, PER_FIFTEEN, Reason.FIFTEEN))
    pairs = _pair_points(series)
    if pairs:
        awards.append(Award(seat, pairs, Reason.PAIR))
    runs = _run_points(series)
    if runs:
        awards.append(Award(seat, runs, Reason.RUN))

    state = PlayState(
        hands=_without(state.hands, seat, chosen),
        series=series,
        total=total,
        turn=seat,
        last_player=seat,
    )

    closing, closed = _close_if_over(state)
    return closing, (*awards, *closed)


def _close_if_over(state: PlayState) -> tuple[PlayState, tuple[Award, ...]]:
    """
    Decide whether the series ends here, and award the point that ends it.

    **31 pays two instead of the go's one**, never both — §3.7's second quiet failure, and the
    single most common way to over-award during the play.
    """
    if state.total == MAX_COUNT:
        award = Award(state.last_player, PER_THIRTY_ONE, Reason.THIRTY_ONE)
    elif state.is_done:
        award = Award(state.last_player, PER_GO, Reason.LAST_CARD)
    elif not state.anyone_can_play():
        award = Award(state.last_player, PER_GO, Reason.GO)
    else:
        return replace(state, turn=_next_turn(state)), ()

    if state.is_done:
        return state, (award,)
    return _reset(state), (award,)


def _next_turn(state: PlayState) -> Seat:
    """
    The opponent, unless they cannot play — in which case the same player continues.

    A player with no legal card says *go* and the other keeps laying while able; this is that
    rule, without needing "go" to be an action anyone submits.
    """
    opponent = state.turn.other
    return opponent if state.legal_plays(opponent) else state.turn


def _reset(state: PlayState) -> PlayState:
    """
    Count back to zero, and **the player who did not lay the last card leads**.

    §3.7's second half. Getting this backwards hands the lead to the wrong seat for the rest of
    the hand, which changes who is forced to break up their holding — a strategic difference that
    no total-points check would catch.

    Unless that player has no cards left, in which case the other one simply carries on. This
    happens whenever one hand empties first and the other keeps laying until it cannot: the go
    goes to the player still holding, and the lead would otherwise pass to an empty hand. The
    count is back to zero here, so "can lead" is exactly "has a card".
    """
    leader = state.last_player.other
    if not state.hands[leader]:
        leader = state.last_player
    return PlayState(hands=state.hands, series=(), total=0, turn=leader, last_player=None)


def opening_state(pone: tuple[Card, ...], dealer: tuple[Card, ...]) -> PlayState:
    """The play begins with the pone leading (§3.2)."""
    return PlayState(hands={Seat.PONE: pone, Seat.DEALER: dealer}, turn=Seat.PONE)
