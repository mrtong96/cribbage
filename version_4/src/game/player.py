"""
What a player has to be able to do (DESIGN.md §11.1).

Deliberately the smallest possible surface: two decisions, no state, no identity. A player is
asked what to throw and what to lay, and nothing else — which is what lets the same protocol carry
a heuristic, a solved policy and a replay of somebody else's recorded choices.

Note what is **not** here. There is no `best()` and no argmax accessor: §11.1 makes serving part
of the policy so that v3's argmax/serving disagreement is unrepresentable rather than merely
discouraged, and a protocol that offered a deterministic shortcut would put it straight back.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from version_4.src.rules.cards import Card
from version_4.src.rules.pegging import PlayState
from version_4.src.rules.seats import Seat


@runtime_checkable
class Player(Protocol):
    """
    A cribbage player.

    Both methods receive the `Seat` the decision is being made from rather than any notion of
    which person is playing: strategy depends on whether you deal this hand, not on who you are
    (§7.2). The driver owns the mapping from person to seat and never leaks it here.
    """

    def discard(self, seat: Seat, six: tuple[Card, ...]) -> tuple[Card, ...]:
        """Choose two of six to throw to the crib (§3.1)."""

    def play(self, seat: Seat, state: PlayState) -> Card:
        """Choose a card to lay. Must be one of `state.legal_plays(seat)` (§3.2)."""


@runtime_checkable
class Observer(Protocol):
    """
    A player that needs the board before it decides (§8.1.2).

    `Player` is deliberately stateless — two decisions, no identity — and a policy that prices
    against `W` needs something that surface does not carry: the score. It arrives through this
    **separate, optional** protocol rather than by widening `discard`, so the rules engine stays
    ignorant of why anyone wanted it (§7.2) and every existing player keeps working untouched.

    The driver calls this once per hand, per seat, before any decision is asked for.
    """

    def observe(self, seat: Seat, mine: int, theirs: int) -> None:
        """Told the scores as the hand begins, from this seat's own side."""


class Scripted:
    """
    A player that replays decisions from a list, used by the log's replay path (§7.3.4).

    Exists so that a recorded game can be re-derived **without the policies that produced it** —
    the property that makes a log a durable artifact rather than a cache of one session. If a
    scripted run falls off the end of its list, the recording and the rules have disagreed, and
    that raises rather than improvising.
    """

    def __init__(self, throws: dict[Seat, tuple[Card, ...]], plays: list[Card]):
        self._throws = throws
        self._plays = list(plays)

    def discard(self, seat: Seat, six: tuple[Card, ...]) -> tuple[Card, ...]:
        return self._throws[seat]

    def play(self, seat: Seat, state: PlayState) -> Card:
        if not self._plays:
            raise ValueError('the recording ran out of plays before the hand ended')
        return self._plays.pop(0)

    @property
    def exhausted(self) -> bool:
        return not self._plays
