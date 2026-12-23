"""
The `Player` protocol (DESIGN.md §12.1).

One interface for every way a decision can be made: a solved policy, a heuristic, a random bot,
or a human blocking on GUI input. Everything then drives the same `game/driver.py`, so
spectating, playing and §11's ladder cannot diverge in their understanding of the rules. A
second implementation of cribbage inside the view layer is the standard way a project like this
rots.

Decisions are returned as *cards the player actually holds* — not as canonical indices — so
nothing downstream has to know about suit rotation. `stage1_discard/serving.py` does that
translation for solver-backed bots (§5.6).
"""
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from version_3.src.core import pegging


@dataclass(frozen=True)
class DiscardContext:
    """Everything a player may look at when choosing what to throw."""
    hand: tuple[int, ...]        # the six dealt cards
    is_dealer: bool              # whose crib it is
    scores: tuple[int, int]      # board position, indexed by seat
    target: int                  # points needed to win


@dataclass(frozen=True)
class PlayContext:
    """
    Everything a player may look at when choosing a card to peg.

    `hand` carries the whole position — count, pile, whose turn, who has said go — and
    `legal_plays()` gives the ranks that may be played. `own_cards` is the player's four kept
    cards *with suits*, which the pegging rules never need but a policy conditioning on flush
    information does (§9.4.3).

    `starter` is the cut. It scores nothing during pegging, so no policy here uses it — but it
    is face up on the table from the moment it is cut, so a human player is entitled to see it
    while choosing, and it is part of every hand they are about to count.
    """
    hand: pegging.PeggingHand
    own_cards: tuple[int, ...]
    scores: tuple[int, int]
    target: int
    starter: int = None

    @property
    def seat(self) -> int:
        return self.hand.to_act

    def legal_plays(self) -> list[int]:
        return self.hand.legal_plays()


@runtime_checkable
class Player(Protocol):
    """A decision maker. Implementations live in `src/baselines/` and in the GUI."""

    def discard(self, context: DiscardContext) -> tuple[int, int]:
        """Two of the six cards in `context.hand`, to go to the crib."""

    def play(self, context: PlayContext) -> int:
        """A rank from `context.legal_plays()`."""
