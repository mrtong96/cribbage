"""
One hand, start to finish, stopping the instant someone reaches 121 (DESIGN.md §3.4).

That stopping rule is what makes v4 a different problem from v3, and §3.7 records it as the one
rule with **no v3 counterpart to test against**: v3 never needed a hand to stop mid-count, because
its objective did not care who crossed first.

So this module is built around an **award stream** rather than a total. Points are yielded one at
a time in the order the rules give them — heels, the play, the pone's show, the dealer's show, the
crib — and the caller stops consuming the moment a score reaches the target. A version that summed
each phase and applied it at the end would be correct for v3 and wrong here, and would be wrong in
exactly the region v4 exists to model.

The ordering is also why `Phase` lives here: it is the third component of §4.1's within-hand state
`H`, and the reason a pone who pegs out wins before the dealer counts a 24-hand.
"""
from __future__ import annotations

import enum
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from version_4.src.rules.cards import DEALT, KEPT, Card, Rank
from version_4.src.rules.pegging import PlayState, opening_state, play
from version_4.src.rules.scoring import score_show
from version_4.src.rules.seats import Seat

#: first to reach or exceed this wins, immediately (§3.4)
TARGET = 121

#: two to the dealer when the starter is a Jack (§3.1)
PER_HEELS = 2

#: how many each player throws to the crib
THROWN = DEALT - KEPT


class Phase(enum.Enum):
    """
    Where in a hand an award came from — and the order they are awarded in.

    Declaration order is rules order, which `Phase` is relied upon to preserve: the pone counts
    before the dealer, and the crib comes last.
    """

    HEELS = 'heels'
    PLAY = 'play'
    PONE_SHOW = 'pone show'
    DEALER_SHOW = 'dealer show'
    CRIB = 'crib'


@dataclass(frozen=True, slots=True)
class Scored:
    """One award, tagged with the phase that produced it."""

    seat: Seat
    points: int
    phase: Phase
    detail: str

    def __repr__(self) -> str:
        return f'{self.seat.name} +{self.points} ({self.phase.value}: {self.detail})'


@dataclass(frozen=True, slots=True)
class Deal:
    """The cards for one hand, fixed before any decision is taken."""

    pone: tuple[Card, ...]
    dealer: tuple[Card, ...]
    starter: Card

    def __post_init__(self) -> None:
        if len(self.pone) != DEALT or len(self.dealer) != DEALT:
            raise ValueError(f'each player is dealt {DEALT} cards')
        every = (*self.pone, *self.dealer, self.starter)
        if len(set(every)) != len(every):
            raise ValueError('a card was dealt twice')


@dataclass(frozen=True, slots=True)
class HandResult:
    """What a hand did: the awards that were actually made, and where the scores ended."""

    awards: tuple[Scored, ...]
    scores: dict[Seat, int]
    winner: Seat | None

    @property
    def gained(self) -> dict[Seat, int]:
        return {seat: sum(a.points for a in self.awards if a.seat is seat) for seat in Seat}


Discard = Callable[[Seat, tuple[Card, ...]], tuple[Card, ...]]
Choose = Callable[[Seat, PlayState], Card]


def _keep(seat: Seat, six: tuple[Card, ...], discard: Discard):
    """Apply a discard decision and check it was one the player could actually make."""
    thrown = tuple(discard(seat, six))
    if len(thrown) != THROWN:
        raise ValueError(f'{seat.name} must throw {THROWN} cards, not {len(thrown)}')
    remaining = list(six)
    for item in thrown:
        if item not in remaining:
            raise ValueError(f'{seat.name} cannot throw {item}: not held')
        remaining.remove(item)
    return tuple(remaining), thrown


def _show_awards(seat: Seat, held, starter: Card, phase: Phase, is_crib: bool = False):
    """One award per scoring source, so a review can say *why* (§13)."""
    score = score_show(held, starter, is_crib=is_crib)
    for detail in ('fifteens', 'pairs', 'runs', 'flush', 'nobs'):
        points = getattr(score, detail)
        if points:
            yield Scored(seat, points, phase, detail)


def award_stream(deal: Deal, discard: Discard, choose: Choose) -> Iterator[Scored]:
    """
    Every award a hand *would* produce, in rules order, lazily.

    Lazily is the point: the caller stops pulling the moment someone crosses the target, so awards
    that a real game would never reach are never computed. That is §3.4 expressed as control flow
    rather than as a check bolted on afterwards.
    """
    pone_keep, pone_throw = _keep(Seat.PONE, deal.pone, discard)
    dealer_keep, dealer_throw = _keep(Seat.DEALER, deal.dealer, discard)
    crib = (*pone_throw, *dealer_throw)

    # 1. the cut
    if deal.starter.rank is Rank.JACK:
        yield Scored(Seat.DEALER, PER_HEELS, Phase.HEELS, 'his heels')

    # 2. the play
    state = opening_state(pone_keep, dealer_keep)
    while not state.is_done:
        chosen = choose(state.turn, state)
        state, awards = play(state, chosen)
        for award in awards:
            yield Scored(award.seat, award.points, Phase.PLAY, award.reason.value)

    # 3. the show, pone first, then the dealer, then the dealer's crib (§3.3)
    yield from _show_awards(Seat.PONE, pone_keep, deal.starter, Phase.PONE_SHOW)
    yield from _show_awards(Seat.DEALER, dealer_keep, deal.starter, Phase.DEALER_SHOW)
    yield from _show_awards(Seat.DEALER, crib, deal.starter, Phase.CRIB, is_crib=True)


def play_hand(
    deal: Deal,
    discard: Discard,
    choose: Choose,
    scores: dict[Seat, int] | None = None,
    target: int = TARGET,
) -> HandResult:
    """
    Play one hand from the given scores, stopping the moment a player reaches the target.

    Args:
        scores: the board as the hand begins. Defaults to nil–nil.
        target: 121 in every real game; parameterized so tests can put a player one point away
            without constructing a hundred-point history.
    """
    running = dict(scores or {seat: 0 for seat in Seat})
    made: list[Scored] = []
    for award in award_stream(deal, discard, choose):
        running[award.seat] += award.points
        made.append(award)
        if running[award.seat] >= target:
            return HandResult(tuple(made), running, award.seat)
    return HandResult(tuple(made), running, None)
