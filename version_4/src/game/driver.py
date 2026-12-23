"""
A whole game: hands until somebody reaches 121, with the deal alternating (DESIGN.md §3.1, §3.4).

This is where §7.2's third axis earns its keep. `Seat` says who deals *this hand* and flips every
hand; `Person` says who is sitting there and never changes. Scores belong to people, strategy
depends on seats, and v3 spent seven bugs on the consequences of storing both as `0`/`1`. Here the
mapping is one function, `_seating`, and it is the only place the two axes meet.

The driver records as it goes, because §7.5 puts the log on the must-rebuild list and a log
reconstructed afterwards from a result is not a log — it is a guess that happens to agree.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from version_4.src.game.player import Observer, Player
from version_4.src.rules.cards import DEALT, DECK, Card
from version_4.src.rules.hand import TARGET, Deal, HandResult, Scored, play_hand
from version_4.src.rules.pegging import PlayState
from version_4.src.rules.seats import Player as Person
from version_4.src.rules.seats import Seat

#: cards consumed by one hand: six each plus the starter
PER_HAND = DEALT * 2 + 1


@dataclass(frozen=True, slots=True)
class HandRecord:
    """
    Everything needed to re-derive one hand without the players that produced it (§7.3.4).

    The cards *and* the decisions: a log holding only the deal would need the policies back to
    mean anything, which is exactly the dependency a durable artifact must not have.
    """

    dealer: Person
    deal: Deal
    throws: dict[Seat, tuple[Card, ...]]
    plays: tuple[Card, ...]
    awards: tuple[Scored, ...]
    scores_after: dict[Person, int]


@dataclass(frozen=True, slots=True)
class GameRecord:
    """A finished game, and enough provenance to reproduce it (§7.3.2)."""

    hands: tuple[HandRecord, ...]
    scores: dict[Person, int]
    winner: Person | None
    first_dealer: Person
    seed: int | None = None

    @property
    def length(self) -> int:
        return len(self.hands)


def _seating(dealer: Person) -> dict[Seat, Person]:
    """
    The only place `Seat` and `Person` meet.

    One function rather than an inline expression, so that the mapping can be tested directly and
    so that a reader looking for "how does a person become a seat" finds exactly one answer.
    """
    return {Seat.DEALER: dealer, Seat.PONE: dealer.other}


def deal_from(rng: random.Random) -> Deal:
    """Shuffle and deal one hand: six each and a starter, all distinct by construction."""
    drawn = rng.sample(DECK, PER_HAND)
    return Deal(pone=tuple(drawn[:DEALT]),
                dealer=tuple(drawn[DEALT:DEALT * 2]),
                starter=drawn[-1])


def play_game(
    players: dict[Person, Player],
    first_dealer: Person = Person.FIRST,
    seed: int | None = None,
    target: int = TARGET,
    max_hands: int = 200,
    start: dict[Person, int] | None = None,
) -> GameRecord:
    """
    Play until somebody wins, recording every hand.

    Args:
        first_dealer: who deals the opening hand. A parameter rather than a coin flip because
            §11.2.1's paired games swap exactly this and nothing else, and a driver that decided
            it internally could not be paired.
        seed: recorded in the result, so the deals are re-derivable (§7.3.4).
        max_hands: a guard, not a rule. §5.3 proves every hand scores at least one point, so a
            game must terminate; if this ever trips, that proof is wrong and the loop would
            otherwise hang.
        start: the score to open at, or `None` for nil-nil. **This is how an endgame claim gets
            measured at all.** A model solved for one board is judged by the games played *at*
            that board, and reaching the extreme corner from nil-nil takes about two thousand
            hands (the top three boards hold 0.049% of the hand-boundary occupancy), so a full
            game is the wrong instrument for it entirely.
    """
    rng = random.Random(seed)
    scores = dict(start) if start else {person: 0 for person in Person}
    if any(score >= target for score in scores.values()):
        raise ValueError(f'{scores} is already a won game, so there is nothing to play')
    dealer = first_dealer
    hands: list[HandRecord] = []

    for _ in range(max_hands):
        deal = deal_from(rng)
        seats = _seating(dealer)
        record = _play_one(deal, seats, players, scores, target)
        hands.append(record)
        scores = record.scores_after
        if any(score >= target for score in scores.values()):
            winner = max(scores, key=scores.get)
            return GameRecord(tuple(hands), scores, winner, first_dealer, seed)
        dealer = dealer.other                      # §3.1: the deal alternates every hand

    raise RuntimeError(
        f'no winner after {max_hands} hands, which contradicts §5.3 — every hand scores at '
        f'least one point, so the total is strictly increasing and a game must end'
    )


def _play_one(
    deal: Deal,
    seats: dict[Seat, Person],
    players: dict[Person, Player],
    scores: dict[Person, int],
    target: int,
) -> HandRecord:
    """Play one hand and capture the decisions, not merely the outcome."""
    # a player that asked to see the board gets it before it is asked anything (§8.1.2). Optional
    # by design: the great majority of policies do not want it and must not have to accept it.
    for seat, person in seats.items():
        player = players[person]
        if isinstance(player, Observer):
            player.observe(seat, scores[person], scores[seats[seat.other]])

    throws: dict[Seat, tuple[Card, ...]] = {}
    plays: list[Card] = []

    def discard(seat: Seat, six: tuple[Card, ...]) -> tuple[Card, ...]:
        chosen = tuple(players[seats[seat]].discard(seat, six))
        throws[seat] = chosen
        return chosen

    def choose(seat: Seat, state: PlayState) -> Card:
        chosen = players[seats[seat]].play(seat, state)
        plays.append(chosen)
        return chosen

    before = {seat: scores[person] for seat, person in seats.items()}
    result: HandResult = play_hand(deal, discard, choose, scores=before, target=target)
    after = {person: result.scores[seat] for seat, person in seats.items()}

    return HandRecord(
        dealer=seats[Seat.DEALER],
        deal=deal,
        throws=dict(throws),
        plays=tuple(plays),
        awards=result.awards,
        scores_after=after,
    )
