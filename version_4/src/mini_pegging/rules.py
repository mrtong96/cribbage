"""
Pegging, with the size of the game as a parameter (DESIGN.md §7.4).

§7.4 names the project's weakest testing ground: the components with **no v3 counterpart to test
against**. `δ_peg` is one of them. It is produced by a belief-tree best response with a pruning
threshold and a truncated holding population, and nothing anywhere in the stack says what the true
answer is — so a bug in the responder moves the number in a direction nobody can see.

This module is the first half of an oracle. Cribbage is far too large to solve exactly, but the
*game* is a family: shrink the ranks, the hand size and the count limit and it stays recognisably
pegging while becoming small enough to solve outright. Measured, a six-rank three-card game has
3,376 information sets and a five-rank four-card game has 7,858 — both trivial to enumerate, where
the real game is not.

**The reduction is what makes any of it mean anything.** At `CRIBBAGE` parameters this must
reproduce `rules/pegging.py` award for award, and `tests/mini/test_rules.py` checks it does on
random deals. Without that the toy games would be a *different* game and nothing measured on them
would transfer. It is the same discipline `kernel.py` is held to, for the same reason: this is a
second description of the rules and the only thing making that safe is a differential test.

**What is parameterized, and what is not.** The sizes move; the *structure* does not. A go still
pays one, reaching the limit exactly still pays two **instead of** the go, the player who did not
lay the last card still leads the next series, and runs still score longest-first over the last `k`
laid. Those are the rules §3.7 lists as the quiet failures, and a toy that simplified any of them
would validate the wrong thing.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb


@dataclass(frozen=True, slots=True)
class Game:
    """
    The size of a pegging game.

    `CRIBBAGE` is the real one; everything smaller exists to be solved exactly.
    """

    ranks: int = 13
    copies: int = 4
    hand: int = 4
    limit: int = 31
    #: the sum that scores on the way to `limit` — cribbage's fifteen
    target: int = 15
    #: pip values are capped here, which is what makes ten through king all worth ten
    cap: int = 10
    min_run: int = 3
    per_target: int = 2
    per_limit: int = 2
    per_pair: int = 2
    per_go: int = 1

    def pips(self, rank: int) -> int:
        return min(rank + 1, self.cap)

    @property
    def deck(self) -> tuple[int, ...]:
        return tuple(rank for rank in range(self.ranks) for _ in range(self.copies))

    @property
    def cards(self) -> int:
        return self.ranks * self.copies

    def ways(self, holding: tuple[int, ...], gone: tuple[int, ...] = ()) -> int:
        """
        How many physical deals produce this rank multiset, given `gone` already dealt.

        Suits never reach a pegging score, so a holding is a multiset of ranks — but the *chance*
        of being dealt one still depends on how many ways the cards could have been chosen, and a
        toy game that weighted holdings uniformly would not be the game it claims to shrink.
        """
        total = 1
        for rank in set(holding):
            left = self.copies - gone.count(rank)
            taken = holding.count(rank)
            if taken > left:
                return 0
            total *= comb(left, taken)
        return total


#: the real game — the parameters this module must reduce to exactly
CRIBBAGE = Game()


@dataclass(frozen=True, slots=True)
class State:
    """The play, mid-flight. Seats are 0 and 1; 0 leads, as the pone does."""

    hands: tuple[tuple[int, ...], tuple[int, ...]]
    series: tuple[int, ...] = ()
    total: int = 0
    turn: int = 0
    #: who laid the most recent card, or -1 at a fresh series
    last: int = -1
    #: who has been unable to play since the last reset — observable, and part of the key (§9.1)
    declined: tuple[bool, bool] = (False, False)

    @property
    def done(self) -> bool:
        return not self.hands[0] and not self.hands[1]


def legal(game: Game, state: State, seat: int = None) -> tuple[int, ...]:
    """The distinct ranks `seat` may lay without passing the limit."""
    seat = state.turn if seat is None else seat
    return tuple(sorted({rank for rank in state.hands[seat]
                         if state.total + game.pips(rank) <= game.limit}))


def score_lay(game: Game, series: tuple[int, ...], total: int) -> int:
    """
    Points for the card just laid, which is `series[-1]`.

    The same three terms as `rules.pegging`, in the same order: the target sum, pairs counted as
    pairs, then the **longest** run ending here — longest-first with an immediate return, which is
    what makes "longest wins" true rather than "first found wins" (§3.7).
    """
    points = game.per_target if total == game.target else 0

    rank = series[-1]
    same = 0
    for value in reversed(series):
        if value != rank:
            break
        same += 1
    if same >= 2:
        points += (same * (same - 1) // 2) * game.per_pair

    for size in range(len(series), game.min_run - 1, -1):
        window = series[-size:]
        if len(set(window)) == size and max(window) - min(window) == size - 1:
            points += size
            break
    return points


def play(game: Game, state: State, rank: int) -> tuple[State, tuple[tuple[int, int], ...]]:
    """
    Lay one card and resolve what the rules award, as `((seat, points), ...)` in rules order.

    Mirrors `rules.pegging.play`: score the lay, then close the series if the count reached the
    limit, if both hands are empty, or if neither player can go on — with the limit paying two
    **instead of** the go, and the player who did not lay last leading the next series unless they
    are out of cards.
    """
    seat = state.turn
    if rank not in legal(game, state, seat):
        raise ValueError(f'rank {rank} is not legal at count {state.total}')

    remaining = list(state.hands[seat])
    remaining.remove(rank)
    hands = ((tuple(remaining), state.hands[1]) if seat == 0
             else (state.hands[0], tuple(remaining)))
    series = state.series + (rank,)
    total = state.total + game.pips(rank)
    awards = [(seat, score_lay(game, series, total))] if score_lay(game, series, total) else []

    laid = State(hands, series, total, seat, seat, state.declined)

    if total == game.limit:
        awards.append((seat, game.per_limit))
        return (laid if laid.done else _reset(game, laid)), tuple(awards)
    if laid.done:
        awards.append((seat, game.per_go))
        return laid, tuple(awards)

    other = 1 - seat
    if legal(game, laid, other):
        return State(hands, series, total, other, seat, state.declined), tuple(awards)

    # they cannot follow: the decline is now public, and the series closes if we cannot either
    declined = tuple(True if index == other else flag
                     for index, flag in enumerate(state.declined))
    stalled = State(hands, series, total, seat, seat, declined)
    if legal(game, stalled, seat):
        return stalled, tuple(awards)
    awards.append((seat, game.per_go))
    return _reset(game, stalled), tuple(awards)


def _reset(game: Game, state: State) -> State:
    """Count back to zero; the player who did **not** lay last leads, unless they are out."""
    leader = 1 - state.last
    if not state.hands[leader]:
        leader = state.last
    return State(state.hands, (), 0, leader, -1, (False, False))


def advance(game: Game, state: State) -> tuple[State, tuple[tuple[int, int], ...]]:
    """
    Move past a seat that cannot play, without laying a card.

    Split out because a tree walk needs it as its own step: the turn passing, or the series
    closing, are transitions nobody chose.
    """
    seat = state.turn
    other = 1 - seat
    declined = tuple(True if index == seat else flag
                     for index, flag in enumerate(state.declined))
    if legal(game, state, other):
        return State(state.hands, state.series, state.total, other, state.last, declined), ()
    awards = ((state.last, game.per_go),) if state.last >= 0 else ()
    return _reset(game, State(state.hands, state.series, state.total, seat, state.last,
                              declined)), awards


def opening(game: Game, first: tuple[int, ...], second: tuple[int, ...]) -> State:
    """Seat 0 leads, as the pone does (§3.2)."""
    return State((tuple(sorted(first)), tuple(sorted(second))))


def deals(game: Game):
    """
    Every distinct pair of holdings, with the number of physical deals producing it.

    Exhaustive: this is what makes the oracle exact rather than sampled, and it is the term v4's
    own `δ_peg` truncates to 150 holdings a seat.
    """
    deck = game.deck
    for first in sorted(set(combinations(deck, game.hand))):
        left = list(deck)
        for card in first:
            left.remove(card)
        ways_first = game.ways(first)
        for second in sorted(set(combinations(tuple(left), game.hand))):
            weight = ways_first * game.ways(second, first)
            if weight:
                yield first, second, weight
