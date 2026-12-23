"""
The 120-120 play, as a game small enough to solve.

At 120-120 both players need one point, so the **first award ends the hand**. That collapses
cribbage to its play phase and nothing else — see README.md — and this module is that collapsed
game: hands are rank multisets, a move is a rank, and the first move that scores wins.

**Scoring is not re-described here.** `version_4.src.rules.pegging` owns pairs and runs, and this
calls it, memoised on the rank sequence. §7.4's rule is that a second description of the rules is
how they drift, and a prototype is not an excuse.

Three terminal conditions, and every line of play reaches one:

  * a lay scores  -> the player who laid it wins;
  * a player cannot lay -> the opponent takes the go, and wins;
  * all eight cards are down without scoring -> the eighth layer takes last card, and wins.

The second and third are the same rule: the opponent has nothing playable, so a point is conceded.
"""
from __future__ import annotations

from functools import lru_cache

from version_4.src.rules.cards import RANKS, SUITS, Card
from version_4.src.rules.pegging import FIFTEEN, MAX_COUNT, _pair_points, _run_points

#: pip value of each rank, by rank order
PIPS = tuple(rank.pips for rank in RANKS)

#: cards to build for the rules' scorers; suits are inert in the play, so any assignment does, and
#: a rank never appears more than four times in one series
_CARDS = [[Card(rank, suit) for suit in SUITS] for rank in RANKS]

PONE, DEALER = 0, 1
HELD = 4


@lru_cache(maxsize=None)
def lay_points(series: tuple[int, ...], rank: int) -> int:
    """
    What laying `rank` onto `series` scores, asked of the rules rather than reimplemented.

    `series` is the run of ranks laid since the last reset — which at 120-120 is every card so far,
    because a go and a 31 both score and would have ended the hand.
    """
    seen: dict[int, int] = {}
    cards = []
    for value in series + (rank,):
        cards.append(_CARDS[value][seen.get(value, 0)])
        seen[value] = seen.get(value, 0) + 1

    total = sum(card.pips for card in cards)
    points = _pair_points(tuple(cards)) + _run_points(tuple(cards))
    if total == FIFTEEN:
        points += 2
    if total == MAX_COUNT:
        points += 2
    return points


@lru_cache(maxsize=None)
def legal(hand: tuple[int, ...], count: int) -> tuple[int, ...]:
    """The distinct ranks in `hand` that still fit under thirty-one, ascending."""
    return tuple(sorted({rank for rank in hand if count + PIPS[rank] <= MAX_COUNT}))


def without(hand: tuple[int, ...], rank: int) -> tuple[int, ...]:
    """`hand` with one copy of `rank` removed."""
    out = list(hand)
    out.remove(rank)
    return tuple(out)


def winner(pone: tuple[int, ...], dealer: tuple[int, ...], choose) -> int:
    """
    Play the hand out and return who took the first point.

    Args:
        choose: `(seat, own hand, series, count) -> rank`, consulted only where the seat has a
            real choice. A single legal rank is not a decision and is played without asking.
    """
    hands = [tuple(sorted(pone)), tuple(sorted(dealer))]
    series: tuple[int, ...] = ()
    count = 0
    turn = PONE

    while True:
        options = legal(hands[turn], count)
        if not options:
            # cannot lay: the opponent laid last and takes the go, or last card
            return 1 - turn
        rank = options[0] if len(options) == 1 else choose(turn, hands[turn], series, count)
        if lay_points(series, rank):
            return turn
        hands[turn] = without(hands[turn], rank)
        series += (rank,)
        count += PIPS[rank]
        if not hands[1 - turn]:
            # the opponent is out of cards; whoever lays the last one takes it
            if not hands[turn]:
                return turn
            continue                       # same seat lays again, still unable to be answered
        turn = 1 - turn
