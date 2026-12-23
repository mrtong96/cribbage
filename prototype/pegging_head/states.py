"""
The public state after k lays, and the holdings that can sit behind it.

Both the table and the solver index on this, so it is enumerated once here rather than twice.

**A go can happen inside a four-lay window.** A two-ply window cannot produce one -- after one lay
the count is at most ten, so the answer is always playable -- and `table.py` was right to assume
strict alternation. Four lays reach thirty, and a seat holding no ace is then stuck. Played out under
`solved+pegging`, **11.5% of hands see a go inside the first four lays and 4.1% finish the window
3-1 rather than 2-2**. An enumeration that alternated would be silently missing those, so the walk
branches on the go and the holdings behind it are constrained afterwards.

**Two different keys, deliberately.** What a position is *worth* depends on the series, the count,
whose turn it is and whether a go is outstanding -- not on which cards got there. What is
*reachable* depends on exactly that. Separating them keeps the table from carrying duplicate rows
whose values are equal by construction:

  * `Value` -- what `tail.touched` needs. The table is indexed by this.
  * `Route` -- a way of arriving at one, carrying what each seat laid and any go it said. The joint
    over holdings is built from these.

**Variant F: the flush bit rides with the holding.** A flush is four cards of one suit, so a flushed
keep has four distinct ranks and so does every remainder of it. That makes the holding space
`ranks + C(13, left)` -- 169 for two cards, not 182 -- and the bit never changes during the hand,
which is why it is part of the holding rather than a per-ply dimension. `kernel.pack` carries the
acting seat's own flush bit, so a frozen tail that ignored it would not be `solved+pegging`.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations, combinations_with_replacement

import numpy as np

from prototype.pegging_head import tail
from version_4.src.rules.cards import RANKS

NUM_RANKS = len(RANKS)
KEPT = 4
PIPS = np.array(tail.PIPS)


class Value:
    """What the tail value depends on, and nothing else. One of these is one row of the table."""

    __slots__ = ('series', 'count', 'turn', 'last', 'said_go', 'left')

    def __init__(self, series, count, turn, last, said_go, left):
        self.series = series
        self.count = count
        self.turn = turn
        self.last = last
        self.said_go = said_go
        self.left = left

    def key(self):
        return (self.series, self.count, self.turn, self.last, self.said_go, self.left)

    def shape(self) -> tuple[int, int]:
        return (len(holdings(self.left[0])), len(holdings(self.left[1])))

    def __repr__(self):
        return (f'Value(series={self.series}, count={self.count}, turn={self.turn}, '
                f'last={self.last}, said_go={self.said_go}, left={self.left})')


class Route:
    """
    One way of reaching a `Value`: what each seat laid, in order, and where it was stuck.

    `blocked` holds `(seat, ceiling, laid_so_far, stuck)` for every fork the go rule forced -- at
    that moment the seat either held nothing of `ceiling` pips or fewer (`stuck`) or provably held
    something (`not stuck`), and it had laid `laid_so_far` cards. The holding it had then is its
    final holding plus whatever it laid after, which is why the count is kept as well as the ceiling.

    **Both signs are needed.** When one seat says go the other either can play on or cannot, and
    those are different continuations. Recording only the stuck side would let the same holdings
    count under both, which is the sort of double count that shows up as a plausible wrong number
    rather than an error.
    """

    __slots__ = ('value', 'laid', 'blocked')

    def __init__(self, value: Value, laid, blocked):
        self.value = value
        self.laid = laid
        self.blocked = blocked

    def key(self):
        return (self.value.key(), self.laid, self.blocked)


@lru_cache(maxsize=None)
def holdings(left: int) -> tuple[tuple[tuple[int, ...], int], ...]:
    """
    Every `(ranks, flush)` a seat can hold with `left` cards, in a fixed order.

    The flushed half is the *distinct*-rank subset: four cards of one suit cannot repeat a rank, so
    neither can what is left of them.
    """
    plain = [(hand, 0) for hand in combinations_with_replacement(range(NUM_RANKS), left)]
    flushed = [(hand, 1) for hand in combinations(range(NUM_RANKS), left)]
    return tuple(plain + flushed)


@lru_cache(maxsize=None)
def holding_index(left: int) -> dict[tuple[tuple[int, ...], int], int]:
    return {hand: index for index, hand in enumerate(holdings(left))}


@lru_cache(maxsize=None)
def counts(left: int) -> np.ndarray:
    """`[holding, rank]` of how many of each rank the holding has. Feasibility is built from this."""
    out = np.zeros((len(holdings(left)), NUM_RANKS), dtype=np.int16)
    for index, (ranks, _) in enumerate(holdings(left)):
        for rank in ranks:
            out[index, rank] += 1
    return out


@lru_cache(maxsize=None)
def distinct(left: int) -> np.ndarray:
    """Whether each holding could belong to a flush -- no rank repeated within it."""
    return np.array([len(set(ranks)) == len(ranks) for ranks, _ in holdings(left)])


@lru_cache(maxsize=None)
def flushed(left: int) -> np.ndarray:
    return np.array([bool(flag) for _, flag in holdings(left)])


def walk(depth: int) -> list[Route]:
    """
    Every way of putting `depth` cards on the table, with the go and the thirty-one reset.

    A go is not a lay, so it does not advance the depth -- what is counted here is cards down. The
    walk cannot know whether a seat is really stuck, because that is private, so it branches both
    ways and leaves the holdings to rule the impossible ones out.
    """
    start = Route(Value((), 0, 0, -1, 0, (KEPT, KEPT)), ((), ()), ())
    live = {start.key(): start}
    for _ in range(depth):
        settled = _drain(live)
        nxt: dict = {}
        for route in settled.values():
            state, laid = route.value, route.laid
            turn = state.turn
            for rank in range(NUM_RANKS):
                total = state.count + tail.PIPS[rank]
                if total > tail.MAX_COUNT:
                    continue
                if (Counter(laid[0]) + Counter(laid[1]))[rank] >= 4:
                    continue
                after = list(laid)
                after[turn] = laid[turn] + (rank,)
                left = (KEPT - len(after[0]), KEPT - len(after[1]))
                if total == tail.MAX_COUNT:
                    # thirty-one closes the series; whoever can still lay opens the next one
                    nxt_turn = 1 - turn if left[1 - turn] else turn
                    made = Value((), 0, nxt_turn, -1, 0, left)
                else:
                    made = Value(state.series + (rank,), total, 1 - turn, turn, state.said_go, left)
                route_next = Route(made, (after[0], after[1]), route.blocked)
                nxt[route_next.key()] = route_next
        live = nxt
    return list(_drain(live).values())


MOST_PIPS = max(tail.PIPS)


def _drain(live: dict) -> dict:
    """
    Follow every go transition to a fixpoint, so what comes back is always a seat about to lay.

    A go moves no card, so it cannot be counted as a ply; but it does change whose turn it is and
    what the acting seat knows. Both branches are generated -- the other seat plays on, or neither
    can -- because which applies depends on cards this function cannot see.

    **The fixpoint terminates because a go needs a high count.** Every rank is ten pips or fewer, so
    a seat with cards in hand can only be stuck when the ceiling is under ten, that is past a count
    of twenty-one. Closing a series resets the count to zero, so the branch cannot fire again from
    what it produced. An earlier version tested the wrong bound, re-blocked its own reset states and
    grew without limit.
    """
    out = dict(live)
    frontier = list(live.values())
    while frontier:
        grew = []
        for route in frontier:
            state, laid = route.value, route.laid
            turn = state.turn
            ceiling = tail.MAX_COUNT - state.count
            if state.left[turn] == 0 or ceiling >= MOST_PIPS:
                continue                       # nothing to be stuck with, or everything plays
            if any(seat == turn and bound == ceiling and not stuck
                   for seat, bound, _, stuck in route.blocked):
                continue                       # already established this seat can play here
            mark = route.blocked + ((turn, ceiling, len(laid[turn]), True),)

            def add(made):
                if made.key() not in out:
                    out[made.key()] = made
                    grew.append(made)

            if state.left[1 - turn]:
                # they say go and the other plays on, which means the other is *not* stuck
                add(Route(Value(state.series, state.count, 1 - turn, state.last, 1, state.left),
                          laid, mark + ((1 - turn, ceiling, len(laid[1 - turn]), False),)))
                both = mark + ((1 - turn, ceiling, len(laid[1 - turn]), True),)
            else:
                both = mark

            if state.left[0] or state.left[1]:
                # neither can go on: the go is paid to whoever laid last and the series closes
                last = state.last
                nxt = 1 - last if last >= 0 and state.left[1 - last] else max(last, turn)
                if state.left[nxt] == 0:
                    nxt = 1 - nxt
                add(Route(Value((), 0, nxt, -1, 0, state.left), laid, both))
        frontier = grew
    return {key: route for key, route in out.items()
            if route.value.left[route.value.turn] > 0}


@lru_cache(maxsize=None)
def reachable(laid, blocked, left) -> np.ndarray:
    """
    `[pone holding, dealer holding]` of whether one deal could have produced this position.

    Three things have to hold at once, and the middle one is why this is not just a card count:

    * eight cards come out of a deck with four of each rank;
    * a seat that said go held nothing playable *at that moment*, which is its final holding plus
      whatever it laid afterwards -- so the go constrains a hand that no longer exists;
    * a flushed seat holds four cards of one suit, so every rank in its keep is distinct.

    Two flushed seats need no further check. If they share a rank they are in different suits, and
    if they do not, both flushes fit in the deck.
    """
    rows, cols = counts(left[0]), counts(left[1])
    laid_counts = np.zeros(NUM_RANKS, dtype=np.int16)
    for seat in (0, 1):
        for rank in laid[seat]:
            laid_counts[rank] += 1
    room = 4 - laid_counts
    ok = ((rows[:, None, :] + cols[None, :, :]) <= room[None, None, :]).all(axis=2)

    keeps = (flushed(left[0]) & ~_flushable(laid[0], left[0]),
             flushed(left[1]) & ~_flushable(laid[1], left[1]))
    ok &= ~keeps[0][:, None]
    ok &= ~keeps[1][None, :]

    for seat, ceiling, already, must_stick in blocked:
        # the go constrained a hand that no longer exists: what it holds now, plus what it laid
        # after being stuck
        after = laid[seat][already:]
        low = [rank for rank in after if tail.PIPS[rank] <= ceiling]
        side = counts(left[seat])
        holds_low = (side[:, PIPS <= ceiling] > 0).any(axis=1)
        if must_stick:
            if low:
                return np.zeros_like(ok)       # it laid a card it was supposedly stuck without
            fits = ~holds_low
        else:
            fits = np.ones(len(holds_low), dtype=bool) if low else holds_low
        ok &= fits[:, None] if seat == 0 else fits[None, :]
    return ok


@lru_cache(maxsize=None)
def _flushable(laid_by_seat, left) -> np.ndarray:
    """Whether a flushed seat's keep would still have distinct ranks, holding by holding."""
    seen = Counter(laid_by_seat)
    if seen and max(seen.values()) > 1:
        return np.zeros(len(holdings(left)), dtype=bool)
    clash = np.zeros(len(holdings(left)), dtype=bool)
    for index, (ranks, _) in enumerate(holdings(left)):
        whole = Counter(ranks) + seen
        clash[index] = max(whole.values()) <= 1
    return clash
