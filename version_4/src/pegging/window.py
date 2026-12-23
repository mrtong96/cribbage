"""
The public state of the play after `k` cards are down (DESIGN.md §18.5 V1).

§18.5 solves plies 1-4 exactly against a frozen tail. Both halves of that need the same thing first:
an enumeration of the positions the window can end in, and of the holdings that can sit behind each
one. This module is that enumeration and nothing else — it knows the rules of the play and the
composition of a deck, and it knows nothing about values, policies or solvers.

**A go can happen inside a four-lay window, and it is not rare.** Two plies cannot produce one: the
count after a single card is at most ten, so the answer always plays. Four plies reach thirty, and a
seat holding no ace is then stuck. Played out under a served model, **11.5% of hands see a go inside
the first four lays and 4.1% finish the window 3-1 rather than 2-2**. An enumeration that alternated
the seats would be silently missing those, so `walk` branches on the go and leaves the holdings to
rule out the branches a deal cannot supply.

**Two keys, deliberately kept apart.** What a position is *worth* depends on the series, the count,
whose turn it is, who laid last and whether a go is outstanding — not on which cards got there.
What is *reachable* depends on exactly that. Separating them stops a value table from carrying
duplicate rows that are equal by construction:

* `Value` — what a tail evaluation needs. A table of the window is indexed by this.
* `Route` — one way of arriving at a `Value`, carrying what each seat laid and where it was stuck.
  The prior over holdings is built from these.

**The flush bit rides with the holding, not with the ply.** A flush is four cards of one suit, so a
flushed keep holds four distinct ranks and so does every remainder of it. That makes the holding
space `ranks + C(13, left)` — 169 for two cards rather than 182 — and the bit never changes during
a hand. `key.pack` carries the acting seat's own flush bit (§9.1), so an enumeration that dropped it
would not describe the model being frozen.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations, combinations_with_replacement

import numpy as np

from version_4.src.pegging.key import HELD
from version_4.src.rules.cards import MAX_PIPS, RANKS
from version_4.src.rules.pegging import MAX_COUNT

#: pips of each rank order, ace through king
PIPS = tuple(rank.pips for rank in RANKS)

#: a seat can only be stuck once the count passes this: every card is `MAX_PIPS` or fewer, so below
#: it every holding has something that fits. It is also what makes `_settle` terminate.
STUCK_ABOVE = MAX_COUNT - MAX_PIPS


class Value:
    """What a tail evaluation depends on, and nothing else. One of these is one row of a table."""

    __slots__ = ('series', 'count', 'turn', 'last', 'said_go', 'left')

    def __init__(self, series: tuple[int, ...], count: int, turn: int, last: int,
                 said_go: int, left: tuple[int, int]):
        self.series = series
        self.count = count
        self.turn = turn
        self.last = last
        self.said_go = said_go
        self.left = left

    def key(self) -> tuple:
        return (self.series, self.count, self.turn, self.last, self.said_go, self.left)

    def shape(self) -> tuple[int, int]:
        """The block dimensions this position needs: holdings for each seat."""
        return (len(holdings(self.left[0])), len(holdings(self.left[1])))

    def __eq__(self, other):
        return isinstance(other, Value) and self.key() == other.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        return (f'Value(series={self.series}, count={self.count}, turn={self.turn}, '
                f'last={self.last}, said_go={self.said_go}, left={self.left})')


class Route:
    """
    One way of reaching a `Value`: what each seat laid, and where the go rule forced a fork.

    `blocked` holds `(seat, ceiling, laid_so_far, stuck)` for each fork. At that moment the seat
    either held nothing of `ceiling` pips or fewer (`stuck`), or provably held something. The
    holding it had then is its final holding plus whatever it laid afterwards, which is why the
    count is kept as well as the ceiling.

    **`laid` is in the order the cards went down, not sorted.** `laid_so_far` indexes into it to
    recover "what this seat laid after being stuck", and sorting would silently answer that with the
    highest-ranked cards instead. Nothing else here cares about the order — the deck and flush
    checks both count ranks — so the cost is only that two orderings of the same cards are two
    routes, which union to the same mask anyway.

    **Both signs are recorded.** When one seat says go the other either plays on or cannot, and
    those are different continuations. Keeping only the stuck side would let the same holdings count
    under both — a double count that shows up as a plausible wrong number rather than an error.
    """

    __slots__ = ('value', 'laid', 'blocked')

    def __init__(self, value: Value, laid: tuple[tuple[int, ...], tuple[int, ...]],
                 blocked: tuple):
        self.value = value
        self.laid = laid
        self.blocked = blocked

    def key(self) -> tuple:
        return (self.value.key(), self.laid, self.blocked)

    def __repr__(self):
        return f'Route({self.value!r}, laid={self.laid}, blocked={self.blocked})'


@lru_cache(maxsize=None)
def holdings(left: int) -> tuple[tuple[tuple[int, ...], int], ...]:
    """
    Every `(ranks, flush)` a seat can hold with `left` cards, in a fixed order.

    The plain multisets first, then the flushed ones — which are the *distinct*-rank subset, because
    four cards of one suit cannot repeat a rank and neither can what is left of them. Callers index
    into this order, so it is part of the contract.
    """
    plain = [(hand, 0) for hand in combinations_with_replacement(range(len(RANKS)), left)]
    flushed = [(hand, 1) for hand in combinations(range(len(RANKS)), left)]
    return tuple(plain + flushed)


@lru_cache(maxsize=None)
def holding_index(left: int) -> dict[tuple[tuple[int, ...], int], int]:
    """Where each holding sits in `holdings(left)`."""
    return {hand: index for index, hand in enumerate(holdings(left))}


@lru_cache(maxsize=None)
def counts(left: int) -> np.ndarray:
    """`[holding, rank]` of how many of each rank the holding has. Feasibility is built from this."""
    out = np.zeros((len(holdings(left)), len(RANKS)), dtype=np.int16)
    for index, (ranks, _) in enumerate(holdings(left)):
        for rank in ranks:
            out[index, rank] += 1
    return out


@lru_cache(maxsize=None)
def flushed(left: int) -> np.ndarray:
    """Which entries of `holdings(left)` carry the flush bit."""
    return np.array([bool(flag) for _, flag in holdings(left)])


def playable(hand: tuple[int, ...], count: int) -> tuple[int, ...]:
    """The distinct ranks in `hand` that fit under thirty-one."""
    return tuple(sorted({rank for rank in hand if count + PIPS[rank] <= MAX_COUNT}))


def walk(depth: int) -> list[Route]:
    """
    Every way of putting `depth` cards on the table, with the go and the thirty-one reset.

    A go moves no card, so it does not advance the depth — what is counted here is cards down. The
    walk cannot know whether a seat is really stuck, because that is private, so it branches both
    ways and records the constraint each branch implies.
    """
    start = Route(Value((), 0, 0, -1, 0, (HELD, HELD)), ((), ()), ())
    live = {start.key(): start}
    for _ in range(depth):
        nxt: dict = {}
        for route in _settle(live).values():
            state, laid = route.value, route.laid
            turn = state.turn
            down = Counter(laid[0]) + Counter(laid[1])
            for rank in range(len(RANKS)):
                total = state.count + PIPS[rank]
                if total > MAX_COUNT or down[rank] >= 4 or len(laid[turn]) >= HELD:
                    continue
                after = list(laid)
                after[turn] = laid[turn] + (rank,)          # play order: `blocked` indexes into it
                left = (HELD - len(after[0]), HELD - len(after[1]))
                if total == MAX_COUNT:
                    # thirty-one closes the series; whoever still holds cards opens the next
                    opener = 1 - turn if left[1 - turn] else turn
                    made = Value((), 0, opener, -1, 0, left)
                else:
                    made = Value(state.series + (rank,), total, 1 - turn, turn, state.said_go, left)
                grown = Route(made, (after[0], after[1]), route.blocked)
                nxt[grown.key()] = grown
        live = nxt
    return list(_settle(live).values())


def _settle(live: dict) -> dict:
    """
    Follow every go transition to a fixpoint, so what comes back is always a seat about to lay.

    **It terminates because a go needs a high count.** A seat holding cards can only be stuck above
    `STUCK_ABOVE`, and closing a series resets the count to zero, so the branch cannot fire again
    from what it produced. The second guard is the other half: a seat already recorded as *able* to
    play at this ceiling is not asked again, which is what stops two passes in a row — the pass was
    taken precisely because that seat could answer.
    """
    out = dict(live)
    frontier = list(live.values())
    while frontier:
        grew = []
        for route in frontier:
            state, laid = route.value, route.laid
            turn = state.turn
            ceiling = MAX_COUNT - state.count
            if state.left[turn] == 0 or ceiling >= MAX_PIPS:
                continue
            if any(seat == turn and bound == ceiling and not stuck
                   for seat, bound, _, stuck in route.blocked):
                continue
            mark = route.blocked + ((turn, ceiling, len(laid[turn]), True),)

            def add(made: Route):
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
                opener = 1 - last if last >= 0 and state.left[1 - last] else max(last, turn)
                if state.left[opener] == 0:
                    opener = 1 - opener
                add(Route(Value((), 0, opener, -1, 0, state.left), laid, both))
        frontier = grew
    return {key: route for key, route in out.items()
            if route.value.left[route.value.turn] > 0}


@lru_cache(maxsize=None)
def reachable(laid: tuple, blocked: tuple, left: tuple[int, int]) -> np.ndarray:
    """
    `[pone holding, dealer holding]` of whether one deal could have produced this position.

    Three things have to hold at once, and the middle one is why this is not just a card count:

    * eight cards come out of a deck holding four of each rank;
    * a seat that said go held nothing playable *at that moment*, which is its final holding plus
      whatever it laid afterwards — so the go constrains a hand that no longer exists;
    * a flushed seat holds four cards of one suit, so every rank in its keep is distinct.

    Two flushed seats need no further check: if they share a rank they are in different suits, and
    if they do not, both flushes fit in the deck.
    """
    rows, cols = counts(left[0]), counts(left[1])
    down = np.zeros(len(RANKS), dtype=np.int16)
    for seat in (0, 1):
        for rank in laid[seat]:
            down[rank] += 1
    ok = ((rows[:, None, :] + cols[None, :, :]) <= (4 - down)[None, None, :]).all(axis=2)

    for seat, side in ((0, rows), (1, cols)):
        impossible = flushed(left[seat]) & ~_distinct_keep(laid[seat], left[seat])
        ok &= ~impossible[:, None] if seat == 0 else ~impossible[None, :]

    pips = np.array(PIPS)
    for seat, ceiling, already, must_stick in blocked:
        after = laid[seat][already:]
        low = [rank for rank in after if PIPS[rank] <= ceiling]
        holds_low = (counts(left[seat])[:, pips <= ceiling] > 0).any(axis=1)
        if must_stick:
            if low:
                return np.zeros_like(ok)      # it laid a card it was supposedly stuck without
            fits = ~holds_low
        else:
            fits = np.ones(len(holds_low), dtype=bool) if low else holds_low
        ok &= fits[:, None] if seat == 0 else fits[None, :]
    return ok


@lru_cache(maxsize=None)
def _distinct_keep(laid_by_seat: tuple[int, ...], left: int) -> np.ndarray:
    """Whether a flushed seat's whole keep would still have distinct ranks, holding by holding."""
    seen = Counter(laid_by_seat)
    if seen and max(seen.values()) > 1:
        return np.zeros(len(holdings(left)), dtype=bool)
    out = np.zeros(len(holdings(left)), dtype=bool)
    for index, (ranks, _) in enumerate(holdings(left)):
        out[index] = max((Counter(ranks) + seen).values()) <= 1
    return out
