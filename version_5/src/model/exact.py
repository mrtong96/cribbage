"""
Exact policy evaluation over the tail's information sets (DESIGN.md §5.5, §9.14).

**What replaces what.** `model/tabular` learns the continuation by playing hands and averaging
what followed, so its values carry sampling error and its coverage is whatever the sampler
reached. This computes the same values by enumeration instead: for every cell the boundary
already walks -- a pair of keeps and a prefix of lays -- it prices *every* legal action at every
decision on the policy's own path, and accumulates them per information set. The result is a
`Tabular`-shaped table that `decide`, `preferred` and `Tail` read unchanged.

**One-step branching is the whole action value, not an approximation of it.** With four-card keeps
the tail is lays five to eight, so a seat holds at most two cards there: one real decision, then
forced. Playing an action and following the policy afterwards therefore *is* its value.

**It is a fixed point and not an equilibrium**, exactly as §5.7 says of the sampled loop -- what
changes is that the fixed point is now evaluated exactly rather than sampled toward. Measured on
the positions real play reaches, the sampled tail gives up 0.0818 points a contested decision
against this (§9.15).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from version_5.src.jit import play as kernel
from version_5.src.model import tabular, tail as tailmod

#: the seat slots, as `tail` orders them
PONE, DEALER = 0, 1


@njit(cache=True)
def follow(hands, series, state, rules, offsets, binom, keys, stamps, generation, value,
           awards, held, acts, scores, weights, choice, points, plan, sizes, ladder, fallback):
    """
    The pegging differential to the dealer from here, both seats taking the table's best action.

    `tail.resolve` already walks exactly this line -- it is the trainer's own `decide` at zero
    temperature, played to the end -- so this reads its answer rather than restating the walk.
    Reusing it is what keeps the policy being evaluated and the policy being served the same one
    (§6.5); a second walk here would make the values describe a game the model does not play.
    """
    points[PONE] = 0
    points[DEALER] = 0
    tailmod.resolve(hands, series, state, rules, offsets, binom, keys, stamps, generation,
                    value, awards, held, acts, scores, weights, choice, points, plan, sizes,
                    ladder, fallback)
    return points[DEALER] - points[PONE]


@njit(cache=True)
def price(hands0, series0, state0, rules, offsets, binom, keys, stamps, generation, value,
          sums, counts, weight,
          awards, held, acts, scores, weights, choice, points, plan, sizes, ladder, fallback,
          hands, series, state, snap_hands, snap_series, snap_state):
    """
    Price every legal action at every decision of one cell, into `sums` and `counts`.

    Walks the policy's own path. At each decision it lays each legal action in turn, follows the
    policy to the end, and credits that action at the acting seat's information set -- signed, so
    that each seat's number is its own points rather than the dealer's.

    **A rank is one action however many cards of it a seat holds**, because the play reads no suit
    (§3.2): crediting both would weight the move by the accident of holding two.
    """
    hands[:] = hands0
    series[:] = series0
    state[:] = state0

    for _ in range(2 * hands.shape[1] + 2):
        pending = kernel.settle(hands, state, rules, awards)
        if pending > 0 and kernel.spent(hands):
            break
        seat = state[kernel.TURN]
        n_held = kernel.held_ranks(hands[seat], rules[kernel.SUITS], held)
        n_acts = kernel.playable_ranks(hands[seat], state[kernel.TOTAL], rules, acts)
        if n_acts == 0:
            break

        word = tabular.key_of(seat, tabular.graded_index(held, n_held, offsets, binom),
                              state[kernel.TOTAL], series, state[kernel.SERIES_N],
                              kernel.held_count(hands[1 - seat]), 0)
        slot = tabular.store.find(keys, stamps, generation, word)
        if slot < 0:
            at = ~slot
            if at < keys.shape[0]:
                keys[at] = word
                stamps[at] = generation
                for a in range(sums.shape[1]):
                    sums[at, a] = 0.0
                    counts[at, a] = 0.0
                slot = at
        sign = 1.0 if seat == DEALER else -1.0

        for a in range(n_acts):
            snap_hands[:] = hands
            snap_series[:] = series
            snap_state[:] = state
            got = kernel.slot_of_rank(hands[seat], acts[a], rules[kernel.SUITS])
            n = kernel.lay(hands, series, state, got, rules, awards)
            gained = 0.0
            for i in range(n):
                gained += (awards[i, kernel.POINTS] if awards[i, kernel.SEAT] == DEALER
                           else -awards[i, kernel.POINTS])
            gained += follow(hands, series, state, rules, offsets, binom, keys, stamps,
                             generation, value, awards, held, acts, scores, weights, choice,
                             points, plan, sizes, ladder, fallback)
            if slot >= 0:
                sums[slot, a] += weight * sign * gained
                counts[slot, a] += weight
            hands[:] = snap_hands
            series[:] = snap_series
            state[:] = snap_state

        # then take the policy's own action and carry on down its path
        tabular.decide(hands, series, state, rules, offsets, binom, keys, stamps, generation,
                       value, held, acts, scores, weights, 0.0, choice, fallback)
        kernel.lay(hands, series, state, choice[tabular.CARD], rules, awards)


class Exact:
    """
    A `Tabular` whose values are computed by enumeration rather than learned by sampling.

    Holds the table the kernel reads (`keys`, `stamps`, `value`) beside the accumulators it
    writes (`sums`, `counts`). A sweep evaluates every cell against the *current* values and fills
    the accumulators; `settle` turns them into the next values. Kept apart so that one sweep is a
    fixed policy throughout, which a single in-place array could not promise.
    """

    def __init__(self, size, capacity: int = None):
        from version_5.src.model.tabular import Tabular

        self.model = Tabular(size) if capacity is None else Tabular(size, capacity)
        self.size = size
        # **`visits` is dead weight here and is released.** It is the sampled trainer's own
        # counter; nothing on this path reads it, and at the capacities enumeration needs it is
        # half a gigabyte a worker that would be paged rather than used.
        self.model.visits = np.zeros((1, size.kept), dtype=np.int32)
        #: sums stay float64 -- a slot accumulates millions of cells and float32 would lose the
        #: low bits of the total; counts are small integers and fit in float32 exactly
        self.sums = np.zeros_like(self.model.value, dtype=np.float64)
        self.counts = np.zeros_like(self.model.value, dtype=np.float32)
        self.tail = tailmod.Tail(self.model)
        self._hands = np.zeros((2, size.kept), dtype=np.int64)
        self._series = np.zeros(2 * size.kept, dtype=np.int64)
        self._state = np.zeros(kernel.STATE_SLOTS, dtype=np.int64)
        self._snap = (np.zeros_like(self._hands), np.zeros_like(self._series),
                      np.zeros_like(self._state))

    def sweep(self, cells, reset: bool = True) -> int:
        """
        One exact pass. `cells` yields `(pone, dealer, series ranks, turn, weight)`.

        **`turn` is which seat is to act and is not optional.** Rooting every cell at the dealer
        evaluates a pone-to-lead position as a dealer-to-lead one, which at the standard size is
        62% of tail decisions -- and it fills the table with plausible numbers for the wrong
        states rather than failing.

        `reset` clears the accumulators first, which is what makes a sweep a single fixed policy.
        A caller feeding one information set at a time has to pass `False` after the first, or
        each call wipes the last -- which is a silent wrong answer rather than an error, since
        the table still fills and only the coverage looks thin.
        """
        if reset:
            self.sums[:] = 0.0
            self.counts[:] = 0.0
        one = self.tail
        seen = 0
        for pone, dealer, series, turn, weight in cells:
            got = one.resume(pone, dealer)
            hands, laid, state = got
            for i, r in enumerate(series):
                laid[i] = r
            state[kernel.SERIES_N] = len(series)
            state[kernel.TOTAL] = sum(min(r + 1, 10) for r in series)
            state[kernel.TURN] = turn
            state[kernel.LAST] = (1 - turn) if series else kernel.NOBODY
            price(hands, laid, state, one._rules, self.model._offsets, self.model._binom,
                  self.model.keys, self.model.stamps, self.model.generation, self.model.value,
                  self.sums, self.counts, float(weight),
                  one._awards, one._held, one._acts, one._scores, one._weights, one._choice,
                  one._points, one._plan, one._sizes, one._ladder, one._fallback,
                  self._hands, self._series, self._state, *self._snap)
            seen += 1
        return seen

    def at_node(self, pone, dealer, node, weight: float = 1.0) -> None:
        """
        Price one boundary cell: two keeps resumed at a window node.

        **This is the enumeration the boundary already walks**, so a sweep driven by it covers
        every position the tail is ever asked about rather than the sample a harvest happens to
        reach -- which at 2.838 positions a hand was growing linearly with no sign of saturating.
        `Unit` carries the fields `tail.resume` reads, so a unit is a node here.
        """
        hands, laid, state = self.tail.resume(pone, dealer, node)
        price(hands, laid, state, self.tail._rules, self.model._offsets, self.model._binom,
              self.model.keys, self.model.stamps, self.model.generation, self.model.value,
              self.sums, self.counts, float(weight),
              self.tail._awards, self.tail._held, self.tail._acts, self.tail._scores,
              self.tail._weights, self.tail._choice, self.tail._points, self.tail._plan,
              self.tail._sizes, self.tail._ladder, self.tail._fallback,
              self._hands, self._series, self._state, *self._snap)

    def clear(self) -> None:
        """Zero the accumulators, so a caller feeding cells one at a time starts a fresh sweep."""
        self.sums[:] = 0.0
        self.counts[:] = 0.0

    def settle(self) -> int:
        """Turn the accumulators into values. Returns how many actions were written."""
        live = self.counts > 0
        self.model.value[live] = (self.sums[live] / self.counts[live].astype(np.float64)
                                  ).astype(self.model.value.dtype)
        self.model.live = int((self.model.stamps == self.model.generation).sum())
        return int(live.sum())
