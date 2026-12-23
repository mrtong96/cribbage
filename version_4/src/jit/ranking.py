"""
The combinatorial number system, compiled (DESIGN.md §7.3.5).

Several tables in this project are indexed by a *set* of cards: `showtable` by four, `nodes` by
six. Turning a sorted set into a dense index is the same arithmetic in each case —
`Σ C(cᵢ, i+1)`, the colexicographic rank — so it lives here once rather than in each consumer.

**Colexicographic, which is not `itertools.combinations` order.** The two agree at both ends and
differ in between, so a builder that fills its table with a running counter instead of this rank
looks correct on any spot check of the first or last row and is wrong everywhere else. Both build
loops in this project therefore write to `rank(...)` explicitly.

The tables were previously two module-level constants of the same construction at different widths,
under near-identical private names. A module that imported both silently kept whichever came second
— a shape mismatch that surfaced as an `IndexError` a long way from its cause. One builder with the
width as an argument removes the possibility.
"""
from __future__ import annotations

import numpy as np
from numba import njit


def binomials(items: int, choose: int) -> np.ndarray:
    """`C(n, k)` for every `n <= items` and `k <= choose`, built by Pascal's rule."""
    table = np.zeros((items + 1, choose + 1), dtype=np.int64)
    table[:, 0] = 1
    for n in range(1, items + 1):
        for k in range(1, choose + 1):
            table[n, k] = table[n - 1, k - 1] + table[n - 1, k]
    return table


@njit(cache=True, inline='always')
def colex_rank(values, table, count):
    """
    Rank of `count` **sorted ascending** values — the compiled scalar path.

    Sortedness is the caller's responsibility because the callers already have the values sorted
    for other reasons, and re-sorting inside a routine this hot would double its cost.
    """
    total = np.int64(0)
    for slot in range(count):
        total += table[values[slot], slot + 1]
    return total


def ranks(values, table, count: int) -> np.ndarray:
    """
    `colex_rank` over a whole array at once — `(..., count)` in, `(...)` out.

    The build loops use this; the hot loops use the compiled scalar above. Sorting happens here
    because a build site has no reason to have done it already.
    """
    ordered = np.sort(np.asarray(values), axis=-1)
    return sum(table[ordered[..., slot], slot + 1] for slot in range(count))
