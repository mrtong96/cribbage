"""
Colexicographic ranking, and the binomials it needs (DESIGN.md §6.6).

The indexing primitive everything else counts with. A sorted set of `k` values from `[0, n)` gets a
dense index in `[0, C(n, k))`, and the map inverts exactly -- which is the property that matters,
because §3.7 lists the round trip between a holding and its index among the rules that fail
*quietly*: a wrong inverse returns a legal holding, the wrong one, and nothing downstream notices.

**Colex rather than lex**, because the index of a set does not depend on `n`:

    index(s_0 < s_1 < ... < s_k-1)  =  sum over i of  C(s_i, i + 1)

so a subset of a smaller universe keeps its index inside a larger one, and the table of binomials
can be built once for the largest universe in play. Lexicographic ranking has no such property and
would need a table per universe size.

§6.3's hand isomorphism is this function applied twice -- once to rank sets within a suit, once to
the multiset of suits -- which is why it lives here rather than inside it.
"""
from __future__ import annotations

from functools import lru_cache
from math import comb

import numpy as np
from numba import njit


@lru_cache(maxsize=None)
def binomials(most: int, choose: int) -> np.ndarray:
    """
    `C(n, k)` for every `n <= most` and `k <= choose`, as a table a kernel can read.

    Built in Python because it is built once, and **cached** because it is asked for repeatedly with
    the same two arguments -- §6.7's pattern at its smallest scale: generate once, store, reuse.

    Zeros above the diagonal, so a kernel can index it without first checking whether `k` exceeds
    `n`.

    **Returned read-only**, which is what makes the cache safe. A cached mutable array is a shared
    one, and a caller that wrote into it would corrupt every later use silently -- the failure shape
    this project keeps finding. numba reads a read-only array happily; it simply types it as one.
    """
    table = np.zeros((most + 1, choose + 1), dtype=np.int64)
    table[:, 0] = 1
    for n in range(1, most + 1):
        for k in range(1, min(n, choose) + 1):
            table[n, k] = table[n - 1, k - 1] + table[n - 1, k]
    table.flags.writeable = False
    return table


@njit(cache=True, inline='always')
def colex_index(values, count, table):
    """
    The index of a sorted, strictly increasing `values[:count]`.

    The caller guarantees the sort; checking it here would cost more than the ranking. `rules/`
    owns that check for anything a person supplies (§6.5's split).
    """
    got = 0
    for i in range(count):
        got += table[values[i], i + 1]
    return got


@njit(cache=True)
def colex_unindex(index, count, table, out):
    """
    The inverse: fill `out[:count]` with the sorted set this index names.

    Walks down from the largest position, taking the biggest value whose binomial still fits. That
    it inverts `colex_index` exactly is the property under test, not an implementation detail.
    """
    left = index
    for i in range(count - 1, -1, -1):
        value = i
        while table[value + 1, i + 1] <= left:
            value += 1
        out[i] = value
        left -= table[value, i + 1]
    return out


@njit(cache=True, inline='always')
def multiset_index(values, count, table):
    """
    The index of a sorted, **non-decreasing** `values[:count]` -- repeats allowed.

    The standard reduction: adding `i` to the `i`-th entry turns a non-decreasing sequence into a
    strictly increasing one, so a multiset of `count` items from `n` becomes a set of `count` items
    from `n + count - 1`, and colex ranks it. Dense in `[0, C(n + count - 1, count))`.

    Needed because §6.3's canonical form is a *multiset* of suits: two suits holding the same ranks
    are the same thing seen twice, and ranking them as an ordered tuple would count that twice.
    """
    got = 0
    for i in range(count):
        got += table[values[i] + i, i + 1]
    return got


@njit(cache=True)
def multiset_unindex(index, count, table, out):
    """The inverse of `multiset_index`, undoing the shift after the colex walk."""
    colex_unindex(index, count, table, out)
    for i in range(count):
        out[i] -= i
    return out


@lru_cache(maxsize=None)
def graded_offsets(most: int, largest: int) -> np.ndarray:
    """
    Offsets that make **one** index cover multisets of every size up to `largest`.

    A holding shrinks as a hand is played, so the thing being ranked changes size mid-walk. Ranking
    each size separately would need the size carried alongside the index to disambiguate it;
    offsetting each size class past the total of the smaller ones makes one number dense over all of
    them. At thirteen ranks and four cards: `[0, 1, 14, 105, 560, 2380]`.

    Cached and read-only for the same reason `binomials` is: asked for repeatedly with the same
    arguments, identical every time, and a caller that wrote into a shared array would corrupt every
    later use silently.
    """
    out = np.zeros(largest + 2, dtype=np.int64)
    for n in range(largest + 1):
        out[n + 1] = out[n] + comb(most + n - 1, n)
    out.flags.writeable = False
    return out


@njit(cache=True, inline='always')
def graded_index(values, count, offsets, table):
    """
    One dense index for a **non-decreasing** `values[:count]` of any size up to the offsets' reach.

    `graded_offsets` supplies `offsets`. Dense in `[0, offsets[largest + 1])`, and injective across
    sizes as well as within them -- which is what lets a holding keep one identity as it is played
    out rather than needing the count stored beside it.
    """
    return offsets[count] + multiset_index(values, count, table)
