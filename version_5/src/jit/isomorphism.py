"""
Suit isomorphism: a dense index per equivalence class (DESIGN.md §6.3).

Exactly two rules in cribbage read a suit -- the flush and his nobs (§3.3) -- and neither cares
*which* suit, only which cards share one. So relabelling the suits of a holding gives a holding worth
exactly the same, and collapsing those together is **exact rather than an approximation**. That is
what makes the discard stage tractable at all: 20,358,520 six-card holdings become 962,988 classes.

**Following Waugh's construction** (`https://www.cs.cmu.edu/~kwaugh/publications/isomorphism13.pdf`)
rather than the hand-built scheme version_2 wrote and version_4 inherited. The property that matters
is that the index and its inverse are *constructed* as a bijection rather than tested into one --
§3.7 lists the round trip among the rules that fail quietly, because an un-applied permutation
returns a legal holding, the right shape of the wrong hand, and nothing downstream notices.

**The single-round case, which is all cribbage needs.** Waugh's algorithm handles hands dealt over
several rounds, where suits stay interchangeable only if they match on *every* round. A cribbage
holding arrives at once, so the canonical form is simply the **multiset of per-suit rank sets**:

    holding  ->  {S_0, S_1, ..., S_{suits-1}}    with  sum |S_i| = held

Two holdings are isomorphic exactly when those multisets are equal. The index is then a nested
ranking, which is why §6.6 says this and `ranking.py` are one piece of work rather than two:

  1. the **shape** -- the sizes `|S_i|` sorted downward, a partition of `held` into at most `suits`
     parts. There are few of these and they are enumerated once;
  2. within each run of equal sizes, a **multiset** of rank sets of that size, ranked by
     `multiset_index` over the `C(ranks, size)` sets available.

Offsets between shapes are accumulated once into a table, so the index is a handful of lookups.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np
from numba import njit

from version_5.src.jit.ranking import (binomials, colex_index, colex_unindex, multiset_index,
                                       multiset_unindex)

#: `shapes` columns: the per-suit sizes, then the shape's first index
SHAPE_OFFSET = -1


def shapes_of(held: int, suits: int, ranks: int) -> list[tuple[int, ...]]:
    """
    Every way `held` cards can distribute over `suits` suits, as sizes sorted downward.

    Sorted downward because that is the canonical order: suits are interchangeable, so only the
    multiset of sizes is meaningful and one representative of it is enough.
    """
    out: list[tuple[int, ...]] = []

    def walk(left: int, slots: int, cap: int, so_far: tuple[int, ...]):
        if slots == 0:
            if left == 0:
                out.append(so_far)
            return
        for size in range(min(left, cap, ranks), -1, -1):
            if size * slots < left:
                break
            walk(left - size, slots - 1, size, so_far + (size,))

    walk(held, suits, held, ())
    return out


@dataclass(frozen=True, slots=True)
class Shape:
    """One size pattern, its runs of equal sizes, and where its block of indices begins."""

    sizes: tuple[int, ...]
    #: `(size, run length)` for each run of equal sizes, in order
    runs: tuple[tuple[int, int], ...]
    offset: int
    span: int


@lru_cache(maxsize=None)
def table_for(held: int, suits: int, ranks: int) -> np.ndarray:
    """
    A binomial table big enough for both rankings this module does.

    The rank-set ranking indexes by a rank, so it needs `ranks` rows. The **multiset** ranking
    indexes by a set *index* shifted by the run length, so it needs `C(ranks, size) + suits - 1`
    rows -- which at thirteen ranks and six cards is 1,719 rather than 17. Getting this wrong is an
    `IndexError` rather than a wrong answer, which is the good kind of mistake.
    """
    widest = max(comb(ranks, size) for size in range(min(held, ranks) + 1))
    return binomials(max(ranks, widest + suits - 1), max(held, suits) + 1)


@lru_cache(maxsize=None)
def layout(held: int, suits: int, ranks: int) -> tuple[Shape, ...]:
    """
    The shapes, their spans and their offsets -- everything the index needs, computed once.

    Cached for the reason `binomials` is (§6.7): asked for repeatedly with the same arguments, and
    identical every time.
    """
    table = table_for(held, suits, ranks)
    out, offset = [], 0
    for sizes in shapes_of(held, suits, ranks):
        runs, span = [], 1
        index = 0
        while index < len(sizes):
            size = sizes[index]
            length = 0
            while index + length < len(sizes) and sizes[index + length] == size:
                length += 1
            runs.append((size, length))
            # a multiset of `length` sets, each one of the C(ranks, size) sets of that size
            span *= int(table[int(table[ranks, size]) + length - 1, length])
            index += length
        out.append(Shape(sizes, tuple(runs), offset, span))
        offset += span
    return tuple(out)


def count(held: int, suits: int, ranks: int) -> int:
    """How many classes exist -- the size of the index range, and §3.6's table."""
    got = layout(held, suits, ranks)
    return got[-1].offset + got[-1].span if got else 0


def tables(held: int, suits: int, ranks: int):
    """
    The layout packed into arrays a kernel can read.

    Returns `(sizes, offsets, spans, binomial table)`, with `sizes[s]` the per-suit sizes of shape
    `s`. Runs are recovered inside the kernel from `sizes`, which is cheaper than a second table and
    cannot fall out of step with it.
    """
    got = layout(held, suits, ranks)
    sizes = np.array([shape.sizes for shape in got], dtype=np.int64)
    offsets = np.array([shape.offset for shape in got], dtype=np.int64)
    spans = np.array([shape.span for shape in got], dtype=np.int64)
    return sizes, offsets, spans, np.asarray(table_for(held, suits, ranks))


@njit(cache=True)
def index_of(cards, held, suits, ranks, sizes, offsets, table, scratch):
    """
    The class index of a holding.

    `cards` are integers (§3.1). `scratch` is `int64[5, max(suits * ranks, ranks + suits)]` working
    space the caller owns, so the kernel allocates nothing. **The first row is indexed
    `suit * ranks + i`**, so its width is the product and not `ranks` -- a caller sizing it by the
    narrower of the two gets silent garbage rather than an `IndexError`, because nothing in a
    compiled kernel is bounds-checked.
    """
    per = scratch[0]
    counts = scratch[1]
    for s in range(suits):
        counts[s] = 0
    for i in range(held):
        card = cards[i]
        suit = card % suits
        rank = card // suits
        per[suit * ranks + counts[suit]] = rank
        counts[suit] += 1

    # rank each suit's set of ranks, then sort those indices downward within equal sizes
    keys = scratch[2]
    for s in range(suits):
        n = counts[s]
        # insertion sort the ranks of this suit, which colex needs increasing
        for i in range(1, n):
            value = per[s * ranks + i]
            j = i - 1
            while j >= 0 and per[s * ranks + j] > value:
                per[s * ranks + j + 1] = per[s * ranks + j]
                j -= 1
            per[s * ranks + j + 1] = value
        keys[s] = colex_index(per[s * ranks:s * ranks + n], n, table)

    # sort suits by (size descending, set index descending) -- the canonical labelling
    order = scratch[3]
    for s in range(suits):
        order[s] = s
    for i in range(1, suits):
        pick = order[i]
        j = i - 1
        while j >= 0:
            other = order[j]
            if (counts[other] < counts[pick]
                    or (counts[other] == counts[pick] and keys[other] < keys[pick])):
                order[j + 1] = other
                j -= 1
            else:
                break
        order[j + 1] = pick

    # find the shape, then rank each run of equal sizes as a multiset
    shape = -1
    for s in range(sizes.shape[0]):
        same = True
        for i in range(suits):
            if sizes[s, i] != counts[order[i]]:
                same = False
                break
        if same:
            shape = s
            break

    got = offsets[shape]
    stride = 1
    group = scratch[4]
    start = 0
    while start < suits:
        size = counts[order[start]]
        length = 0
        while start + length < suits and counts[order[start + length]] == size:
            length += 1
        # non-decreasing for the multiset ranking, so read the run backwards
        for i in range(length):
            group[i] = keys[order[start + length - 1 - i]]
        got += stride * multiset_index(group, length, table)
        stride *= table[table[ranks, size] + length - 1, length]
        start += length
    return got


@njit(cache=True)
def unindex(index, held, suits, ranks, sizes, offsets, spans, table, scratch, out):
    """
    A representative holding of the class, written into `out[:held]`.

    *A* representative, not *the* one that was indexed: every holding of the class maps to this same
    index, so the inverse can only return one of them. What is guaranteed is that indexing the result
    returns the index -- which is the property §3.7 cares about.
    """
    shape = 0
    for s in range(sizes.shape[0]):
        if offsets[s] <= index < offsets[s] + spans[s]:
            shape = s
            break

    left = index - offsets[shape]
    written = 0
    group = scratch[0]
    ranks_out = scratch[1]
    start = 0
    while start < suits:
        size = sizes[shape, start]
        length = 0
        while start + length < suits and sizes[shape, start + length] == size:
            length += 1
        span = table[table[ranks, size] + length - 1, length]
        multiset_unindex(left % span, length, table, group)
        left //= span
        for i in range(length):
            # the run was written non-decreasing, so unwind it back to suit order
            colex_unindex(group[length - 1 - i], size, table, ranks_out)
            for j in range(size):
                out[written] = ranks_out[j] * suits + (start + i)
                written += 1
        start += length
    return written
