"""
Sorting a hand, compiled (DESIGN.md §6.6).

One function, because one is all this project needs: the arrays being sorted are hands, so they are
four to six elements long and already nearly ordered. An insertion sort has no call overhead, no
allocation and no recursion, and at this length beats anything asymptotically better.

**It is here rather than beside its first caller** because sorted order is a *precondition* several
unrelated things share. `jit/ranking` requires a non-decreasing sequence and says the caller
guarantees it; `jit/play`'s action set walks a hand assuming ascending order; a packed holding is
built from sorted ranks. version_4 kept the same function in `jit/sorting.py` for the same reason,
and it is one of the four primitives §6.6 credits it with getting right.
"""
from __future__ import annotations

from numba import njit


@njit(cache=True, inline='always')
def insertion_sort(row, count):
    """
    Sort `row[:count]` ascending, in place.

    In place because the caller owns the array: a solver's inner loop allocates nothing (§6.6), and
    a sort that returned a new array would be the largest allocation in the loop.
    """
    for i in range(1, count):
        got = row[i]
        j = i - 1
        while j >= 0 and row[j] > got:
            row[j + 1] = row[j]
            j -= 1
        row[j + 1] = got
