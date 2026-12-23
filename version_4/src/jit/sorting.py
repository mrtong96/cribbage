"""
Sorting a handful of values, compiled (DESIGN.md §16.4).

Nothing here is clever, and that is the point. A hand is six cards, a keep is four, a series is at
most eight — sizes where `np.sort` is all overhead and an insertion sort is a few comparisons. The
routines exist so that the compiled paths that need them stop each carrying a private copy: before
this module, `pegging/train.py` and `score_histogram/generate.py` had defined the same six-element
sort under two names.

Small duplicated primitives are how two call sites drift into disagreeing, which in this project
has cost real bugs twice — a binomial table rebuilt on every call, and two modules exporting the
same private name at different shapes.
"""
from __future__ import annotations

from numba import njit


@njit(cache=True, inline='always')
def insertion_sort(values, count):
    """
    Sort the first `count` entries of `values` in place, ascending.

    Insertion rather than anything asymptotically better: at these sizes the comparison count is
    small and the branch pattern is predictable, and a call into a general sort costs more than the
    whole operation.
    """
    for index in range(1, count):
        value = values[index]
        position = index - 1
        while position >= 0 and values[position] > value:
            values[position + 1] = values[position]
            position -= 1
        values[position + 1] = value


@njit(cache=True, inline='always')
def sorted_copy(source, target, count):
    """Copy the first `count` entries and sort the copy, leaving `source` untouched."""
    for index in range(count):
        target[index] = source[index]
    insertion_sort(target, count)
