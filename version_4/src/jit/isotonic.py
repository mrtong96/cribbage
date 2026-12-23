"""
Weighted isotonic regression by pool-adjacent-violators, compiled (DESIGN.md §8.5.2).

`W` is monotone in both scores — points for you can only help, points for the opponent can only
hurt — and §8.5.2 needs an estimate that *is* monotone everywhere rather than one that ought to be.
Shrinking a noisy measurement toward a smooth model does not deliver that on its own: the weights
vary from state to state, so a well-measured state can end up below a neighbour it dominates.

PAVA is the projection that fixes it, and it is the right tool rather than a smoother: it changes
the estimate **only where the order is actually violated**, pooling those runs into their weighted
mean and leaving everything else exactly as it was. A well-measured state carries a large weight,
so it barely moves and drags its noisy neighbours to it instead.

Linear time in one pass over a stack of blocks, which is why this is worth compiling rather than
reaching for a library.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def pava(values, weights, out):
    """
    The weighted non-decreasing fit of `values`, written into `out`.

    Args:
        values: what was measured, ordered along the axis the constraint applies to.
        weights: confidence in each — visits, or visits plus a prior count. Must be positive.
        out: destination of the same length. Must not alias `values`.
    """
    count = len(values)
    level = np.empty(count, np.float64)
    mass = np.empty(count, np.float64)
    width = np.empty(count, np.int64)

    top = -1
    for index in range(count):
        top += 1
        level[top] = values[index]
        mass[top] = weights[index]
        width[top] = 1
        # a block undercutting the one before it is the order being violated; merge until it is not
        while top > 0 and level[top - 1] > level[top]:
            total = mass[top - 1] + mass[top]
            level[top - 1] = (mass[top - 1] * level[top - 1] + mass[top] * level[top]) / total
            mass[top - 1] = total
            width[top - 1] += width[top]
            top -= 1

    at = 0
    for block in range(top + 1):
        for _ in range(width[block]):
            out[at] = level[block]
            at += 1


@njit(cache=True)
def rise(plane, weights):
    """
    Make every row of `plane` non-decreasing, in place.

    `plane` and `weights` are `(rows, count)`; each row is fitted independently. A caller wanting
    the *non-increasing* fit passes a reversed view of both.
    """
    rows, count = plane.shape
    source = np.empty(count, np.float64)
    work = np.empty(count, np.float64)
    for row in range(rows):
        for slot in range(count):
            source[slot] = plane[row, slot]
        pava(source, weights[row], work)
        for slot in range(count):
            plane[row, slot] = work[slot]
