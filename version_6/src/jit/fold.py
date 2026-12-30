"""
The discard's two Python loops, compiled (DESIGN.md §4.6b): the opponent's show and the board a
keep's play leaves, both folded over the opponent's classes once per deal or per split.

Profiled on a board model's sweep they were 55% of a deal -- 28% `discard.boards_for` and 27%
`discard.opponent_spread`, each a loop the interpreter ran thousands of times a deal -- beside 44%
in `show.crib_over_throws`, which was compiled already. **Both answer bit for bit what the loops
did**: each sum runs in the order the loop ran it, and the one `ndarray.sum` is numpy's own
pairwise order, written out (`_numpy_sum`), so a sweep's counts cannot move.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _numpy_sum(a, n):
    """`a[:n].sum()` as numpy computes it for a short contiguous array: eight lanes, then a tree."""
    if n < 8:
        got = 0.0
        for i in range(n):
            got += a[i]
        return got
    r0, r1, r2, r3 = a[0], a[1], a[2], a[3]
    r4, r5, r6, r7 = a[4], a[5], a[6], a[7]
    i = 8
    while i < n - (n % 8):
        r0 += a[i]
        r1 += a[i + 1]
        r2 += a[i + 2]
        r3 += a[i + 3]
        r4 += a[i + 4]
        r5 += a[i + 5]
        r6 += a[i + 6]
        r7 += a[i + 7]
        i += 8
    got = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        got += a[i]
        i += 1
    return got


@njit(cache=True)
def opponent_bins(weight, rows, tossed, blocked, thrown, out):
    """
    `discard.opponent_spread`'s loop: for each opponent class with weight, its show over the
    starters the hero has not blocked, the policy's own throws taken back out bin by bin, clipped
    and normalised, added into `out` at that weight. `out` arrives zeroed and leaves unnormalised.
    """
    slots = out.shape[0]
    pool = np.zeros(slots)
    fixed = np.zeros(slots)
    for nob in range(weight.shape[0]):
        w = weight[nob]
        if w == 0.0:
            continue
        for k in range(slots):
            pool[k] = 0.0
        n = 0
        for j in range(rows.shape[1]):
            got = rows[nob, j]
            if got >= 0 and not blocked[j]:
                pool[min(got, slots - 1)] += 1.0
                n += 1
        if n <= thrown:
            continue
        for k in range(slots):
            value = (pool[k] - thrown * tossed[nob, k]) / (n - thrown)
            fixed[k] = value if value > 0.0 else 0.0
        mass = _numpy_sum(fixed, slots)
        if mass > 0:
            for k in range(slots):
                out[k] += w * (fixed[k] / mass)


@njit(cache=True)
def board_fold(start, board, mass, folded, at, pone, cols, acc, keys):
    """
    `discard.boards_for`'s loop: one keep's boards, each opponent class's at its share, summed
    per board in the order the loop summed them. `acc` arrives zeroed, as wide as a packed board;
    returns how many distinct boards there were, written sorted into `keys`, their sums in `acc`.
    """
    touched = 0
    for other in range(folded.shape[0]):
        share = folded[other]
        if share == 0.0:
            continue
        here = at * cols + other if pone else other * cols + at
        for k in range(start[here], start[here + 1]):
            packed = int(board[k])
            if acc[packed] == 0.0 and not _held(keys, touched, packed):
                keys[touched] = packed
                touched += 1
            acc[packed] += share * float(mass[k])
    keys[:touched].sort()
    return touched


@njit(cache=True)
def _held(keys, touched, packed):
    for i in range(touched):
        if keys[i] == packed:
            return True
    return False
