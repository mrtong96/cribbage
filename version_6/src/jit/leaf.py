"""
Valuing a leaf: a keep pair, every starter, and the order the hand awards in (§5.6, §6.4).

**A point pair cannot decide a hand near the target.** When both seats would cross, the winner is
whoever crossed *first*, so a leaf that sums the six events and compares totals is wrong exactly
where it matters most. `jit/hand.py` owns the order; this applies it over the outcomes a leaf has to
average, and nothing here restates it.

**The objective enters here and nowhere else** (§4.3, §5.1). `compile_leaf` specializes a kernel to
one leaf functional, so expected points and win probability share this code and the kernel does not
know which it is running. A component that works only under an affine objective is what §4.3
forbids, and this is the place that would be tempted.

**Outcomes collapse before they are stored, not after.** The leaves are the large object -- the
boundary is hundreds of millions of cells -- and two starters that produce the same totals *in the
same order* are one outcome with twice the weight. Merging on totals alone is the summing error in
another costume, which is why `collapse` keeps the crossing seat in the key.
"""
import numpy as np
from numba import njit

from version_6.src.jit import hand as order
from version_6.src.jit.awards import NOBODY, PER_HEELS, POINTS, REASON, SEAT

#: An outcome row is `jit/hand.py`'s and is **not** re-exported here. An alias is still a second
#: name for one fact, and a module that can say `leaf.WINNER` is a module that can later disagree
#: with `hand.WINNER` about which column that is. Callers read the layout from where it is defined.


def compile_leaf(worth):
    """
    Specialize the leaf to one objective. `worth(pone, dealer, winner) -> float`.

    Returned as a compiled closure rather than taking the functional as an argument, because a
    kernel that branches on its objective is a kernel that knows which one it is running.
    """
    worth = njit(cache=True, inline='always')(worth)

    @njit(cache=True)
    def over(rows, weights, n):
        """The weighted mean of `worth` over `n` resolved outcomes."""
        total, mass = 0.0, 0.0
        for i in range(n):
            total += weights[i] * worth(rows[i, order.FINAL_PONE], rows[i, order.FINAL_DEALER],
                                        rows[i, order.WINNER])
            mass += weights[i]
        return total / mass if mass > 0.0 else 0.0

    return over


@njit(cache=True)
def resolve_many(heels, pegs, n_pegs, shows, board, target, block, out):
    """
    Resolve one outcome per row of `shows`, writing the finals and the crossing seat into `out`.

    `shows` is `(n, 3)` -- the pone's show, the dealer's show and the crib -- one row per starter,
    and `heels` one flag per starter. Everything else is fixed across the block, because the play is
    over by the time a leaf is valued.
    """
    for i in range(shows.shape[0]):
        order.resolve(heels[i], pegs, n_pegs, shows[i], board[0], board[1], target, block, out[i])
    return shows.shape[0]


@njit(cache=True)
def collapse(rows, weights, n, out, kept):
    """
    Merge outcomes identical in **both finals and the crossing seat**, summing their weights.

    Keeping the winner in the key is the whole point: two starters that reach the same totals by
    different routes are the same outcome, and two that reach them with different seats crossing are
    not. Merging on totals alone is §5.6's error wearing a different hat.

    Returns how many distinct outcomes were written.
    """
    found = 0
    for i in range(n):
        where = -1
        for j in range(found):
            if (out[j, order.FINAL_PONE] == rows[i, order.FINAL_PONE]
                    and out[j, order.FINAL_DEALER] == rows[i, order.FINAL_DEALER]
                    and out[j, order.WINNER] == rows[i, order.WINNER]):
                where = j
                break
        if where < 0:
            out[found, order.FINAL_PONE] = rows[i, order.FINAL_PONE]
            out[found, order.FINAL_DEALER] = rows[i, order.FINAL_DEALER]
            out[found, order.WINNER] = rows[i, order.WINNER]
            kept[found] = weights[i]
            found += 1
        else:
            kept[where] += weights[i]
    return found


def points(pone, dealer, winner):
    """
    §5.1's EV objective: the pone's differential.

    The crossing seat is ignored because a differential does not care who got there first -- which
    is exactly why an affine objective cannot detect an order bug, and why §5.6's checks run under
    the win objective as well.
    """
    return float(pone - dealer)


def winner_takes(pone, dealer, winner):
    """
    §5.1's win objective at its crudest: one where the pone crossed, zero where the dealer did.

    Where neither crossed it reads the differential back into `[0, 1]` by sign alone, which is not a
    model of anything -- a real `W` is a lattice lookup. It exists so §5.6's ordering has an
    objective that can *see* it, which `points` by construction cannot.
    """
    if winner == 0:
        return 1.0
    if winner == 1:
        return 0.0
    return 0.5 if pone == dealer else (1.0 if pone > dealer else 0.0)


def blocks(size, starters: int):
    """
    The arrays one leaf's worth of outcomes needs, so a caller's loop allocates nothing.

    `(rows, weights, sequence, merged, kept)` -- the resolved outcomes, their weights, the scratch
    §5.3's sequence is assembled into, and the two the collapse writes.
    """
    return (np.zeros((starters, order.OUT_SLOTS), dtype=np.int64),
            np.zeros(starters, dtype=np.float64),
            order.buffer(size),
            np.zeros((starters, order.OUT_SLOTS), dtype=np.int64),
            np.zeros(starters, dtype=np.float64))
