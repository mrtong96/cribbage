"""
What a crib is worth, given both throws (DESIGN.md §6.3).

The crib is the only part of a discard whose value the thrower does not control: four cards arrive,
two from each player, and the dealer scores whatever they make together. So the price of a throw
depends on the *other* throw, and stage 1 needs that dependency as a table it can multiply a
distribution against.

`CRIB_EV[mine, theirs]` is the mean crib score over every starter, given that my two cards fall in
class `mine` and theirs in class `theirs`. Two properties make this the right object:

  * it is **symmetric**, because a crib does not record who contributed which pair;
  * it is **complete** — all 169 x 169 cells are reachable, the rarest by six four-card
    combinations, so a solver never has to handle a missing entry.

**Why classes and not cards.** Averaging over the physical pairs inside a class is exact for the
crib's purposes, because suits reach a crib score only through the five-card flush and his nobs,
and a class already records whether the two cards share a suit (§6.3). What it does *not* record is
which suit — so a cell is an average over suit realisations rather than a single value. That is
where the approximation lives, and it is the same one v3 made: the alternative is 1,326 x 1,326.

**What this table deliberately does not know** is that the players can see their own cards. Holding
three fives makes a `(5,5)` throw against you nearly impossible, and this matrix says nothing about
that — blocking is applied by the solver, which reweights the opponent's class distribution by
`classes.blocker_counts` before multiplying it in. Keeping the two separate is what lets the
expensive table be built once while the cheap correction runs per node.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

from version_4.src.discard.classes import NUM_CLASSES, class_index_of
from version_4.src.rules.cards import DECK, position
from version_4.src.rules.constants import cached
from version_4.src.rules.limits import LAYS
from version_4.src.rules.showtable import NUM_HOLDINGS, UNSEEN_FROM_FOUR, holding_index, tables

MATRIX = 'crib_matrix'

#: the three ways to cut four cards into two unordered pairs
SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


@lru_cache(maxsize=1)
def crib_holdings() -> np.ndarray:
    """
    `(270725, 4)` of `DECK` positions, in the row order `showtable` is indexed by.

    Built by placing each combination at its own rank rather than by a running counter: the ranking
    is colexicographic and `itertools.combinations` is lexicographic, so the two orders agree only
    at the ends.
    """
    out = np.zeros((NUM_HOLDINGS, LAYS), dtype=np.int8)
    for combo in combinations(range(len(DECK)), LAYS):
        out[int(holding_index(list(combo)))] = combo
    return out


def mean_crib_scores() -> np.ndarray:
    """
    `(270725,)` — each four-card crib's mean score over the 48 starters it does not block.

    The blocker correction of §6.3, applied to the crib's own four cards: a crib cannot be its own
    starter, so the total over all 52 has those four removed before dividing.
    """
    rows = tables()[1][np.arange(NUM_HOLDINGS)]
    own = np.take_along_axis(rows, crib_holdings().astype(np.intp), axis=1).sum(axis=1)
    return (rows.sum(axis=1, dtype=np.int64) - own) / UNSEEN_FROM_FOUR


def _build() -> dict[str, np.ndarray]:
    holdings = crib_holdings().astype(np.int64)
    scores = mean_crib_scores()

    size = NUM_CLASSES * NUM_CLASSES
    totals = np.zeros(size, dtype=np.float64)
    counts = np.zeros(size, dtype=np.int64)

    for (a, b), (c, d) in SPLITS:
        mine = class_index_of(holdings[:, a], holdings[:, b]).astype(np.int64)
        theirs = class_index_of(holdings[:, c], holdings[:, d]).astype(np.int64)
        for first, second in ((mine, theirs), (theirs, mine)):
            flat = first * NUM_CLASSES + second
            totals += np.bincount(flat, weights=scores, minlength=size)
            counts += np.bincount(flat, minlength=size)

    if not counts.all():
        raise ValueError(f'{int((counts == 0).sum())} crib class pairs never occurred; the matrix '
                         f'would have holes a solver could read as zeros')
    return {'ev': (totals / counts).reshape(NUM_CLASSES, NUM_CLASSES).astype(np.float32),
            'counts': counts.reshape(NUM_CLASSES, NUM_CLASSES)}


@lru_cache(maxsize=1)
def crib_ev(rebuild: bool = False) -> np.ndarray:
    """`(169, 169)` float32 — mean crib score by `[my class, their class]`."""
    return cached(MATRIX, _build, rebuild=rebuild)['ev']


@lru_cache(maxsize=1)
def crib_counts(rebuild: bool = False) -> np.ndarray:
    """How many four-card combinations backed each cell — the rarest is the invariant worth
    keeping, since a thin cell is a noisy one."""
    return cached(MATRIX, _build, rebuild=rebuild)['counts']


if __name__ == '__main__':
    matrix, backing = crib_ev(rebuild=True), crib_counts()
    print(f'{matrix.shape} crib EV; mean {matrix.mean():.3f}, '
          f'range {matrix.min():.3f}-{matrix.max():.3f}; thinnest cell {backing.min()}')
