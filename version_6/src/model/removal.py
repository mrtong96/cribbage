"""
Card removal between the seats: the pair weight that makes the window one deck (DESIGN.md §4.6b).

**The window solve gives each seat its own reach and weights a pair of holdings by their
product**, which is two decks: the belief about the opponent never hears what the mover holds.
The joint deal is that product times

    c(p, d) = prod over ranks of C(S - p_r, d_r) / C(S, d_r)

for the two whole keeps `p` and `d` (`S` suits), up to a constant -- the ways one deck deals both,
over the ways two decks would. Measured, the two-deck strategy is exploitable by 0.157 a hand at
`STANDARD` in the one-deck game against 0.057 in its own, and a solve that carries `c` reaches
0.045.

**It enters in two places and nowhere else**, because the window's values all come from its
leaves. Every leaf matrix `[pone class][dealer class]` names two whole keeps -- what each seat
holds there and what it has laid -- so scaling each cell by `c / Z` makes every counterfactual
value the joint game's (`leaf_pairs`). And at a leaf where one seat holds a single card, the seat
holding two picks against a belief over that card, which must be its own conditional and not one
shared by every class it might hold (`kernel_pairs`, read by `jit/sweep.resolve_21`).

**First order**: a keep came out of a six-card deal and the starter is cut from what is left, and
neither the throw nor the starter is in `c`.

**Unless the starter is given** (`starter`, a rank), which is a game in which both seats know the
cut's rank before the play -- the per-cut heads of DESIGN.md §4.6b. Given the two keeps the cut is
uniform over the rest of the deck, so `P(its rank is s | p, d) = (S - p_s - d_s) / (N - 8)` to the
same first order, and `c` is multiplied by the numerator. Summed over `s` the factor is the
constant `N - 8`, so the thirteen conditioned games weight the deals exactly as the blind one does.

**Undealable rows get zero.** A class of the index space that the deck cannot deal, or a held
class that with the ranks already laid would need a fifth card of a rank, is not a pair the
deal produces -- its weight is zero rather than a neighbour's.
"""
import functools
from math import comb

import numpy as np

from version_6.src.jit import indexing
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import Size


@functools.lru_cache(maxsize=16)
def ratios(size: Size) -> np.ndarray:
    """
    `C(S - a, b) / C(S, b)`, indexed by two rank counts. The last row and column are a sentinel
    for a count the deck cannot have, and are zero.
    """
    wide = max(size.suits, size.kept) + 2
    out = np.zeros((wide, wide))
    for a in range(size.suits + 1):
        for b in range(size.suits - a + 1):
            out[a, b] = comb(size.suits - a, b) / comb(size.suits, b)
    out.flags.writeable = False
    return out


@functools.lru_cache(maxsize=64)
def counts(size: Size, held: int) -> np.ndarray:
    """Each `PEGGING` class of `held` cards as rank counts; an undealable class is all sentinel."""
    sentinel = ratios(size).shape[0] - 1
    holdings = indexing.holdings(size, indexing.PEGGING, held)
    out = np.zeros((len(holdings), size.ranks), dtype=np.int64)
    for at, holding in enumerate(holdings):
        if holding is None:
            out[at] = sentinel
            continue
        for card in holding:
            out[at, card // size.suits] += 1
    out.flags.writeable = False
    return out


def whole(size: Size, held: int, classes, laid) -> np.ndarray:
    """The whole keep each class is part of, as rank counts: what is held plus `laid`."""
    sentinel = ratios(size).shape[0] - 1
    got = counts(size, held)[np.asarray(classes, dtype=np.int64)].copy()
    for rank in laid:
        got[:, int(rank)] += 1
    return np.minimum(got, sentinel)


def pair(size: Size, mine, theirs, starter=None) -> np.ndarray:
    """
    `c` over every row of `mine` against every row of `theirs`, both rank-count matrices -- times
    the cards of rank `starter` the two keeps leave in the deck, where a starter is given.
    """
    table = ratios(size)
    out = np.ones((mine.shape[0], theirs.shape[0]))
    for rank in range(size.ranks):
        out *= table[mine[:, rank][:, None], theirs[:, rank][None, :]]
    if starter is not None:
        left = size.suits - mine[:, int(starter)][:, None] - theirs[:, int(starter)][None, :]
        out *= np.maximum(left, 0)
    return out


def root_pairs(size: Size, root_class, starter=None) -> np.ndarray:
    """`c` over the root's compacted axes, `[pone row][dealer row]`: what `Z` is read against."""
    return pair(size, whole(size, size.kept, root_class[PONE], ()),
                whole(size, size.kept, root_class[DEALER], ()), starter)


def leaf_pairs(size: Size, nodes, leaves, rows, cols, dtype=np.float32,
               starter=None) -> np.ndarray:
    """
    `c` for every cell a resolve writes, laid out as `Tabulated.base_at` lays the leaves.

    `rows` and `cols` are `(starts, counts, classes)` as the tabulate holds them; `leaves` the
    window indices in resolve order. Unnormalised: `Z` depends on the prior and so on the solve.
    """
    total = int((rows[1] * cols[1]).sum())
    out = np.zeros(total, dtype=dtype)
    running = 0
    for at, index in enumerate(leaves):
        node = nodes[index]
        r0, rn = int(rows[0][at]), int(rows[1][at])
        c0, cn = int(cols[0][at]), int(cols[1][at])
        if rn and cn:
            held = (size.kept - len(node.laid[PONE]), size.kept - len(node.laid[DEALER]))
            got = pair(size, whole(size, held[PONE], rows[2][r0:r0 + rn], node.laid[PONE]),
                       whole(size, held[DEALER], cols[2][c0:c0 + cn], node.laid[DEALER]),
                       starter)
            out[running:running + rn * cn] = got.ravel()
        running += rn * cn
    return out


def kernel_pairs(size: Size, nodes, leaves, told, starter=None) -> tuple:
    """
    `(weights, at)`: per leaf where one seat holds one card, `K[p, d]` over the full class spaces
    the kernel walks -- `p` the two-card holder's class, `d` the one-card holder's, each completed
    by what that seat has laid. `at` is `-1` where nobody holds one card, which the kernel reads
    as no weighting.

    **One block per pair of laid multisets, shared.** `K` reads nothing of a leaf but the ranks
    each seat has laid, and 657,589 leaves at `STANDARD` hold far fewer such pairs -- one block a
    leaf was 778M weights against 49M shared.
    """
    at = np.full(len(leaves), -1, dtype=np.int64)
    chunks, running, made = [], 0, {}
    twos = np.arange(counts(size, 2).shape[0])
    ones = np.arange(counts(size, 1).shape[0])
    for slot, index in enumerate(leaves):
        seat = int(told[slot])
        if seat < 0:
            continue
        node = nodes[index]
        key = (tuple(sorted(node.laid[1 - seat])), tuple(sorted(node.laid[seat])))
        if key not in made:
            got = pair(size, whole(size, 2, twos, key[0]), whole(size, 1, ones, key[1]),
                       starter).ravel()
            made[key] = running
            chunks.append(got)
            running += got.size
        at[slot] = made[key]
    weights = np.concatenate(chunks) if chunks else np.zeros(0)
    return weights, at
