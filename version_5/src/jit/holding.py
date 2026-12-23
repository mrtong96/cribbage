"""
A holding as a nibble-packed rank multiset (DESIGN.md §6.6).

§6.6's third duplication: version_4 carried **two representations of a holding with the same three
operations on each** -- `kernel._distinct` and `_remove` over an array of ranks, and `tail_table._nib`,
`_held` and `_drop` over a nibble-packed integer -- "because the two modules chose different
representations without the choice being made anywhere."

**This is that choice.** A holding is four bits per rank, counting how many of that rank are held,
low rank in the low nibble. That representation is picked over the rank array because it is the one
that is also a *key*: it is a single `int64`, it compares and hashes in one instruction, and it makes
§6.6's second duplication disappear rather than merely sharing it -- a holding no longer has to be
packed into a key because it already is one.

**Nothing here reads a suit**, matching `jit/play.py`: during the play a holding is a multiset of
ranks and the suits are irrelevant (§3.2). The show is different and stays on cards (§3.3).

Two bounds, both checked where a caller can supply bad data and assumed inside the kernels:

  * at most **16 ranks**, since sixteen nibbles fill an `int64`;
  * at most **15 of any one rank**, and at most 15 cards in total, because `total` and `distinct`
    sum the nibbles by multiplication and that sum lands in a single nibble.

Both hold comfortably for cribbage -- thirteen ranks, four suits, six cards dealt -- and both are far
enough from the real values that a size parameter would have to be absurd to reach them (§3.1).
"""
from __future__ import annotations

import numpy as np
from numba import njit

#: bits per rank
NIBBLE = 4
#: the most ranks an int64 holding can carry
MAX_RANKS = 16
#: the largest count a nibble holds, and the largest total `total`/`distinct` can report
MAX_COUNT = 15

#: one bit set in the low position of every nibble. Used to sum nibbles by multiplication
ONES = np.int64(0x1111111111111111)
#: the low bit of every nibble, after a nibble has been reduced to "is it nonzero"
LOW_BITS = np.int64(0x1111111111111111)


@njit(cache=True, inline='always')
def count_of(holding, rank):
    """How many of `rank` are held."""
    return (holding >> (rank * NIBBLE)) & np.int64(0xF)


@njit(cache=True, inline='always')
def has(holding, rank):
    """Whether any of `rank` is held."""
    return count_of(holding, rank) > 0


@njit(cache=True, inline='always')
def add(holding, rank):
    """One more of `rank`. The caller owns the bound: a sixteenth would carry into the next rank."""
    return holding + (np.int64(1) << (rank * NIBBLE))


@njit(cache=True, inline='always')
def remove(holding, rank):
    """
    One fewer of `rank`.

    Subtracting from a rank that is not held **borrows from the next rank**, silently corrupting the
    holding rather than failing -- exactly §3.7's shape. The caller checks `has` first; `rules/`
    owns that check for anything a person supplies (§6.5's split).
    """
    return holding - (np.int64(1) << (rank * NIBBLE))


@njit(cache=True, inline='always')
def total(holding):
    """
    How many cards are held.

    Sums the nibbles by multiplying: every nibble ends up added into the top one, which is then read
    off. Valid while the sum is at most 15, which `MAX_COUNT` records. The `& 0xF` matters -- the
    multiplication overflows into the sign bit, so the shift is arithmetic and would carry ones down.
    """
    return ((holding * ONES) >> 60) & np.int64(0xF)


@njit(cache=True, inline='always')
def distinct(holding):
    """
    How many *different* ranks are held.

    Reduces each nibble to one bit -- nonzero or not -- then sums those the same way. The OR chain is
    how a nibble is tested without a branch per rank.
    """
    nonzero = (holding | (holding >> 1) | (holding >> 2) | (holding >> 3)) & LOW_BITS
    return ((nonzero * ONES) >> 60) & np.int64(0xF)


@njit(cache=True, inline='always')
def pack_ranks(ranks, count):
    """Build a holding from `ranks[:count]`, which need not be sorted or distinct."""
    holding = np.int64(0)
    for i in range(count):
        holding = add(holding, ranks[i])
    return holding


@njit(cache=True, inline='always')
def pack_cards(cards, count, suits):
    """Build a holding from `cards[:count]`, taking the rank of each (§3.1's card layout)."""
    holding = np.int64(0)
    for i in range(count):
        holding = add(holding, cards[i] // suits)
    return holding


@njit(cache=True)
def unpack(holding, ranks, out):
    """
    Write the held ranks into `out`, ascending, one entry per card. Returns how many.

    The inverse of `pack_ranks` up to order, which is the whole of what a multiset preserves.
    """
    n = 0
    for rank in range(ranks):
        for _ in range(count_of(holding, rank)):
            out[n] = rank
            n += 1
    return n


def empty() -> np.int64:
    """An empty holding. Uncompiled because naming a zero is not a rule."""
    return np.int64(0)


def check(size) -> None:
    """
    Refuse a `Size` this representation cannot carry, at the boundary rather than in a kernel.

    Called by `rules/`, not by kernels: §6.5 puts the checking of anything a person supplies on the
    readable side, so the compiled path never pays for it.
    """
    if size.ranks > MAX_RANKS:
        raise ValueError(
            f'a packed holding carries at most {MAX_RANKS} ranks, and this size has {size.ranks}')
    if size.suits > MAX_COUNT:
        raise ValueError(
            f'a packed holding carries at most {MAX_COUNT} of one rank, and this size has '
            f'{size.suits} suits')
    if size.dealt > MAX_COUNT:
        raise ValueError(
            f'`total` reports at most {MAX_COUNT} cards, and this size deals {size.dealt}')
