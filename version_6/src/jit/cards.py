"""
What a card is, as the kernels read it (DESIGN.md §3.1).

A card is one integer, `rank * suits + suit`, so rank and suit are arithmetic rather than a lookup
and a kernel holding an array of cards holds no structure it has to unpack. The deck size is a
parameter everywhere; nothing here reads a module constant.

**A card has two numeric meanings and they disagree for the court ranks.** `value_of` is what a rank
contributes to the running count; the rank index itself is what pairs and runs read. Anything
storing one integer per card gets one of the two facts wrong, so they live behind separately named
accessors and `value_of` is the only statement of `min(rank + 1, court)` in the project.
"""
from numba import njit


@njit(cache=True, inline='always')
def value_of(rank, court):
    """What `rank` adds to the running count, capped at `court`."""
    return rank + 1 if rank + 1 < court else court


@njit(cache=True, inline='always')
def rank_of(card, suits):
    """The rank of `card`."""
    return card // suits


@njit(cache=True, inline='always')
def suit_of(card, suits):
    """The suit of `card`."""
    return card % suits


@njit(cache=True, inline='always')
def card_of(rank, suit, suits):
    """The card with this rank and suit."""
    return rank * suits + suit


@njit(cache=True)
def insertion_sort(row, n):
    """Sort the first `n` entries of `row` ascending, in place."""
    for i in range(1, n):
        held = row[i]
        j = i - 1
        while j >= 0 and row[j] > held:
            row[j + 1] = row[j]
            j -= 1
        row[j + 1] = held
