"""
The keep joint by dealing, rather than by multiplying marginals (DESIGN.md §10.1, §5.8).

`head.keeps_of` builds the prior the head solves against from each seat's keep marginal and a
`surviving` correction for the cards one seat denies the other. That correction is exact for what it
counts and is not the joint: §7.4 prices the difference at 0.0346 of win probability at the mini
corner, where solving with a sampled prior instead brings the model's claim to within 0.0002 of what
it scores.

**Sampling is affordable because canonicalisation belongs to a table, not to a deal.** The obvious
sampler sends each dealt hand through `isomorphism.index_of` to find its class, which is most of the
cost. But a hand's *keep class* under a fixed policy is a function of the hand alone, so it can be
tabulated once against a plain colexicographic index and then read with a single load. At the
standard size that is `C(52, 6) = 20,358,520` entries, 40.7 MB a seat as `int16` because 1,820 keep
classes fit, and about half a second to fill. Every deal after it costs six adds and two loads:
measured **33.5M deals a second**, against 1.4M for the canonicalising form.

The error is the multinomial one, `E[TV] = (SUM sqrt(p(1-p)) / sqrt(2*pi)) / sqrt(N)` -- measured
accurate to 8% and scaling as `N^-0.49` over four orders of magnitude at both sizes, so a halving
costs four times the deals.

**The deal comes from `jit.dealing`** (§6.5): that kernel is already a partial Fisher-Yates and
already records what its float-multiply draw costs in exactness, about `6e-15` of relative bias. A
second shuffle here would be the duplication M5 exists to remove and would not carry that note.

**Each chunk seeds its own stream inside the parallel region**, so the answer does not depend on how
chunks land on threads -- the property §8.2 asks of the sweep, that a parallel run reproduce the
serial one rather than merely resemble it.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from version_5.src.jit import dealing
from version_5.src.jit import isomorphism as iso


def binomials(deck: int, take: int) -> np.ndarray:
    """`C[n, k]` for the colex index, zero where `n < k`."""
    out = np.zeros((deck + 1, take + 1), dtype=np.int64)
    out[0, 0] = 1
    for n in range(1, deck + 1):
        out[n, 0] = 1
        for k in range(1, take + 1):
            out[n, k] = out[n - 1, k - 1] + out[n - 1, k]
    return out


@njit(cache=True, inline='always')
def colex(cards, take, binom):
    """The colexicographic index of a sorted subset: `SUM_i C(cards[i], i + 1)`."""
    got = 0
    for i in range(take):
        got += binom[cards[i], i + 1]
    return got


@njit(cache=True, inline='always')
def order(cards, take):
    """Sort a dealt hand in place. Insertion, because `take` is six."""
    for i in range(1, take):
        key = cards[i]
        j = i - 1
        while j >= 0 and cards[j] > key:
            cards[j + 1] = cards[j]
            j -= 1
        cards[j + 1] = key


@njit(cache=True, parallel=True)
def build(deck, take, suits, ranks, sizes, offsets, table, binom,
          keep_pone, keep_dealer, out_pone, out_dealer):
    """
    `colex index -> keep class`, for every hand, one canonicalisation each.

    Parallel over the largest card, which partitions the subsets exactly. The scratch `index_of`
    writes into is per thread for that reason -- one shared buffer would be a race.
    """
    width = max(suits * ranks, ranks + suits)
    for top in prange(take - 1, deck):
        scratch = np.zeros((6, width), dtype=np.int64)
        hand = np.zeros(take, dtype=np.int64)
        at = np.zeros(take, dtype=np.int64)
        for i in range(take - 1):
            at[i] = i
        hand[take - 1] = top
        while True:
            for i in range(take - 1):
                hand[i] = at[i]
            spot = colex(hand, take, binom)
            cls = iso.index_of(hand, take, suits, ranks, sizes, offsets, table, scratch)
            out_pone[spot] = keep_pone[cls]
            out_dealer[spot] = keep_dealer[cls]
            # next combination of `take - 1` cards below `top`, in lexicographic order
            slot = 0
            while slot < take - 1:
                at[slot] += 1
                if at[slot] < (top if slot == take - 2 else at[slot + 1]):
                    break
                slot += 1
            if slot == take - 1:
                break
            for back in range(slot):
                at[back] = back
    return 0


@njit(cache=True, parallel=True)
def tally(deals, chunks, seed, deck, take, binom, keep_pone, keep_dealer, classes, out):
    """Deal, index, count. `out[chunk]` is that chunk's own plane, so nothing is shared."""
    per = deals // chunks
    for c in prange(chunks):
        dealing.seed(seed + c)
        cards = np.arange(deck)
        one = np.zeros(take, dtype=np.int64)
        two = np.zeros(take, dtype=np.int64)
        for _ in range(per):
            dealing.shuffle(cards, 2 * take)
            for i in range(take):
                one[i] = cards[i]
                two[i] = cards[take + i]
            order(one, take)
            order(two, take)
            a = keep_pone[colex(one, take, binom)]
            b = keep_dealer[colex(two, take, binom)]
            out[c, a * classes + b] += 1
    return 0
