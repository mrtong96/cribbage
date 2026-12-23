"""
The 169 discard-pair classes, and what a holding blocks (DESIGN.md §3.6, §6.3).

What the crib is worth depends on the two cards *the opponent* threw, and the discard solver has to
carry a distribution over that. Carrying it over physical pairs would mean 1,326 of them; carrying
it over **rank pairs plus suitedness** means 169, and loses nothing the crib can see. Suits reach
the crib score through exactly two rules — the five-card flush and his nobs — and both need only to
know whether the two thrown cards share a suit, not which.

So a class is `(low rank, high rank, suited)`, with one restriction: two cards of the same rank must
differ in suit, so a same-rank class is never suited. That gives `13 same-rank + 78 distinct
unsuited + 78 distinct suited = 169`.

**Blocking is the reason this module is not just an indexing scheme.** A player holding six cards
knows those six are not in the opponent's hand, which changes what the opponent can have thrown:
holding three fives makes a `(5, 5)` discard against you far less likely than the prior says, and a
solver that ignores that is pricing the crib against a distribution it knows to be wrong. §6.3
calls this the most expensive part of a stage-1 pass, which is why the counts here are built to be
computed for many holdings at once.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from version_4.src.rules.cards import DECK, RANKS, SUITS, Card, rank_of, suit_of

#: rank pairs times suitedness, minus the same-rank pairs that cannot be suited
NUM_CLASSES = 169

#: physical card pairs in the whole deck — every class count sums to this
NUM_PHYSICAL_PAIRS = 1326

#: cards a player can still see once they hold six (§6.3's correction to 46)
UNSEEN = len(DECK) - 6


@dataclass(frozen=True, slots=True)
class PairClass:
    """One discard class: two ranks, and whether the two cards share a suit."""

    low: int
    high: int
    suited: bool

    @property
    def same_rank(self) -> bool:
        return self.low == self.high

    @property
    def physical(self) -> int:
        """
        How many of the deck's 1,326 pairs fall in this class.

        Six for a same-rank class (`C(4,2)`), four for suited, twelve for distinct-rank unsuited.
        These are what a blocker count is read against: a class is unblocked when its remaining
        count still equals this.
        """
        if self.same_rank:
            return len(SUITS) * (len(SUITS) - 1) // 2
        return len(SUITS) if self.suited else len(SUITS) * (len(SUITS) - 1)

    def __repr__(self) -> str:
        ranks = f'{RANKS[self.low]}{RANKS[self.high]}'
        return ranks + ('s' if self.suited else '' if self.same_rank else 'o')


def all_classes() -> list[PairClass]:
    """
    Every class, in the fixed order every array in this package is indexed by.

    Same-rank classes cannot be suited — two cards of one rank must differ in suit — which is the
    whole reason the count is 169 rather than 13 x 13 x 2.
    """
    out = []
    for low in range(len(RANKS)):
        for high in range(low, len(RANKS)):
            out.append(PairClass(low, high, suited=False))
            if low != high:
                out.append(PairClass(low, high, suited=True))
    return out


CLASSES: tuple[PairClass, ...] = tuple(all_classes())

#: class index for each `(low, high, suited)`, for the per-card lookup below
_INDEX = {(c.low, c.high, c.suited): i for i, c in enumerate(CLASSES)}

#: how many physical pairs each class holds; sums to `NUM_PHYSICAL_PAIRS`
CLASS_SIZE: np.ndarray = np.array([c.physical for c in CLASSES], dtype=np.int64)


def class_index(first: Card, second: Card) -> int:
    """The class two physical cards belong to."""
    low, high = sorted((first.rank.order, second.rank.order))
    return _INDEX[(low, high, first.suit is second.suit)]


#: `(13, 13, 2)` lookup — `[low rank, high rank, suited]` -> class index
_LOOKUP: np.ndarray = np.full((len(RANKS), len(RANKS), 2), -1, dtype=np.int16)
for _c, _pair in enumerate(CLASSES):
    _LOOKUP[_pair.low, _pair.high, int(_pair.suited)] = _c
    _LOOKUP[_pair.high, _pair.low, int(_pair.suited)] = _c


def class_index_of(first, second) -> np.ndarray:
    """
    `class_index` for whole arrays of `DECK` positions.

    The scalar version is the specification; a test asserts the two agree over the entire deck, so
    the vectorized path never becomes the only statement of what a class is.
    """
    first, second = np.asarray(first), np.asarray(second)
    ranks = (rank_of(first), rank_of(second))
    suited = (suit_of(first) == suit_of(second)).astype(np.int64)
    return _LOOKUP[np.minimum(*ranks), np.maximum(*ranks), suited]


#: `(169, 3)` of `(low rank, high rank, suited)`, so the batch routine below can stay in numpy
_LAYOUT: np.ndarray = np.array([(c.low, c.high, c.suited) for c in CLASSES], dtype=np.int64)


def blocker_counts(available: np.ndarray) -> np.ndarray:
    """
    How many pairs of each class remain, given which cards are still unseen.

    Args:
        available: `(N, 13, 4)` boolean — `available[n, rank, suit]` is whether that physical card
            is still out there from holding `n`'s point of view.

    Returns:
        `(N, 169)` counts. A class with its full `CLASS_SIZE` is unblocked; zero means the holding
        makes that discard impossible.

    Vectorized over holdings on purpose. The counts depend only on the six cards held — not on the
    seat, the opponent's distribution, or anything the solver is iterating toward — so a pass
    computes them once and both seats share them, which §6.3 identifies as the saving that makes a
    stage-1 iteration affordable.
    """
    available = np.asarray(available, dtype=np.int64)
    per_rank = available.sum(axis=2)                                   # (N, 13)
    shared = np.einsum('nrs,nqs->nrq', available, available)           # (N, 13, 13) same-suit pairs

    low, high, suited = _LAYOUT[:, 0], _LAYOUT[:, 1], _LAYOUT[:, 2].astype(bool)
    both = per_rank[:, low] * per_rank[:, high]
    together = shared[:, low, high]

    counts = np.where(suited, together, both - together)
    same = low == high
    # a same-rank class is every unordered pair among that rank's survivors
    counts[:, same] = (per_rank[:, low[same]] * (per_rank[:, low[same]] - 1)) // 2
    return counts


def availability(holdings: np.ndarray) -> np.ndarray:
    """
    `(N, 13, 4)` of what each holding leaves unseen.

    Args:
        holdings: `(N, k)` of **`DECK` positions** the player holds (`cards.position`). Decoded
            through `rank_of`/`suit_of` rather than by an inline divmod, because `DECK` is
            suit-major and the obvious `// 4` reads as rank while meaning nothing of the sort.
    """
    holdings = np.asarray(holdings)
    out = np.ones((len(holdings), len(RANKS), len(SUITS)), dtype=bool)
    rows = np.arange(len(holdings))[:, None]
    out[rows, rank_of(holdings), suit_of(holdings)] = False
    return out
