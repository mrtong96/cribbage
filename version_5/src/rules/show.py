"""
The show: what a holding counts with the starter (DESIGN.md §3.3).

Four scorers over one holding plus the starter -- fifteens, pairs, runs, and the two suit rules --
and the whole of the suit dependence in cribbage is those last two. §3.3 states it and version_4's
implementation then took it as licence to drop suits and patch back only the half people remember,
which is where its nobs error came from. Both are here, in one function, with the same status.

**The rules live in `jit/show.py` and this is the readable face of them** (§6.5), the same relation
`rules/play.py` has to `jit/play.py`. Everything here converts cards to an array and calls a kernel;
nothing restates a rule, so `breakdown` itemising what `score` totals stays arithmetic within one
implementation rather than an agreement between two. §6.3's keep-class table needs 13 million show
evaluations to build and to verify, which is a minute of Python and a second of the kernel.

**The two asymmetries, which are the ones implemented wrongly most often:**

  * a **crib** flush needs all of its cards *and* the starter. There is no four-card crib flush,
    while a hand's four-card flush scores;
  * **his nobs** is the jack of the *starter's* suit, held in hand. His *heels* is a different rule
    at a different time -- the dealer's two for turning a jack (§5.3's event 2) -- and it is not
    scored here, because the show is not where it happens.

Everything takes a `Size` (§3.1). Nothing here reads a module-level constant, so the same code
scores a five-rank deck.
"""
from __future__ import annotations

import numpy as np

from version_5.src.jit import show as kernel
from version_5.src.rules.size import Size

PER_FIFTEEN = kernel.PER_FIFTEEN
PER_PAIR = kernel.PER_PAIR
PER_NOBS = kernel.PER_NOBS


def _packed(cards, size: Size):
    """`(array, n, rules, counts, ways)` -- what every kernel below takes, from a Python holding."""
    got = np.array(list(cards), dtype=np.int64)
    counts, ways = kernel.scratch_of(size)
    return got, got.shape[0], kernel.rules_of(size), counts, ways


def _histogram(ranks: list[int], size: Size):
    """
    A rank histogram from ranks that are already extracted, for the rank-only scorers.

    They are given ranks rather than cards because a caller ranking a *class* has no cards to give
    -- §6.3's keep class is a rank multiset, and `discard.py` memoizes on exactly that.
    """
    counts = np.zeros(size.ranks, dtype=np.int64)
    for rank in ranks:
        counts[rank] += 1
    _, ways = kernel.scratch_of(size)
    return counts, kernel.rules_of(size), ways


def _bare(ranks: list[int], slack: int):
    """
    A histogram and a minimal rules array for the scorers that take **no `Size`**.

    `pairs` and `runs` need none -- a pair is two equal indices and a run is consecutive ones,
    whatever the deck is -- so they size the histogram from the ranks they were handed. `slack` is
    how far past the largest rank the array must reach: runs look one past the end, pairs do not.

    Written once because it was written twice, identically but for that constant, and a histogram
    one short is a silent wrong answer rather than an index error (§3.7).
    """
    width = (max(ranks) + slack) if ranks else 1
    counts = np.zeros(width, dtype=np.int64)
    for rank in ranks:
        counts[rank] += 1
    rules = np.zeros(kernel.RULE_SLOTS, dtype=np.int64)
    rules[kernel.RANKS] = width
    return counts, rules


def fifteens(ranks: list[int], size: Size) -> int:
    """Two for every distinct subset summing to the scoring count, by **value** (§3.3)."""
    counts, rules, ways = _histogram(ranks, size)
    return int(kernel.fifteens(counts, rules, ways))


def pairs(ranks: list[int]) -> int:
    """
    Two for every distinct pair of equal rank, so a triple is six and a quad is twelve.

    Takes no `Size` because it needs none: a pair is two equal indices whatever the deck is. The
    histogram is built over `max(ranks) + 1` rather than over the deck for the same reason.
    """
    return int(kernel.pairs(*_bare(ranks, 1)))


def runs(ranks: list[int]) -> int:
    """One per card for every distinct run of three or more, counted with multiplicity (§3.3)."""
    return int(kernel.runs(*_bare(ranks, 2)))


def flush(hand: list[int], starter: int, size: Size, is_crib: bool) -> int:
    """
    Four for a hand all of one suit, five if the starter matches -- and **five only** for a crib.

    The one asymmetry in the scoring (§3.3), and the one most often implemented wrong. `is_crib` is
    a required argument rather than a default so that no caller can omit it and silently score a
    crib as a hand.
    """
    cards, n, rules, _, _ = _packed(hand, size)
    return int(kernel.flush(cards, n, starter, rules, is_crib))


def nobs(hand: list[int], starter: int, size: Size) -> int:
    """
    One for holding the jack of the starter's suit (§3.3).

    The suit-dependent rule that gets forgotten because the flush is the one people remember --
    version_4 never fixed it, at a cost of roughly +0.064 in its shows (§2.4). A deck with no jack
    scores none of these, which is the rule applying vacuously rather than a special case.
    """
    cards, n, rules, _, _ = _packed(hand, size)
    return int(kernel.nobs(cards, n, starter, rules))


def ranked(ranks: list[int], size: Size) -> int:
    """
    Everything that reads only ranks: fifteens, pairs and runs. Takes the starter's rank with them.

    Split out because it is **the expensive half and the cacheable one**. §5.4's crib basis scores
    the same four-card crib against many starters and many opponent throws, and the rank multiset
    repeats constantly while the suits do not -- so a caller can memoize this on the ranks alone.
    `score` calls it, which is what keeps that from being a second scorer (§6.5).
    """
    counts, rules, ways = _histogram(ranks, size)
    return int(kernel.ranked(counts, rules, ways))


def suited(cards: list[int], starter: int, size: Size, is_crib: bool) -> int:
    """
    The other half: the flush and his nobs. **This is the whole of the suit dependence** (§3.3).

    Naming it is worth more than the line it saves. version_4 dropped suits from its keep class and
    then patched the flush back without nobs, and the patch being partial is what cost it +0.064 --
    a mistake that is harder to make when the two rules are one function with one name.
    """
    got, n, rules, _, _ = _packed(cards, size)
    return int(kernel.suited(got, n, starter, rules, is_crib))


def score(hand, starter: int, size: Size, is_crib: bool = False) -> int:
    """
    What a holding counts with the starter. The whole of §3.3 in one place.

    `is_crib` selects the flush rule and nothing else. Everything else about a crib is identical to
    a hand, which is worth stating because the temptation is to write a second scorer for it -- and
    two scorers that can disagree is the shape §6.5 exists to prevent.
    """
    cards, n, rules, counts, ways = _packed(hand, size)
    return int(kernel.score(cards, n, starter, rules, is_crib, counts, ways))


def breakdown(hand, starter: int, size: Size, is_crib: bool = False) -> dict[str, int]:
    """
    The same score, itemised. For the trainer (§12.4) and for a failure message worth reading.

    Derived from the same kernels `score` calls rather than recomputed, so the two cannot drift: the
    test that they sum is then checking arithmetic rather than agreement between two scorers.
    """
    cards, n, rules, counts, ways = _packed(hand, size)
    kernel.tally(cards, n, starter, rules, counts)
    return {'fifteens': int(kernel.fifteens(counts, rules, ways)),
            'pairs': int(kernel.pairs(counts, rules)),
            'runs': int(kernel.runs(counts, rules)),
            'flush': int(kernel.flush(cards, n, starter, rules, is_crib)),
            'nobs': int(kernel.nobs(cards, n, starter, rules))}
