"""
Exhaustive answers, where the game is small enough to have them (DESIGN.md §7.2, §7.3).

§7.3 gives the constants and tables one authority -- the oracle -- and two methods: **exact at
mini-game sizes, sampled at full size**. `score.py` is the sampled half. This is the exact one.

The point is that a conditioning error hides comfortably inside sampling noise. version_4's shows
read 4.11 high through the flush and about +0.064 through nobs, and neither was visible against a
sampled reference -- they were found by playing real hands and noticing a discrepancy the sample
could not have resolved. An exhaustive answer has no noise to hide in.

**What is enumerable and what is not.** A full deal is not: at the mini size a deal is
`C(20, 6) x C(14, 6) x 8`, which is 931 million and not worth having. A *holding* is: every four-card
keep against every starter is 77,520 at the mini size and 13 million at the full one, both of which
run in seconds. So this module enumerates the inputs that tables are built from, which is what §7.3
actually asks of it.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations

from version_5.src.rules import show
from version_5.src.rules.cards import deck_of, rank_of, suit_of
from version_5.src.rules.size import STANDARD, Size


def holdings(size: Size = STANDARD, held: int | None = None):
    """Every distinct holding of `held` cards, with every starter it could be cut against."""
    held = size.kept if held is None else held
    deck = deck_of(size)
    for cards in combinations(deck, held):
        chosen = set(cards)
        for starter in deck:
            if starter not in chosen:
                yield cards, starter


def show_distribution(size: Size = STANDARD, is_crib: bool = False,
                      held: int | None = None) -> Counter:
    """
    The exact distribution of show scores over every holding and starter.

    Uniform over holdings, which is **not** the distribution a game produces -- a played keep is
    chosen, not dealt, and version_4's largest show error came from exactly that difference
    (§7.5). This is the unconditioned reference: what a table keyed on the holding alone must
    reproduce. Anything claiming to describe *played* hands owes a different measurement.
    """
    got: Counter = Counter()
    for cards, starter in holdings(size, held):
        got[show.score(cards, starter, size, is_crib)] += 1
    return got


def mean_show(size: Size = STANDARD, is_crib: bool = False, held: int | None = None) -> float:
    """The mean of the above, which is the one number most easily got wrong by a sampler."""
    got = show_distribution(size, is_crib, held)
    total = sum(got.values())
    return sum(score * n for score, n in got.items()) / total


def flush_rate(size: Size = STANDARD, held: int | None = None,
               distinct_ranks: bool = False) -> float:
    """
    How often a *uniform* holding is all one suit -- and **the condition matters**.

    Here because this is the baseline version_4's shows were priced against when the game produces a
    different one: a played keep is one suit **7.00%** of the time (§7.5). Having the uniform figure
    exact is what makes that gap visible rather than arguable.

    Two different uniform figures, and quoting one for the other is a small version of §7.7's
    mistake:

      * `distinct_ranks=False` -- over every four-card subset of the deck: **1.06%**. Holdings with
        a repeated rank are in the denominator and can never be flushes.
      * `distinct_ranks=True` -- over subsets whose ranks differ: **1.5625%**, exactly `4 / 4^4`,
        because the suits are then independent and four of them must agree. This is version_4's
        figure, and it is the right denominator when the keep class is a rank multiset with a flush
        bit beside it (§6.3), because that class only asks the question of distinct-ranked holdings.

    Both are correct answers to different questions, which is why the argument is not optional.
    """
    held = size.kept if held is None else held
    total = flushes = 0
    for cards in combinations(deck_of(size), held):
        if distinct_ranks and len({rank_of(card, size) for card in cards}) != held:
            continue
        total += 1
        if len({suit_of(card, size) for card in cards}) == 1:
            flushes += 1
    return flushes / total
