"""
The show, compiled (DESIGN.md §3.3, §6.5, §6.6).

`rules/show.py` is the readable statement of §3.3 and this is the same rules as kernels, in the same
relation `rules/play.py` has to `jit/play.py`: **one implementation, wrapped**. The wrappers convert
cards to an array and call these; nothing restates a rule.

**Compiled because the table-building is exhaustive.** §6.3's keep class needs the expected show of
every one of 3,485 classes, found by enumerating all 270,725 four-card holdings and scoring each
against every starter -- 13 million evaluations, which is a minute of Python and a second of this.
The discard then reads a table rather than scoring at all (§5.4), so this is not the hot path of a
solve; it is what makes the thing that replaces the hot path affordable to build and to check.

Measured at 0.57 us against `rules/show.py`'s 5.36 us, **9.5x**, exact over 8,000 random holdings.

**The rank half and the suit half are separate kernels**, as they are upstairs, because exactly two
rules in cribbage read a suit and naming them is worth more than the line it saves (§3.3). `score`
calls both, so a caller wanting the itemisation calls the same functions `score` does and the two
cannot drift -- the identity `ranked + suited == score` stays arithmetic rather than an agreement
between two scorers.
"""
from __future__ import annotations

import numpy as np
from numba import njit

PER_FIFTEEN = 2
PER_PAIR = 2
PER_NOBS = 1

#: the shortest run that scores, and the shortest flush -- a flush is every card held
RUN_MINIMUM = 3

#: `rules` slots: the parts of a `Size` the show reads (§3.1), unpacked nowhere else.
#: `JACK` is `-1` where the deck has no jack, which is the rule applying vacuously rather than a flag
SUITS, RANKS, COURT, FIFTEEN, JACK = 0, 1, 2, 3, 4
RULE_SLOTS = 5

NO_JACK = -1


def rules_of(size) -> np.ndarray:
    """The parts of a `Size` the show reads, packed for a kernel."""
    out = np.zeros(RULE_SLOTS, dtype=np.int64)
    out[SUITS], out[RANKS], out[COURT] = size.suits, size.ranks, size.court
    out[FIFTEEN] = size.fifteen
    out[JACK] = NO_JACK if size.jack is None else size.jack
    return out


def scratch_of(size) -> tuple[np.ndarray, np.ndarray]:
    """
    `(counts, ways)` -- the two working arrays every call here takes, sized from the game.

    The caller owns them so that a kernel allocates nothing, which is the same contract
    `jit/isomorphism.py` and `jit/tabular` scratch follow. They are cleared on entry, so one pair
    serves a whole enumeration.
    """
    return (np.zeros(size.ranks, dtype=np.int64),
            np.zeros(size.fifteen + 1, dtype=np.int64))


@njit(cache=True, inline='always')
def tally(cards, n, starter, rules, counts):
    """Fill `counts[rank]` with how many of `cards[:n]` plus `starter` hold it. Clears first."""
    for rank in range(rules[RANKS]):
        counts[rank] = 0
    for i in range(n):
        counts[cards[i] // rules[SUITS]] += 1
    counts[starter // rules[SUITS]] += 1


@njit(cache=True, inline='always')
def fifteens(counts, rules, ways):
    """
    Two for every distinct subset summing to the scoring count, by **value** (§3.3).

    A subset-sum count over the rank histogram rather than over the cards: `ways[t]` is how many
    subsets reach `t`, built one rank at a time, and a rank held `c` times contributes through `c`
    separate passes so that four fives and a ten counts eight distinct fifteens. Values rather than
    rank indices, which is the distinction `Size.value` exists to keep (§3.1).
    """
    target = rules[FIFTEEN]
    for t in range(target + 1):
        ways[t] = 0
    ways[0] = 1
    for rank in range(rules[RANKS]):
        value = rank + 1
        if value > rules[COURT]:
            value = rules[COURT]
        for _ in range(counts[rank]):
            for t in range(target, value - 1, -1):
                ways[t] += ways[t - value]
    return PER_FIFTEEN * ways[target]


@njit(cache=True, inline='always')
def pairs(counts, rules):
    """
    Two for every distinct pair of equal rank, so a triple is six and a quad is twelve.

    `c * (c - 1)` is `PER_PAIR * C(c, 2)`, which is why those two numbers fall out rather than being
    special-cased -- three of a kind has three pairs, four has six.
    """
    got = 0
    for rank in range(rules[RANKS]):
        got += counts[rank] * (counts[rank] - 1)
    return got


@njit(cache=True, inline='always')
def runs(counts, rules):
    """
    One per card for every distinct run of three or more, counted with multiplicity (§3.3).

    Longest wins and shorter runs inside it do not also score. Multiplicity is what makes a double
    run eight: the duplicated rank forms two distinct runs and both count.

    Ace is low and runs do not wrap, which needs no code here -- ranks are indices and `K-A-2` is not
    consecutive in them (§3.1). That is the payoff for keeping value and rank apart.
    """
    got = 0
    rank = 0
    while rank < rules[RANKS]:
        if counts[rank] == 0 or (rank > 0 and counts[rank - 1] > 0):
            rank += 1                       # not the bottom of a run; it was counted from there
            continue
        length = 0
        ways = 1
        at = rank
        while at < rules[RANKS] and counts[at] > 0:
            length += 1
            ways *= counts[at]
            at += 1
        if length >= RUN_MINIMUM:
            got += length * ways
        rank = at
    return got


@njit(cache=True, inline='always')
def flush(cards, n, starter, rules, is_crib):
    """
    Four for a hand all of one suit, five if the starter matches -- and **five only** for a crib.

    The one asymmetry in the scoring (§3.3). `is_crib` is a required argument rather than a default
    so that no caller can omit it and silently score a crib as a hand.
    """
    suit = cards[0] % rules[SUITS]
    for i in range(1, n):
        if cards[i] % rules[SUITS] != suit:
            return 0
    if starter % rules[SUITS] == suit:
        return n + 1
    return 0 if is_crib else n


@njit(cache=True, inline='always')
def nobs(cards, n, starter, rules):
    """
    One for holding the jack of the *starter's* suit (§3.3).

    His *heels* is a different rule at a different time -- the dealer's two for turning a jack -- and
    it is not scored here, because the show is not where it happens.
    """
    jack = rules[JACK]
    if jack == NO_JACK:
        return 0
    wanted = starter % rules[SUITS]
    for i in range(n):
        if cards[i] // rules[SUITS] == jack and cards[i] % rules[SUITS] == wanted:
            return PER_NOBS
    return 0


@njit(cache=True, inline='always')
def ranked(counts, rules, ways):
    """Everything that reads only ranks: fifteens, pairs and runs, off one histogram."""
    return fifteens(counts, rules, ways) + pairs(counts, rules) + runs(counts, rules)


@njit(cache=True, inline='always')
def suited(cards, n, starter, rules, is_crib):
    """The other half: the flush and his nobs. **The whole of the suit dependence** (§3.3)."""
    return flush(cards, n, starter, rules, is_crib) + nobs(cards, n, starter, rules)


@njit(cache=True)
def score(cards, n, starter, rules, is_crib, counts, ways):
    """What `cards[:n]` counts with `starter`. The whole of §3.3, through the two halves above."""
    tally(cards, n, starter, rules, counts)
    return ranked(counts, rules, ways) + suited(cards, n, starter, rules, is_crib)


@njit(cache=True)
def against_every_starter(cards, n, rules, is_crib, counts, ways, held, seen):
    """
    The **total** show over every card not in `cards[:n]`, and how many those were.

    Returns `(total, starters)`; the caller divides. Kept as a sum so that an exact rational mean can
    be recovered, and so that `float32` rounding enters once at the end rather than 48 times.

    `held` is `int64[ranks * suits]` scratch marking which cards are unavailable, and `seen` is the
    same for the deck sweep. Written here rather than by the caller because a loop this hot should
    not pay a Python set lookup per starter.
    """
    deck = rules[RANKS] * rules[SUITS]
    for card in range(deck):
        held[card] = 0
    for i in range(n):
        held[cards[i]] = 1

    total = 0
    starters = 0
    for starter in range(deck):
        if held[starter] == 1:
            continue
        seen[starters] = starter
        total += score(cards, n, starter, rules, is_crib, counts, ways)
        starters += 1
    return total, starters
