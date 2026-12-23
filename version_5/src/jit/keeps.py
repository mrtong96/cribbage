"""
The show's keep class, and its dense index (DESIGN.md §6.3).

§6.3 keeps **one canonicalization and a ladder of quotients under it**. The play reads no suit, so
its class is the rank multiset -- 1,820 of them. The show reads exactly two suit rules, the flush and
his nobs, so its class is `(ranks, is_flush, jack suits)` -- **3,485**, and each is *exact* for the
rules it covers rather than an approximation of the class above.

**version_4 took the play's quotient and used it for the show.** Its keep class was the 1,820 rank
multisets, blind to both suit rules, so the flush was patched back alongside it and nobs was not --
and the missing patch is where its +0.064 sits (§2.4). The patch is the tell: a class that needs one
is the wrong class for that consumer.

**The index is arithmetic, not a lookup.** version_4 canonicalized by building a code and binary
searching a sorted array of every class, so its table *was* the algorithm and cost 7.70 MB. Here the
class index is a running offset plus two nested rankings, and the only stored thing is the stratum
layout -- at most `2 x (kept + 1) x (kept + 1)` rows derived from the game's parameters, which is
why nothing here measures the deck to find out how big it is.

**How the strata come out.** With `j` jacks held the other `m = kept - j` cards spread over the
non-jack ranks, and `d` of those ranks are distinct. Two cards of a rank cannot share a suit, so a
jack's suit-count is at most `1 + d`; a flush fixes every suit, so its tuple is determined; and a
non-flush holding with one jack cannot put all `m` others in the jack's suit, because that *is* a
flush. Those three facts are the whole of why the blocks are the sizes §6.3 tabulates.

**The nobs statistic is "for each jack held, how many of my own cards share its suit"**, which is
what fixes the chance the starter matches it. Sufficient for the marginal treatment, and it would
need re-deriving if a model conditioned on more.
"""
from __future__ import annotations

import functools

import numpy as np
from numba import njit

from version_5.src.jit import ranking
from version_5.src.jit.show import JACK, NO_JACK, RANKS, SUITS

#: `spec` columns: one row per `(flush, jacks, distinct)` stratum that exists
BASE, PARTS, TUPLES, AT = 0, 1, 2, 3
SPEC_SLOTS = 4


def _tuples(flush: bool, jacks: int, distinct: int, kept: int) -> tuple[tuple[int, ...], ...]:
    """
    Every nobs tuple a `(flush, jacks, distinct)` stratum admits, in a fixed order.

    Enumerated rather than counted by formula. The constraints interact -- a cap from the distinct
    ranks, a budget from the cards held, and the exclusion that keeps a flush out of the non-flush
    strata -- and a closed form for their intersection is a thing to get wrong once and then trust.
    The enumeration is over at most `kept` jacks with counts under `kept`, so it is free.
    """
    others = kept - jacks
    if jacks == 0:
        return ((),)

    got = set()
    stack = [()]
    while stack:
        so_far = stack.pop()
        if len(so_far) == jacks:
            # a non-flush holding with one jack cannot put every other card in the jack's suit --
            # that is a flush, and it lives in the other stratum
            if not flush and jacks == 1 and so_far[0] == others and distinct == others:
                continue
            if flush and sum(so_far) != others:
                continue        # a flush fixes every suit, so every other card joins the jack
            got.add(tuple(sorted(count + 1 for count in so_far)))
            continue
        spent = sum(so_far)
        for share in range(min(distinct, others - spent) + 1):
            stack.append(so_far + (share,))
    return tuple(sorted(got))


@functools.lru_cache(maxsize=None)
def layout(size) -> tuple:
    """
    The strata, in order, each with where its block begins and how wide its pieces are.

    Returns `(spec, where, tuples, width, total)`. `where[flush, jacks, distinct]` is the stratum's
    row in `spec` or `-1`, which is how the kernel finds its block without a search.

    **Built in Python and cached**, because it is built once from the game's parameters -- §6.7's
    pattern at its smallest scale, and the same choice `ranking.binomials` makes.
    """
    jack = NO_JACK if size.jack is None else size.jack
    ranks = size.ranks - (0 if jack == NO_JACK else 1)
    kept = size.kept

    rows, blocks, base = [], [], 0
    where = np.full((2, kept + 1, kept + 1), -1, dtype=np.int64)
    for flush in (0, 1):
        for jacks in range(kept + 1):
            if jack == NO_JACK and jacks > 0:
                continue
            if flush and jacks > 1:
                continue            # one jack to a suit, so two jacks can never share one
            others = kept - jacks
            for distinct in range(kept + 1):
                if distinct > others or (distinct == 0) != (others == 0):
                    continue
                if flush and distinct != others:
                    continue        # a flush is all one suit, so no rank repeats
                got = _tuples(bool(flush), jacks, distinct, kept)
                sets = _choose(ranks, distinct)
                parts = _choose(others - 1, distinct - 1) if distinct else 1
                span = sets * parts * len(got)
                if span == 0:
                    continue
                where[flush, jacks, distinct] = len(rows)
                rows.append((base, parts, len(got), len(blocks)))
                blocks.extend(got)
                base += span

    width = max((len(one) for one in blocks), default=0)
    tuples = np.zeros((len(blocks), max(width, 1)), dtype=np.int64)
    for at, one in enumerate(blocks):
        tuples[at, :len(one)] = one
    return np.array(rows, dtype=np.int64), where, tuples, width, base


def _choose(n: int, k: int) -> int:
    """`C(n, k)`, zero where it is not defined -- the same convention `ranking.binomials` uses."""
    if k < 0 or n < 0 or k > n:
        return 0
    out = 1
    for i in range(k):
        out = out * (n - i) // (i + 1)
    return out


def count(size) -> int:
    """How many classes exist -- the size of the index range, and §6.3's 3,485."""
    return int(layout(size)[4])


def tables(size):
    """Everything `index_of` reads, packed. `(spec, where, tuples, binomial table)`."""
    spec, where, tuples, _, _ = layout(size)
    return spec, where, tuples, np.asarray(ranking.binomials(size.ranks + size.kept, size.kept))


def scratch_of(size) -> np.ndarray:
    """`int64[4, ranks + kept]` working space the caller owns, so the kernel allocates nothing."""
    return np.zeros((4, size.ranks + size.kept), dtype=np.int64)


@njit(cache=True)
def index_of(cards, kept, rules, spec, where, tuples, table, scratch):
    """
    The show class of a holding, dense in `[0, count(size))`.

    `cards[:kept]` are integers (§3.1) in any order. Returns `-1` for a holding whose stratum does
    not exist, which cannot happen for a legal holding and is a loud answer rather than a wrong one.
    """
    suits, ranks_n, jack = rules[SUITS], rules[RANKS], rules[JACK]
    counts = scratch[0]
    for rank in range(ranks_n):
        counts[rank] = 0

    jacks = 0
    flush = 1
    first = cards[0] % suits
    for i in range(kept):
        rank = cards[i] // suits
        if cards[i] % suits != first:
            flush = 0
        if jack != NO_JACK and rank == jack:
            jacks += 1
        else:
            counts[rank] += 1

    # the distinct non-jack ranks and their multiplicities, in increasing rank order and re-indexed
    # into the non-jack rank space so that the jack leaves no hole for the ranking to pay for
    distinct = 0
    chosen = scratch[1]
    multiplicity = scratch[2]
    for rank in range(ranks_n):
        if counts[rank] == 0:
            continue
        chosen[distinct] = rank if (jack == NO_JACK or rank < jack) else rank - 1
        multiplicity[distinct] = counts[rank]
        distinct += 1

    row = where[flush, jacks, distinct]
    if row < 0:
        return -1

    # the nobs tuple: each held jack's suit, and how many non-jack cards joined it
    shares = scratch[3]
    found = 0
    for i in range(kept):
        if jack == NO_JACK or cards[i] // suits != jack:
            continue
        mine = cards[i] % suits
        share = 1
        for k in range(kept):
            if k != i and cards[k] // suits != jack and cards[k] % suits == mine:
                share += 1
        shares[found] = share
        found += 1
    for i in range(1, found):                       # insertion sort; `found` is at most `kept`
        value = shares[i]
        j = i - 1
        while j >= 0 and shares[j] > value:
            shares[j + 1] = shares[j]
            j -= 1
        shares[j + 1] = value

    at = spec[row, AT]
    picked = -1
    for t in range(spec[row, TUPLES]):
        same = True
        for i in range(found):
            if tuples[at + t, i] != shares[i]:
                same = False
                break
        if same:
            picked = t
            break
    if picked < 0:
        return -1

    # which ranks, then how the cards divide among them: a set of `distinct` from the non-jack
    # ranks, and a composition of `kept - jacks` into `distinct` positive parts
    place = ranking.colex_index(chosen, distinct, table)
    parts = 0
    if distinct > 1:
        running = scratch[1]                        # reused: `chosen` is spent once ranked
        total = 0
        for i in range(distinct - 1):
            total += multiplicity[i]
            running[i] = total - 1
        parts = ranking.colex_index(running, distinct - 1, table)

    return spec[row, BASE] + (place * spec[row, PARTS] + parts) * spec[row, TUPLES] + picked
