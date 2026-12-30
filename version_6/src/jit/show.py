"""
The show, compiled: what a holding counts with the starter (DESIGN.md §3.3, §6.5).

Four scorers over one holding plus the starter -- fifteens, pairs, runs, and the two suit rules --
and the whole of the suit dependence in cribbage is those last two.

The counting here is over the **whole holding with multiplicity**, which is what makes it a
different rule from the play's despite the similar names: `runs` counts a set of consecutive ranks
however they are arranged and multiplies by how many of each are held, where `play.run_points`
counts the cards laid in sequence. Tariffs and the rules row come from `awards`.

**The two asymmetries, which are the ones implemented wrongly most often:**

  * a **crib** flush needs all of its cards *and* the starter; there is no four-card crib flush,
    while a hand's four-card flush scores;
  * **his nobs** is the jack of the starter's suit, held in hand. His *heels* is a different rule at
    a different time -- the dealer's two for turning a jack -- and it is not scored here, because
    the show is not where it happens.

A deck with no jack sets `JACK` to `NO_JACK` and nobs applies vacuously, rather than scoring on
whatever rank happens to sit at index ten of a five-rank deck.
"""
import numpy as np
from numba import njit

from version_6.src.jit import awards
from version_6.src.jit.awards import NO_JACK, PER_FIFTEEN, PER_NOBS, PER_PAIR, RUN_MINIMUM
from version_6.src.jit.cards import rank_of, suit_of, value_of


def scratch_of(size):
    """Working space one call needs: a rank histogram and a buffer for the shown ranks."""
    return (np.zeros(size.ranks, dtype=np.int64), np.zeros(size.shown, dtype=np.int64))


@njit(cache=True, inline='always')
def tally(ranks, n, counts):
    """Fill `counts[rank]` with how many of `ranks[:n]` hold it. Clears first."""
    for i in range(counts.shape[0]):
        counts[i] = 0
    for i in range(n):
        counts[ranks[i]] += 1


@njit(cache=True)
def fifteens(ranks, n, rules):
    """
    What the fifteens score: two for **every** subset summing to fifteen, not just the first.

    Enumerated over subsets rather than counted by a formula, because the subsets that reach fifteen
    have no structure to exploit -- four fives and a ten make eight of them.
    """
    want = rules[awards.FIFTEEN]
    court = rules[awards.COURT]
    got = 0
    for mask in range(1, 1 << n):
        total = 0
        for i in range(n):
            if mask & (1 << i):
                total += value_of(ranks[i], court)
                if total > want:
                    break
        if total == want:
            got += PER_FIFTEEN
    return got


@njit(cache=True)
def pairs(counts, rules):
    """What the pairs score: the pairs among equal ranks, so three of a kind pay six."""
    got = 0
    for rank in range(rules[awards.RANKS]):
        held = counts[rank]
        if held > 1:
            got += PER_PAIR * held * (held - 1) // 2
    return got


@njit(cache=True)
def runs(counts, rules):
    """
    What the runs score: one a card for the longest consecutive block, times how many of each.

    Only a maximal block counts, so a run of four does not also pay the runs of three inside it;
    and the multiplicities multiply, so a double run of three pays six.
    """
    got = 0
    rank = 0
    ranks = rules[awards.RANKS]
    while rank < ranks:
        if counts[rank] == 0:
            rank += 1
            continue
        stop = rank
        ways = 1
        while stop < ranks and counts[stop] > 0:
            ways *= counts[stop]
            stop += 1
        length = stop - rank
        if length >= RUN_MINIMUM:
            got += length * ways
        rank = stop
    return got


@njit(cache=True)
def flush(cards, n, starter, rules, is_crib):
    """
    What the flush scores, which differs between a hand and the crib.

    A hand scores `n` where its own cards share a suit and `n + 1` where the starter matches too.
    A crib scores only the second: there is no four-card crib flush.
    """
    suits = rules[awards.SUITS]
    first = suit_of(cards[0], suits)
    for i in range(1, n):
        if suit_of(cards[i], suits) != first:
            return 0
    if suit_of(starter, suits) == first:
        return n + 1
    return 0 if is_crib else n


@njit(cache=True)
def nobs(cards, n, starter, rules):
    """What his nobs scores: the jack of the starter's suit, held in hand."""
    jack = rules[awards.JACK]
    if jack == NO_JACK:
        return 0
    suits = rules[awards.SUITS]
    want = suit_of(starter, suits)
    for i in range(n):
        if rank_of(cards[i], suits) == jack and suit_of(cards[i], suits) == want:
            return PER_NOBS
    return 0


@njit(cache=True)
def score(cards, n, starter, rules, scratch_counts, scratch_ranks, is_crib):
    """What `cards[:n]` count with `starter`."""
    suits = rules[awards.SUITS]
    for i in range(n):
        scratch_ranks[i] = rank_of(cards[i], suits)
    scratch_ranks[n] = rank_of(starter, suits)
    tally(scratch_ranks, n + 1, scratch_counts)
    return (fifteens(scratch_ranks, n + 1, rules)
            + pairs(scratch_counts, rules)
            + runs(scratch_counts, rules)
            + flush(cards, n, starter, rules, is_crib)
            + nobs(cards, n, starter, rules))


@njit(cache=True)
def against_every_starter(cards, n, rules, scratch_counts, scratch_ranks, is_crib, out):
    """
    `score` against every starter the holding does not already hold, written into `out`.

    `out[card]` is `-1` where that card is in the holding and so cannot be the starter. This is what
    makes a keep's whole show distribution one call rather than one a starter.
    """
    deck = rules[awards.RANKS] * rules[awards.SUITS]
    for starter in range(deck):
        held = False
        for i in range(n):
            if cards[i] == starter:
                held = True
                break
        if held:
            out[starter] = -1
        else:
            out[starter] = score(cards, n, starter, rules, scratch_counts, scratch_ranks, is_crib)
    return deck


@njit(cache=True)
def ranked_crib(five, rules, counts, ranks):
    """
    Fifteens, pairs and runs of a crib holding `five[0]` and `five[1]`, for every rank of the
    other two cards and the cut, as `[(ra * R + rb) * R + rc]`: the part of `score` that reads
    ranks only, so `crib_over_throws` adds the suit rules and is exactly `score`.
    """
    suits = rules[awards.SUITS]
    top = rules[awards.RANKS]
    out = np.zeros(top * top * top, dtype=np.int64)
    ranks[0] = rank_of(five[0], suits)
    ranks[1] = rank_of(five[1], suits)
    for ra in range(top):
        for rb in range(top):
            for rc in range(top):
                ranks[2] = ra
                ranks[3] = rb
                ranks[4] = rc
                tally(ranks, 5, counts)
                out[(ra * top + rb) * top + rc] = (fifteens(ranks, 5, rules) + pairs(counts, rules)
                                                   + runs(counts, rules))
    return out


@njit(cache=True)
def crib_over_throws(pool, held, pair, kept, rules, counts, ranks, five, odds, out):
    """
    The crib's whole distribution over every throw the opponent could have made, in one call.

    `five[0]` and `five[1]` are the hero's own two, which the caller sets; this fills the other
    two and the cut. Each pair the opponent could throw is weighted by how often the sweep saw it
    (`pair`), reweighted by `kept` for the four cards the hero holds -- a throw the sweep saw
    often is still unlikely if the hands that made it usually kept a card the hero has -- and
    each remaining card is then a candidate cut weighted by how often it was *not* kept beside
    that throw.

    `odds` is scratch one entry a pool card, and `out` is cleared here and left as weights rather
    than as a distribution, since only the caller knows what it is a share of.
    """
    n = pool.shape[0]
    for at in range(out.shape[0]):
        out[at] = 0.0
    #: fifteens, pairs and runs read ranks alone, and the hero's two are fixed for the call, so
    #: they are tabulated once over the other three ranks rather than counted for every throw
    #: and cut -- 13^3 counts in place of ~48,000. The suit rules (flush, nobs) stay per card
    base = ranked_crib(five, rules, counts, ranks)
    suits = rules[awards.SUITS]
    top = rules[awards.RANKS]
    for i in range(n):
        a = pool[i]
        for j in range(i + 1, n):
            b = pool[j]
            #: **the two denominators are different and both are `pair`**: `weight` stops being
            #: a count of anything below, so an odds taken against it would divide by the
            #: correction rather than by what the sweep saw
            swept = pair[a, b]
            if swept <= 0.0:
                continue
            weight = swept
            for at in range(held.shape[0]):
                share = 1.0 - kept[a, b, held[at]] / swept
                weight *= share if share > 0.0 else 0.0
            if weight <= 0.0:
                continue
            five[2] = a
            five[3] = b
            mass = 0.0
            for k in range(n):
                card = pool[k]
                if card == a or card == b:
                    odds[k] = 0.0
                    continue
                share = 1.0 - kept[a, b, card] / swept
                if share < 0.0:
                    share = 0.0
                odds[k] = share
                mass += share
            if mass <= 0.0:
                continue
            scale = weight / mass
            for k in range(n):
                if odds[k] <= 0.0:
                    continue
                cut = pool[k]
                got = (base[(rank_of(a, suits) * top + rank_of(b, suits)) * top + rank_of(cut, suits)]
                       + flush(five, 4, cut, rules, True) + nobs(five, 4, cut, rules))
                out[got] += odds[k] * scale
