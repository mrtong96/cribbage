"""
What a keep is worth at the show, per class (DESIGN.md §6.3, §5.4, §6.7).

§5.4 prices fifteen splits of a six-card hand, and the hand term of each is what the keep counts
against the starter. Computed per decision that is `kept` holdings times every unseen starter of
`show.score` -- **83 ms a decision at the standard size, 95% of it here**, which is 22 hours for the
962,988 hand classes of a single board and therefore not a thing that can be computed per decision.

So it is a table: `E[show | keep class]` over §6.3's 3,485 classes, and the discard reads it. The
class is *exact* for what the show reads, which is the point of §6.3's ladder -- this is not a
coarsening that trades accuracy for size, it is the coarsest statistic the rules can distinguish.
Verified exhaustively rather than argued: all 270,725 four-card holdings agree with their class.

**Nothing maps class to cards.** version_4 stored its discard node table -- 962,988 entries, 7.70 MB
-- because its canonicalization *was* a binary search over that table. `jit/keeps.py` indexes
arithmetically, so what is stored here is one number a class and the index is computed, not looked
up. At the standard size that is 3,485 sums and 3,485 counts.

**One approximation enters, and §10.1 names it.** The table conditions on the keep alone, so the
starter is uniform over the deck minus four rather than minus the hero's six. `drift` measures what
that costs against the exact per-hand value.
"""
from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numba import njit

from version_5.src.jit import keeps, ranking
from version_5.src.jit import show as kernel
from version_5.src.rules.size import Size
from version_5.src.store import artifact, parallel

#: sums are exact integers and counts are exact integers, so a stored table is exact. `float32`
#: enters once, when a caller divides -- not 48 times on the way in
STORED = np.int64


@njit(cache=True)
def sweep(start, stop, kept, deck, rules, spec, where, tuples, table, over_deck,
          scratch, counts, ways, held, seen, cards, total, starters):
    """
    Walk holdings `[start, stop)` in colex order, accumulating the show per class.

    **A range rather than the whole enumeration**, which is what lets the build be split across
    processes: a worker unranks its first holding and steps from there, so no worker has to
    enumerate the ones before it to find where it begins.

    A class reached twice is computed twice and written twice with the same answer, since the class
    is sufficient for the show. That redundancy is bounded by how many classes straddle a chunk
    boundary and is why merging is a maximum rather than a sum.

    **Two binomial tables, and they are not interchangeable.** `table` ranks *ranks* inside a class
    and reaches `ranks + kept`; `over_deck` ranks *cards* and has to reach the whole deck. Passing
    the first where the second belongs unranks to a holding with **repeated cards**, and the class
    index takes that without complaint -- four copies of one card is a legal rank multiset. So the
    start is checked for being strictly increasing rather than trusted: the failure it catches is
    silent corruption of one chunk's rows, which is exactly the kind of thing a split build hides.
    """
    ranking.colex_unindex(start, kept, over_deck, cards)
    for i in range(kept):
        if cards[i] >= deck or (i > 0 and cards[i] <= cards[i - 1]):
            return -1
    for _ in range(stop - start):
        index = keeps.index_of(cards, kept, rules, spec, where, tuples, table, scratch)
        if index < 0:
            return -1
        if starters[index] == 0:
            got, n = kernel.against_every_starter(cards, kept, rules, False,
                                                  counts, ways, held, seen)
            total[index] = got
            starters[index] = n

        # the colex successor: raise the lowest card that has room, and reset everything under it
        at = 0
        while at < kept:
            ceiling = deck if at == kept - 1 else cards[at + 1]
            if cards[at] + 1 < ceiling:
                break
            at += 1
        if at == kept:
            break
        cards[at] += 1
        for i in range(at):
            cards[i] = i
    return 0


def _chunk(args) -> tuple[np.ndarray, np.ndarray]:
    """One worker's range. Top level so that it survives pickling to a spawned process."""
    size, start, stop = args
    spec, where, tuples, table = keeps.tables(size)
    rules = kernel.rules_of(size)
    counts, ways = kernel.scratch_of(size)
    n = keeps.count(size)
    total = np.zeros(n, dtype=STORED)
    starters = np.zeros(n, dtype=STORED)
    over_deck = np.asarray(ranking.binomials(size.deck, size.kept))
    got = sweep(start, stop, size.kept, size.deck, rules, spec, where, tuples, table, over_deck,
                keeps.scratch_of(size), counts, ways,
                np.zeros(size.deck, dtype=np.int64), np.zeros(size.deck, dtype=np.int64),
                np.zeros(size.kept, dtype=np.int64), total, starters)
    if got < 0:
        raise ValueError(f'a holding of {size} indexed outside its class range')
    return total, starters


def build(size: Size, workers: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    The table, by enumerating every holding once. Returns `(total, starters)` per class.

    **`workers` is measured, not assumed.** The whole enumeration is one compiled sweep and the
    standard size runs it in about 1.3 s, so a process pool spends more on spawning than the work
    costs -- `None` therefore means "in this process". §6.8's rule about optimizing the resource that
    binds applies to parallelism too: this one is not bound by cores. It is a parameter because the
    shape of the job is embarrassingly parallel and a larger deck would change the answer, and
    `drift` and the crib basis are where the same split does pay.
    """
    rounds = int(ranking.binomials(size.deck, size.kept)[size.deck, size.kept])
    n = keeps.count(size)
    # a pool inside a pool: `store.parallel` owns which signal detects it, and why the one this
    # used to test made every `workers=N` call silently serial
    workers = parallel.allowed(workers)
    if workers == 1:
        return _chunk((size, 0, rounds))

    edges = np.linspace(0, rounds, workers + 1).astype(np.int64)
    jobs = [(size, int(edges[i]), int(edges[i + 1])) for i in range(workers)
            if edges[i + 1] > edges[i]]

    # the platform's default start method rather than `fork`: see `crib.build` for why forcing it
    # crashes every child once numba has initialised threads, and why that trap stays hidden
    with mp.get_context().Pool(len(jobs)) as pool:
        got = pool.map(_chunk, jobs)

    # a class seen by two workers carries the same numbers from both, so the merge is a maximum
    # rather than a sum -- a sum would double every class that straddled a boundary
    total = np.zeros(n, dtype=STORED)
    starters = np.zeros(n, dtype=STORED)
    for one, many in got:
        np.maximum(total, one, out=total)
        np.maximum(starters, many, out=starters)
    return total, starters


@dataclass(frozen=True, slots=True)
class Shows:
    """
    `E[show | keep class]`, and the class index that reaches it.

    Stored as exact sums and counts rather than as a mean, so the table is integral and a caller
    dividing chooses its own width. §6.9 owns which intermediate needs what.
    """

    size: Size
    total: np.ndarray
    starters: np.ndarray

    def __post_init__(self) -> None:
        if (self.starters <= 0).any():
            raise ValueError('a class with no starters means the table was not built through')

    @property
    def classes(self) -> int:
        return int(self.total.shape[0])

    def at(self, index: int) -> float:
        """The expected show of a class, by index."""
        return float(self.total[index]) / float(self.starters[index])

    def indexer(self):
        """
        A closure from cards to class index, holding the tables and scratch one call needs.

        Returned rather than exposed as a method because the arrays are the caller's working space:
        a `Shows` handed to two threads would otherwise share one scratch buffer silently.
        """
        spec, where, tuples, table = keeps.tables(self.size)
        rules = kernel.rules_of(self.size)
        scratch = keeps.scratch_of(self.size)
        cards = np.zeros(self.size.kept, dtype=np.int64)

        def index(holding) -> int:
            cards[:] = list(holding)
            return int(keeps.index_of(cards, self.size.kept, rules, spec, where, tuples,
                                      table, scratch))
        return index

    def __repr__(self) -> str:
        mean = float(self.total.sum()) / float(self.starters.sum())
        return f'<Shows over {self.classes} classes, unweighted mean {mean:.3f}>'


def table_for(size: Size, path=None, workers: int | None = None) -> Shows:
    """
    The show table for a size, built once and kept (§6.7).

    **Keyed to the size and to the scorer's own constants**, so a change to the flush rule refuses
    the stored table rather than serving a stale one. `generator` names what would rebuild it,
    because an artifact nobody can regenerate is a constant nobody can check.
    """
    if path is None:
        total, starters = build(size, workers)
        return Shows(size, total, starters)

    keyed_to = artifact.digest_of(size, kernel.PER_FIFTEEN, kernel.PER_PAIR, kernel.PER_NOBS)
    stored = artifact.cached(
        path, lambda: dict(zip(('total', 'starters'), build(size, workers))),
        generator='model.shows.table_for', keyed_to=keyed_to)
    return Shows(size, stored['total'], stored['starters'])


def drift(shows: Shows, held, size: Size) -> list[tuple[tuple[int, ...], float, float]]:
    """
    What the table's conditioning costs on one hand: `(keep, table value, exact value)` per split.

    The table conditions on the keep alone, so its starter is uniform over `deck - kept` cards; the
    exact value conditions on all six, over `deck - dealt`. **The gap is the two thrown cards**, and
    it is the same shape of approximation as §5.4's crib basis -- named here rather than absorbed,
    and measured rather than assumed small.
    """
    index = shows.indexer()
    rules = kernel.rules_of(size)
    counts, ways = kernel.scratch_of(size)
    cards = np.zeros(size.kept, dtype=np.int64)
    unseen = [card for card in range(size.deck) if card not in set(held)]

    out = []
    for throw in combinations(held, size.thrown):
        keep = tuple(card for card in held if card not in throw)
        cards[:] = keep
        exact = sum(kernel.score(cards, size.kept, starter, rules, False, counts, ways)
                    for starter in unseen) / len(unseen)
        out.append((keep, shows.at(index(keep)), float(exact)))
    return out
