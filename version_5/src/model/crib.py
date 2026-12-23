"""
What a crib is worth, given **both** throws (DESIGN.md §5.4, §6.3, §10.1).

The crib is the only part of a discard whose value the thrower does not control: four cards arrive,
two from each seat, and the dealer scores whatever they make together. So the price of a throw
depends on the *other* throw, and §5.4's basis needs that dependency rather than an average over it.

`Crib.joint[mine, theirs, c]` is how often a crib scores `c` when my two cards fall in throw class
`mine` and theirs in `theirs`, over every starter and every physical realisation of both classes.
Three properties make it the right object:

  * it is **symmetric**, because a crib does not record who contributed which pair;
  * it is **exact within the classes**, enumerated rather than sampled from representatives;
  * it carries the whole **distribution** and not its mean, because §5.4's `U` is affine only under
    the EV objective and win probability reads the spread (§3.5).

**Two corrections, and they are deliberately separate.** This table does not know that a seat can see
its own cards -- hold three fives and only one is left in the deck, so a `(5,5)` throw against you is
**impossible**, not merely unlikely, and nothing here says so. That is the shape of the correction
and the reason it is worth making exactly: blocking produces hard zeros, and a class the opponent
cannot hold contributes nothing rather than a little. `available` does it by inclusion/exclusion over
the cards held; the opponent's *policy* is a separate weight again. Keeping the two apart is what
lets the expensive table be built once while the cheap corrections run per hand, and it is the
arrangement version_3 and version_4 both arrived at.

**Measured at the standard size, against the marginal this replaces** (§10.1): blocking alone moves a
crib estimate by **0.186 points** and conditioning on the opponent's policy by a further **0.522**,
for a net 0.336 on a dealer's own crib -- roughly five times §4.5's per-player budget once converted
to win probability, and a bias rather than noise.

**The two corrections must be applied together, and applying one is worse than applying neither.**
They push in opposite directions -- blocking raises a crib estimate, a policy-throwing villain lowers
it -- so the marginal's two errors were partly cancelling. §7.4's audit, at the mini size:

| what the crib knows | gap to what the rules paid |
| --- | --- |
| neither (the marginal M11 shipped) | +0.855 |
| blocking only, villain still uniform | **+1.416** |
| blocking and the villain's own policy | **+0.512** |

So `opponent` defaulting to `None` is **not the safe setting**, it is the absence of information:
it is right only while no policy exists to ask, and §5.8's loop is what supplies one. A test pins
this, because the tempting simplification -- drop the policy term, keep the exact correction -- is
the row in the middle.
"""
from __future__ import annotations

import multiprocessing as mp
from itertools import combinations

import numpy as np
from numba import njit

from version_5.src.jit import isomorphism as iso
from version_5.src.jit import show as kernel
from version_5.src.rules.cards import deck_of
from version_5.src.rules.size import Size
from version_5.src.store import artifact, parallel


def classes(size: Size) -> int:
    """How many throw classes exist -- 169 at the standard size (§6.3)."""
    return int(iso.count(size.thrown, size.suits, size.ranks))


def indexer(size: Size):
    """
    A closure from a throw to its suit-isomorphism class.

    Through `jit.isomorphism` rather than a local "same suit or not" test: a second canonicalization
    is a second thing that can disagree (§6.5). Returned as a closure because the tables and scratch
    are working space, and one shared between threads would be a silent corruption.
    """
    sizes, offsets, spans, table = iso.tables(size.thrown, size.suits, size.ranks)
    scratch = np.zeros((5, max(size.suits * size.ranks, size.ranks + size.suits)), dtype=np.int64)
    cards = np.zeros(size.thrown, dtype=np.int64)

    def index(throw) -> int:
        cards[:] = sorted(throw)
        return int(iso.index_of(cards, size.thrown, size.suits, size.ranks,
                                sizes, offsets, table, scratch))
    return index


def pair_counts(size: Size):
    """
    `(per_class, per_card)` -- how many physical pairs each class holds, and how many contain a card.

    The two tables `available` needs, and the whole of what makes the inclusion/exclusion exact.
    Built once from the deck; `per_class` sums to `C(deck, 2)` by construction.
    """
    index = indexer(size)
    per_class = np.zeros(classes(size), dtype=np.int64)
    per_card = np.zeros((size.deck, classes(size)), dtype=np.int64)
    for pair in combinations(deck_of(size), size.thrown):
        got = index(pair)
        per_class[got] += 1
        for card in pair:
            per_card[card, got] += 1
    return per_class, per_card


def available(held, size: Size, per_class, per_card, index=None) -> np.ndarray:
    """
    How many pairs of each throw class the opponent can still be holding, given `held`.

    **Inclusion/exclusion, and it is exact rather than approximate** -- because a throw is exactly
    two cards. Subtracting the per-card counts removes every pair containing a held card and removes
    twice the pairs made of *two* held cards, so adding those back is the whole correction. A throw
    of three or more would need the next term; two does not.

    This is the cheap half of §10.1's crib conditioning and it runs per decision. version_3 and
    version_4 both kept it out of the crib table for that reason: the table is expensive and fixed,
    this is trivial and depends on the hand.
    """
    index = indexer(size) if index is None else index
    got = per_class.copy()
    for card in held:
        got -= per_card[card]
    for pair in combinations(held, size.thrown):
        got[index(pair)] += 1
    return got


@njit(cache=True)
def _accumulate(first, second, deck, suits, rules, counts, ways, buffer, seen, out, mine, theirs):
    """Every starter for one crib, tallied into `out[mine, theirs, starter rank]` and its mirror."""
    for i in range(2):
        buffer[i] = first[i]
        buffer[2 + i] = second[i]
    for card in range(deck):
        seen[card] = 0
    for i in range(4):
        seen[buffer[i]] = 1
    for starter in range(deck):
        if seen[starter] == 1:
            continue
        got = kernel.score(buffer, 4, starter, rules, True, counts, ways)
        rank = starter // suits
        out[mine, theirs, rank, got] += 1
        if mine != theirs:
            out[theirs, mine, rank, got] += 1


def _chunk(job):
    """One worker's slice of the first pair, as `(start, stop)` over the deck's pairs."""
    size, start, stop, width = job
    index = indexer(size)
    rules = kernel.rules_of(size)
    counts, ways = kernel.scratch_of(size)
    buffer = np.zeros(size.crib, dtype=np.int64)
    seen = np.zeros(size.deck, dtype=np.int64)
    out = np.zeros((classes(size), classes(size), size.ranks, width), dtype=np.int32)

    pairs = list(combinations(deck_of(size), size.thrown))
    first = np.zeros(size.thrown, dtype=np.int64)
    second = np.zeros(size.thrown, dtype=np.int64)
    for a in range(start, stop):
        first[:] = pairs[a]
        mine = index(pairs[a])
        # only `b > a`, so each unordered pair of pairs is met once and the mirror is written here
        for b in range(a + 1, len(pairs)):
            if set(pairs[b]) & set(pairs[a]):
                continue
            second[:] = pairs[b]
            _accumulate(first, second, size.deck, size.suits, rules, counts, ways,
                        buffer, seen, out, mine, index(pairs[b]))
    return out


def build(size: Size, workers: int | None = None) -> np.ndarray:
    """
    The joint table, by enumerating every pair of disjoint throws once. Dense counts,
    `[mine, theirs, starter rank, score]`; `compress` is what a `Crib` actually holds.

    **Cheaper than the marginal it replaces, and strictly more informative.** Averaging over the
    opponent's throw meant enumerating `C(deck - 2, 2)` of them for every row -- 9.9 million crib
    scorings at the standard size. Here the opponent's throw is an *axis* rather than a sum, so the
    work is the 812,175 disjoint pair-of-pairs times their starters, and what comes out can still be
    marginalised on demand. The expensive direction was the one that threw information away.

    Parallel by slices of the first pair, which is where the time is; the merge is a sum because no
    two workers write the same pair-of-pairs (§6.8).
    """
    width = _width(size)
    pairs = len(list(combinations(deck_of(size), size.thrown)))
    # a pool inside a pool: `store.parallel` owns which signal detects it, and why the one this
    # used to test made every `workers=N` call silently serial
    workers = parallel.allowed(workers)
    if workers == 1:
        return _chunk((size, 0, pairs, width))

    # the inner loop runs `pairs - a` times, so equal slices of `a` are very unequal work: cut on
    # the triangular number instead, which balances them to within a pair
    total = pairs * (pairs - 1) // 2
    edges, at = [0], 0
    for w in range(1, workers):
        want = total * w // workers
        while at < pairs and (pairs - at - 1) and (at * pairs - at * (at + 1) // 2) < want:
            at += 1
        edges.append(at)
    edges.append(pairs)
    jobs = [(size, edges[i], edges[i + 1], width) for i in range(workers)
            if edges[i + 1] > edges[i]]

    # **the platform's default start method, not `fork`.** macOS defaults to `spawn` precisely
    # because forking a process that has already initialised threads or the Objective-C runtime is
    # unsafe, and numba has done both by the time this is called -- forcing `fork` crashes every
    # child with `may have been in progress in another thread when fork() was called`. It survived
    # a build run as the first thing a process did, which is exactly how that trap stays hidden.
    with mp.get_context().Pool(len(jobs)) as pool:
        got = pool.map(_chunk, jobs)
    out = got[0]
    for other in got[1:]:
        out += other
    return out


def _width(size: Size) -> int:
    """One slot per attainable crib score, found from the rules rather than assumed."""
    return int(kernel.PER_FIFTEEN * 8 + kernel.PER_PAIR * 6 + (size.crib + 1) * 2 + 1)


def compress(dense: np.ndarray):
    """
    The dense counts as `(score, weight)` spikes. Returns `(score, weight, width)`.

    **The score axis is 3.5% occupied and that is structural, not incidental.** Fixing both throw
    classes and the starter's rank very nearly fixes the crib score: the only freedom left is which
    suits realise the classes, and suits reach a crib score through the flush and his nobs alone
    (§3.3). Measured at the standard size: **at most three** distinct scores a cell, a mean of 1.35,
    and 68% of cells reaching exactly one.

    So the table is stored as spikes -- **5.6 MB against 57.9 MB**, and the contraction becomes a
    scatter-add over one or two entries instead of a dot product over thirty-nine. Note this is the
    opposite conclusion to §6.8's on the keep joint, which is 78% dense and where sparsity was
    measured *not* to pay. Density is the thing to measure, not a property of the project.
    """
    width = dense.shape[-1]
    cells = dense.reshape(-1, width)
    most = int(max((cells > 0).sum(axis=1).max(), 1))
    score = np.zeros((cells.shape[0], most), dtype=np.int8)
    weight = np.zeros((cells.shape[0], most), dtype=np.float32)
    totals = np.maximum(cells.sum(axis=1, keepdims=True), 1)
    for i in range(cells.shape[0]):
        where = np.flatnonzero(cells[i])
        score[i, :where.shape[0]] = where
        weight[i, :where.shape[0]] = cells[i, where] / totals[i, 0]
    shape = dense.shape[0], dense.shape[1] * dense.shape[2], most
    return score.reshape(shape), weight.reshape(shape), width


@njit(cache=True, fastmath=True)
def contract(score, weight, mine, mix, out):
    """
    `out[s] = sum over (their class, starter rank) of mix * P(score = s | mine, that cell)`.

    A scatter-add rather than a dot product, which is the whole point of storing spikes: a cell
    contributes to one or two of the thirty-nine slots and the rest of the row is not touched.
    Measured at **0.050 ms** for the fifteen splits of a hand, against 0.177 ms for the same
    arithmetic dense and 0.351 ms through numpy -- the kernel is what makes the sparsity reachable,
    since a scatter over varying positions is not something numpy expresses.
    """
    for s in range(out.shape[0]):
        out[s] = 0.0
    at = score[mine]
    wt = weight[mine]
    for k in range(mix.shape[0]):
        m = mix[k]
        if m == 0.0:
            continue
        for j in range(at.shape[1]):
            if wt[k, j] == 0.0:
                break
            out[at[k, j]] += m * wt[k, j]
    return out


class Crib:
    """
    §5.4's crib basis, conditioned on both throws and corrected for what the hero holds.

    `of` is what a discard calls: hand it a throw and the six cards it came from, and it contracts
    the joint against the opponent's availability. The opponent's *policy* is a further weight the
    caller supplies, because producing it is a fixed point (§5.8) rather than a constant.
    """

    __slots__ = ('size', 'score', 'weight', 'width', 'per_class', 'per_card', 'ranks',
                 '_index', '_rows', '_out', '_held', '_mix', '_parts')

    def __reduce__(self):
        """
        Rebuilt from its three arrays across a process boundary, not pickled field by field.

        The memoized rows, the scratch and `_index` are all derived, and `_index` is a closure
        that cannot be pickled at all -- which silently made every `workers=N` sweep over a table
        built this way impossible rather than slow.
        """
        return (Crib, (self.size, self.score, self.weight, self.width))

    def __init__(self, size: Size, score: np.ndarray, weight: np.ndarray, width: int):
        self.size = size
        self.score = score
        self.weight = weight
        self.width = int(width)
        self.per_class, self.per_card = pair_counts(size)
        self._index = indexer(size)
        self._rows: dict = {}
        self._held = None
        self._mix = None
        self._parts = None
        self._out = np.zeros(self.width, dtype=np.float32)
        #: the two ranks each throw class holds, so a starter can be conditioned on them. A class
        #: fixes its ranks, which is what makes this exact rather than an average over the class
        self.ranks = np.zeros((classes(size), size.thrown), dtype=np.int64)
        seen = set()
        for throw in combinations(deck_of(size), size.thrown):
            got = self._index(throw)
            if got not in seen:
                seen.add(got)
                self.ranks[got] = sorted(card // size.suits for card in throw)

    @classmethod
    def of_dense(cls, size: Size, dense: np.ndarray) -> 'Crib':
        """From the counts `build` produces, compressed to spikes."""
        return cls(size, *compress(dense))

    def in_crib(self, throws=None) -> np.ndarray:
        """
        Expected cards of each rank in the crib, for `closing.starters` to take out of the stock.

        `throws` is a distribution over throw classes -- §5.8's `opponent` belief -- or `None` for
        the untouched deck, where every rank is equally likely to have been thrown. **Both seats
        throw**, so this sums to `2 * thrown` rather than to `thrown`.

        Here rather than in `closing` because `self.ranks` already holds the two ranks each class
        carries, and that map is the only thing the conversion needs. A second copy of it is the
        shape §6.5 exists to prevent -- and this one would be quiet, since a mis-ordered class map
        yields a plausible vector rather than an error.
        """
        size = self.size
        if throws is None:
            return np.full(size.ranks, 2.0 * size.thrown / size.ranks)
        got = np.asarray(throws, dtype=np.float64)
        if got.shape != (self.ranks.shape[0],):
            raise ValueError(
                f'a throw belief is one weight per class, expected {self.ranks.shape[0]} and got '
                f'{got.shape}')
        total = got.sum()
        if total <= 0:
            raise ValueError('a throw belief with no mass says nothing about the crib')
        got = got / total
        out = np.zeros(size.ranks, dtype=np.float64)
        for slot in range(size.thrown):
            np.add.at(out, self.ranks[:, slot], got)
        return out * 2.0

    def starters(self, held) -> np.ndarray:
        """
        `[throw class, rank]` -- how the starter is distributed, given the hero's six and each class.

        **The last bias the crib carried** (§10.1). A table summed over every card not in the crib
        lets the hero's own four *kept* cards be cut, and they cannot be. That reads as a bias rather
        than as scatter because the keep is **chosen**: the policy keeps fives and jacks, so the
        cards wrongly left in the pool are systematically good ones. Measured at the standard size,
        it is **-0.051 points** with a policy split and **+0.006** with a random one -- so measuring
        it the easy way would have concluded there was nothing there.

        Conditioned on the class's *ranks* as well as on the hand, which is exact: a class fixes
        which two ranks the opponent threw even though it does not fix their suits. What is left is
        the starter's suit, worth **0.003** on the mean and reachable only with a suit axis.
        """
        size = self.size
        pool = np.zeros(size.ranks, dtype=np.float64)
        for card in range(size.deck):
            if card not in held:
                pool[card // size.suits] += 1.0
        got = np.repeat(pool[None, :], self.ranks.shape[0], axis=0)
        for slot in range(size.thrown):
            got[np.arange(got.shape[0]), self.ranks[:, slot]] -= 1.0
        got = np.maximum(got, 0.0)
        total = got.sum(axis=1, keepdims=True)
        return np.divide(got, total, out=np.zeros_like(got), where=total > 0)

    def weights(self, held, opponent=None, conditioned: bool = False) -> np.ndarray:
        """
        How much mass to put on each throw class the opponent might hold.

        `opponent` is their policy's distribution over classes, or `None` for uniform. It is
        multiplied by what `available` says they can still hold and divided by what the class holds
        in an untouched deck -- version_3's formula, and the reason it is a *ratio* is that a
        policy's distribution was itself measured over an untouched deck.

        **`conditioned` says that `opponent` already knows what this hand blocks**, and then the
        reweighting is skipped. Applying it anyway blocks twice: the ratio would reshape a
        distribution that is already correct, biasing it toward classes with a high availability
        ratio. Measured at **0.057 points** when it was done by mistake, which is small enough to
        look like agreement and large enough to matter against §4.5's budget. A conditional
        distribution is still masked by availability, as a check rather than a correction -- it
        should already be zero wherever this hand blocks.
        """
        reachable = np.maximum(
            available(held, self.size, self.per_class, self.per_card, self._index), 0
        ).astype(np.float64)
        got = reachable
        if opponent is not None:
            opponent = np.asarray(opponent, dtype=np.float64)
            got = (np.where(reachable > 0, opponent, 0.0) if conditioned
                   else reachable * opponent / np.maximum(self.per_class, 1))

        # **the fallback is availability, never a flat prior.** A policy can put all of its mass on
        # classes this hand blocks -- "they only ever throw 5-5" against a seat holding three fives
        # -- and the model then has no consistent belief to condition on. Falling back to uniform
        # over *everything* would put mass back on the very classes just proved impossible, which is
        # worse than the correction not existing.
        total = got.sum()
        if total <= 0:
            got, total = reachable, reachable.sum()
        return got / total if total > 0 else np.full(got.shape, 1.0 / got.shape[0])

    def begin(self, held, opponent=None, conditioned: bool = False) -> None:
        """
        Condition on a hand: build the mixture over `(their class, starter rank)` and drop the rows.

        **Separated from `row` because the two have different periods.** Everything here reads the
        six cards and nothing else -- which classes the opponent can still hold, and how the starter
        is distributed -- so it belongs once a hand, while `row` belongs once a throw. Folding them
        together meant rebuilding a cache key fifteen times a decision, `tobytes()` over a 169-float
        distribution included, to discover fourteen times that nothing had changed.

        The rows are dropped rather than kept because a solve walks 962,988 hand classes: holding
        every row would be fifteen rows of thirty-nine floats per class, **4.5 GB**, to serve
        lookups that are never asked twice.
        """
        self._rows.clear()
        self._held = (tuple(sorted(held)), conditioned, opponent)
        #: kept apart as well as multiplied, because `by_starter` needs the starter axis back and
        #: recovering it from the product would mean dividing by weights that can be zero
        self._parts = (self.weights(held, opponent, conditioned), self.starters(held))
        self._mix = (self._parts[0][:, None] * self._parts[1]).ravel().astype(np.float32)

    def by_starter(self, throw) -> np.ndarray:
        """
        `[starter rank, crib score]` -- the crib's distribution **conditioned on the cut**.

        `row` mixes the starter away, which is right for an objective that is linear in the crib and
        wrong for one that is not: how big the crib is depends on the cut, and the same cut that
        improves a hand improves the crib. §10.1 measures the difference at 0.106 on a position where
        the crib decides the game.

        Built from the same contraction `row` uses, with the starter axis held one rank at a time
        rather than summed -- so the two cannot disagree about anything but the conditioning.
        """
        if self._mix is None:
            raise ValueError('ask `begin` for a hand before asking `by_starter` for a throw')
        key = self._index(throw)
        weights, spread = self._parts
        out = np.zeros((self.size.ranks, self.width), dtype=np.float64)
        one = np.zeros_like(spread)
        for rank in range(self.size.ranks):
            if not spread[:, rank].any():
                continue
            one[:] = 0.0
            one[:, rank] = spread[:, rank]
            mix = (weights[:, None] * one).ravel().astype(np.float32)
            block = contract(self.score, self.weight, key, mix, self._out)
            total = block.sum()
            if total > 0:
                out[rank] = block / total
        return out

    def row(self, throw) -> np.ndarray:
        """The crib's point distribution for one throw of the hand `begin` conditioned on."""
        if self._mix is None:
            raise ValueError('ask `begin` for a hand before asking `row` for a throw')
        key = self._index(throw)
        got = self._rows.get(key)
        if got is None:
            # `compress` already normalised each cell, so a class weighs what the opponent model
            # says and not how many physical realisations it happens to have
            block = contract(self.score, self.weight, key, self._mix, self._out).copy()
            total = block.sum()
            got = (block / total if total > 0 else block).astype(np.float64)
            self._rows[key] = got
        return got

    def of(self, throw, held, opponent=None, conditioned: bool = False) -> np.ndarray:
        """
        `begin` and `row` together, for a caller pricing one throw rather than a hand's worth.

        Re-conditions whenever the hand differs, so a loop over throws through this pays `begin`
        every time. `Discard.rank` calls the two separately for that reason.

        **The opponent distribution is compared by identity**, not by value. Hashing it would cost a
        `tobytes()` over 169 floats on every call, which is what this split exists to remove; two
        equal arrays merely re-condition needlessly. A caller that mutates one *in place* would not
        be noticed, which is why `bulk.throws_of` returns a fresh array rather than updating one.
        """
        mark = (tuple(sorted(held)), conditioned, opponent)
        if (self._held is None or self._held[:2] != mark[:2]
                or self._held[2] is not mark[2]):
            self.begin(held, opponent, conditioned)
        return self.row(throw)

    def mean(self, throw, held, opponent=None, conditioned: bool = False) -> float:
        """The row's mean -- all an affine `U` reads of it (§5.4)."""
        row = self.of(throw, held, opponent, conditioned)
        return float((np.arange(row.shape[0]) * row).sum())

    def __repr__(self) -> str:
        return (f'<Crib over {self.score.shape[0]} throw classes x {self.size.ranks} starter ranks, '
                f'{(self.score.nbytes + self.weight.nbytes) / 1e6:.1f} MB>')


def crib_for(size: Size, path=None, workers: int | None = None) -> Crib:
    """
    The joint crib table for a size, built once and kept (§6.7).

    Keyed to the size and to the scorer's own constants, so a change to the flush rule refuses the
    stored table rather than serving a stale one.
    """
    if path is None:
        return Crib.of_dense(size, build(size, workers))

    def made():
        score, weight, width = compress(build(size, workers))
        return {'score': score, 'weight': weight, 'width': np.array(width)}

    keyed_to = artifact.digest_of(size, kernel.PER_FIFTEEN, kernel.PER_PAIR, kernel.PER_NOBS)
    stored = artifact.cached(path, made, generator='model.crib.crib_for', keyed_to=keyed_to)
    return Crib(size, stored['score'], stored['weight'], int(stored['width']))
