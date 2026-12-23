"""
The discard, solved as a matrix (DESIGN.md §5.4, §5.1, §6.5, §6.8).

`discard.Discard` prices one hand, which is the right shape for serving a game and the wrong shape
for solving one. §5.8 runs the discard to a fixed point over all 962,988 six-card classes, several
times over, and at that scale most of a decision is **per-item dispatch rather than arithmetic**:
fifteen isomorphism calls for the pair classes, fifteen more for the keep classes, thirteen kernel
entries for the contraction, fifteen numpy calls for the objective. Measured at 250 us a hand, of
which the arithmetic is well under half.

**This is the expected-points objective only, and the restriction is the whole reason it is fast.**
Under `f = points_h - points_v` the leaf `U` is affine in the crib score, so

    sum over c of P(c | t, held) * U(k, c)  =  U(k, E[c | t, held])

and the crib's *distribution* collapses to one number per split before it ever meets the objective.
That is what turns a `(962,988 x 15 x 39)` object -- 1.73 GB -- into a `(962,988 x 15)` one at
58 MB, and what lets the contraction be a matrix product instead of a scatter. §5.4 says the same
thing in the other direction: win probability is not linear, so the distribution matters rather than
its mean, and a `W` solver needs a different method rather than a wider table. `_affine` refuses a
curved `U` at construction rather than silently averaging one.

**Two kernels for one table, and which wins reverses.** `crib.contract` is a sparse scatter because
its output is a 39-slot distribution that is 3.5% occupied. Here the output is a scalar, so there is
nothing to scatter into and the sparsity buys nothing: contracting against a precomputed table of
cell *means* is 6x faster, and doing every throw class at once as a single GEMM is **14x** -- even
though that computes all 169 classes to use fifteen. Measured, both ways, on the same data.

**It is a second implementation of something §6.5 says should exist once**, which is a real risk and
not a stylistic one. Three things hold the two together: every table is *shared* -- the same `Crib`,
`Shows` and `Pegging`, so nothing here re-derives a rule; the objective is the same `worth`
callable; and a test requires agreement with `Discard` over a sample of hands, on every candidate's
value and on the throw chosen. That test is why this file is allowed to exist.

The agreement is **to `float32`, not bit-exact** -- measured at 7.9e-6 on values near twenty, which
is about 4e-7 relative. Both paths carry the crib in `float32` (§6.9) and reach the same number by
different orders of operations, so the last bits differ and no arrangement of either would make them
identical. What the test pins is that the difference stays inside the arithmetic's width.

**The batch size moves those last bits too.** A `float32` GEMM picks its blocking and accumulation
order from the shape it is given, so a hand priced alone and the same hand priced among eight
thousand sum in different orders. The *decision* is stable -- two splits are rarely within 1e-6 --
but two sweeps compared bit-for-bit should be run at the same `batch`, and a near-tie could in
principle break the other way. That is a property of batched BLAS rather than of this code, and it
is the price of the 12.9x.
"""
from __future__ import annotations

import multiprocessing as mp
from itertools import combinations
from math import factorial

import numpy as np
from numba import njit

from version_5.src.jit import isomorphism as iso
from version_5.src.jit import keeps as keepclass
from version_5.src.jit import show as showkernel
from version_5.src.jit.hand import PER_HEELS
from version_5.src.model import crib as cribmod
from version_5.src.model.crib import Crib
from version_5.src.model.discard import Pegging, Terms, additive, sign_of
from version_5.src.model.head import packed_keeps
from version_5.src.model.shows import Shows
from version_5.src.rules.seats import Seat
from version_5.src.rules.size import Size
from version_5.src.store import parallel

#: how many hands a batch holds. Large enough that the GEMM is worth entering and the per-batch
#: numpy overhead is amortised, small enough that the mixture stays a streamed 72 MB rather than
#: the 8.5 GB holding every hand's would need
BATCH = 8192


def _affine(worth, seat, width: int) -> None:
    """
    Refuse a `U` that is not affine in the crib score.

    **The check is the module's precondition, stated as code.** Everything here rests on the sum
    over `c` collapsing to the mean, and a curved `U` handed in by mistake would not fail -- it
    would quietly answer as though the crib had no spread, which is the shape of error §5.4 warns
    about and §7.4's audit would see only as a small bias.
    """
    spread = np.arange(width, dtype=np.float64)
    terms = Terms(hand=0.0, play=0.0, heels=0.0)
    got = np.asarray(worth(terms, spread, seat), dtype=np.float64)
    if got.shape != spread.shape:
        raise ValueError(f'`worth` must answer per crib score, got shape {got.shape}')
    step = np.diff(got)
    if not np.allclose(step, step[0], atol=1e-9):
        raise ValueError(
            'bulk solving needs a `U` affine in the crib score, because it collapses the crib to '
            'its mean (§5.4). This one curves, so use `discard.Discard`, which sums over the '
            'distribution -- a win-rate objective needs a different method, not a wider table.')


@njit(cache=True)
def show_classes(cards, kept, rules, spec, where, tuples, table, scratch, out):
    """§6.3's show class for a whole batch of keeps, one kernel entry instead of `B x 15`."""
    for i in range(cards.shape[0]):
        out[i] = keepclass.index_of(cards[i], kept, rules, spec, where, tuples, table, scratch)
    return out


def representatives(size: Size) -> np.ndarray:
    """
    One six-card holding per isomorphism class, in class order. `(962,988, 6)` at the full size.

    Through `jit.isomorphism.unindex`, so the representative of class `i` is whatever that index
    names and `index_of` takes it back -- no table maps the two, which is §6.3's point. Half a
    second for the standard size, so it is built rather than stored.
    """
    sizes, offsets, spans, table = iso.tables(size.dealt, size.suits, size.ranks)
    scratch = np.zeros((6, max(size.suits * size.ranks, size.ranks + size.suits)), dtype=np.int64)
    out = np.zeros(size.dealt, dtype=np.int64)
    got = np.zeros((iso.count(size.dealt, size.suits, size.ranks), size.dealt), dtype=np.int64)
    for at in range(got.shape[0]):
        iso.unindex(at, size.dealt, size.suits, size.ranks, sizes, offsets, spans, table,
                    scratch, out)
        got[at] = np.sort(out)
    return got


def thrown_tables(size: Size):
    """
    The tables and scratch `thrown_for` needs, built once for a caller to hold.

    **Returned rather than cached at module scope**, for the reason `Shows.indexer` gives: the
    scratch is working space, and one buffer shared by two threads is a silent race. A caller that
    serves throws in a loop -- a bot, a rollout -- builds this once and passes it every call, which
    is 1.8x on `thrown_for` and almost all of it is not re-allocating the scratch.
    """
    from version_5.src.jit import isomorphism as iso

    sizes, offsets, _, table = iso.tables(size.dealt, size.suits, size.ranks)
    scratch = np.zeros((6, max(size.suits * size.ranks, size.ranks + size.suits)), dtype=np.int64)
    return sizes, offsets, table, scratch


def thrown_for(size: Size, held, thrown: np.ndarray, reps: np.ndarray, tables=None) -> tuple:
    """
    What a **dealt hand** throws, given a table of throws indexed by isomorphism class.

    `sweep` stores one throw per class and stores it in the *representative's* card labels
    (`prospect._over` writes `hand[slots[best]]`), so serving it to a real hand needs the suit
    relabelling that carries the hand onto its representative, with the inverse applied to the
    throw. Nothing in `jit.isomorphism` exposes that map -- `index_of` and `unindex` round-trip the
    index and not the permutation -- so it is searched for here over the `suits!` relabellings.

    **Several may qualify and any will do.** Two relabellings that both carry the hand onto its
    representative differ by an automorphism of the hand, so the throws they produce are equivalent
    under a symmetry of that hand: same ranks kept, same suit structure, same value. The first is
    taken. Checked rather than assumed -- the throw is asserted to lie inside the hand, because a
    wrong permutation still returns two legal-looking cards and nothing downstream would notice.
    """
    from itertools import permutations

    from version_5.src.jit import isomorphism as iso

    sizes, offsets, table, scratch = thrown_tables(size) if tables is None else tables
    hand = np.sort(np.asarray(held, dtype=np.int64))
    at = iso.index_of(hand, size.dealt, size.suits, size.ranks, sizes, offsets, table, scratch)
    want = tuple(reps[at])

    for perm in permutations(range(size.suits)):
        moved = tuple(sorted((c // size.suits) * size.suits + perm[c % size.suits] for c in hand))
        if moved != want:
            continue
        back = [0] * size.suits
        for suit, onto in enumerate(perm):
            back[onto] = suit
        got = tuple(sorted((c // size.suits) * size.suits + back[c % size.suits]
                           for c in thrown[at]))
        if set(got) - set(hand.tolist()):
            raise ValueError(f'{got} is not inside {hand.tolist()}, so the relabelling is wrong')
        return got
    raise ValueError(f'no relabelling carries {hand.tolist()} onto its representative {want}')


class Bulk:
    """
    §5.4's discard, vectorised over hands. Same tables, same objective, same answers.

    Built from exactly what `Discard` takes, so a caller holding one can make the other without
    rebuilding anything.
    """

    __slots__ = ('size', 'crib', 'pegging', 'shows', 'worth', 'villain', 'opponent',
                 'means', '_pairs', '_slots', '_holds', '_keeps', '_show', '_onehot', '_spread')

    def __init__(self, size: Size, crib: Crib, pegging: Pegging, shows: Shows,
                 worth=additive, villain: float = 0.0, opponent=None):
        self.size = size
        self.crib = crib
        self.pegging = pegging
        self.shows = shows
        self.worth = worth
        self.villain = villain
        self.opponent = opponent
        self._spread = np.arange(crib.width, dtype=np.float64)
        for seat in Seat:
            _affine(worth, seat, crib.width)

        #: `E[crib score | my class, (their class, starter rank)]`. The spikes `crib` stores are
        #: the right form when the answer is a distribution; here the answer is a scalar, so the
        #: means are taken once and the contraction becomes a matrix product (1.5 MB)
        self.means = (crib.weight * crib.score.astype(np.float32)).sum(axis=2)

        #: **a 52x52 table of throw classes.** The same answer `crib` reaches through
        #: `jit.isomorphism`, tabulated over every pair so it cannot drift -- and fifteen kernel
        #: entries a hand become one fancy-index over the batch. 5.4 kB
        index = cribmod.indexer(size)
        self._pairs = np.full((size.deck, size.deck), -1, dtype=np.int64)
        for a, b in combinations(range(size.deck), size.thrown):
            self._pairs[a, b] = self._pairs[b, a] = index((a, b))

        self._slots = np.array(list(combinations(range(size.dealt), size.thrown)), dtype=np.int64)
        self._holds = np.array([[c for c in range(size.dealt) if c not in set(thrown.tolist())]
                                for thrown in self._slots], dtype=np.int64)

        #: the ranks each throw class holds, as a histogram, so the starter conditioning is a
        #: broadcast subtract rather than a loop
        self._onehot = np.zeros((cribmod.classes(size), size.ranks), dtype=np.float64)
        for c in range(cribmod.classes(size)):
            for rank in crib.ranks[c]:
                self._onehot[c, rank] += 1.0

        #: the play's keep class (§6.3's rank multiset) by a packed rank code. Taken from the same
        #: enumeration `Pegging` keys on rather than recomputed: `holdings_of` orders
        #: lexicographically while `ranking.multiset_index` is colexicographic, so an arithmetic
        #: index here would be a different ordering that agrees on nothing
        self._keeps = packed_keeps(size)
        self._show = None

    # --- the pieces, each over a whole batch ------------------------------------------------------

    def throw_classes(self, hands: np.ndarray) -> np.ndarray:
        """`(B, 15)` -- which class each split's throw falls in."""
        return self._pairs[hands[:, self._slots[:, 0]], hands[:, self._slots[:, 1]]]

    def mixture(self, hands: np.ndarray, mine: np.ndarray) -> np.ndarray:
        """
        `(B, classes * ranks)` -- the opponent's throw class crossed with the starter's rank.

        The batched form of `Crib.begin`, and the same two corrections (§10.1): blocking by
        inclusion/exclusion over the six cards held, and the starter drawn from what is genuinely
        left. The add-backs are a scatter over the fifteen splits, which are already to hand.
        """
        size = self.size
        rows = np.arange(hands.shape[0])[:, None]
        free = (self.crib.per_class[None, :] - self.crib.per_card[hands].sum(axis=1)).astype(
            np.float64)
        np.add.at(free, (rows, mine), 1.0)
        np.maximum(free, 0.0, out=free)
        if self.opponent is not None:
            free *= (np.asarray(self.opponent, dtype=np.float64)
                     / np.maximum(self.crib.per_class, 1))[None, :]
        total = free.sum(axis=1, keepdims=True)
        np.divide(free, total, out=free, where=total > 0)

        held = np.zeros((hands.shape[0], size.ranks))
        np.add.at(held, (rows, hands // size.suits), 1.0)
        pool = np.maximum((size.suits - held)[:, None, :] - self._onehot[None, :, :], 0.0)
        spread = pool.sum(axis=2, keepdims=True)
        np.divide(pool, spread, out=pool, where=spread > 0)
        return (free[:, :, None] * pool).reshape(hands.shape[0], -1).astype(np.float32)

    def cribs(self, hands: np.ndarray, mine: np.ndarray) -> np.ndarray:
        """
        `(B, 15)` -- the expected crib score for each split, conditioned on the hand.

        **One GEMM for every throw class, then a gather for the fifteen wanted.** That computes 169
        columns to read 15, an eleven-fold waste of flops, and is still the fastest of the three
        arrangements measured -- 2.7 us a hand against 6.2 for a dot per split and 38.5 for the
        sparse scatter `Crib` serves with. BLAS is that much quicker per flop than a scatter.
        """
        return np.take_along_axis(self.mixture(hands, mine) @ self.means.T, mine, axis=1)

    def kept(self, hands: np.ndarray) -> np.ndarray:
        """`(B, 15, kept)` -- the cards each split keeps, in `combinations` order."""
        return hands[:, self._holds]

    def hands_term(self, keep: np.ndarray) -> np.ndarray:
        """`(B, 15)` -- the show term, through §6.3's keep class in one kernel entry."""
        size = self.size
        if self._show is None:
            spec, where, tuples, table = keepclass.tables(size)
            self._show = (showkernel.rules_of(size), spec, where, tuples, table,
                          keepclass.scratch_of(size))
        rules, spec, where, tuples, table, scratch = self._show
        flat = np.ascontiguousarray(keep.reshape(-1, size.kept))
        got = np.zeros(flat.shape[0], dtype=np.int64)
        show_classes(flat, size.kept, rules, spec, where, tuples, table, scratch, got)
        return (self.shows.total[got] / self.shows.starters[got]).reshape(keep.shape[:2])

    def play_term(self, keep: np.ndarray, seat) -> np.ndarray:
        """`(B, 15)` -- the pegging term, through the packed rank code."""
        ranks = np.sort(keep // self.size.suits, axis=2)
        code = np.zeros(ranks.shape[:2], dtype=np.int64)
        for i in range(self.size.kept):
            code = code * self.size.ranks + ranks[:, :, i]
        table = self.pegging.pone if seat is Seat.PONE else self.pegging.dealer
        return table[self._keeps[code]]

    def heels_term(self, hands: np.ndarray, seat) -> np.ndarray:
        """`(B, 1)` -- the dealer's two for a jack, signed and weighted (§5.3's event 2)."""
        size = self.size
        if size.jack is None:
            return np.zeros((hands.shape[0], 1))
        held = np.zeros((hands.shape[0], size.ranks))
        np.add.at(held, (np.arange(hands.shape[0])[:, None], hands // size.suits), 1.0)
        left = size.suits - held[:, size.jack]
        got = sign_of(seat) * PER_HEELS * left / (size.deck - size.dealt)
        return got[:, None]

    # --- what a caller asks for -------------------------------------------------------------------

    def values(self, hands, seat) -> np.ndarray:
        """
        `(B, 15)` -- every split's value, in the order `Discard.rank` enumerates before sorting.

        The objective is handed the crib's **mean** rather than its score axis, which is exactly what
        `_affine` licenses: for an affine `U` the two are equal, and the equality is what this module
        trades a distribution for.
        """
        hands = np.ascontiguousarray(hands, dtype=np.int64)
        if hands.ndim != 2 or hands.shape[1] != self.size.dealt:
            raise ValueError(f'a batch is `(B, {self.size.dealt})` cards, got {hands.shape}')

        mine = self.throw_classes(hands)
        keep = self.kept(hands)
        terms = Terms(hand=self.hands_term(keep),
                      play=self.play_term(keep, seat),
                      heels=self.heels_term(hands, seat),
                      villain=self.villain)
        return np.asarray(self.worth(terms, self.cribs(hands, mine), seat), dtype=np.float64)

    def choose(self, hands, seat) -> np.ndarray:
        """`(B, thrown)` -- the best throw for each hand. Ties break by enumeration order."""
        hands = np.ascontiguousarray(hands, dtype=np.int64)
        best = self.values(hands, seat).argmax(axis=1)
        return hands[:, self._slots][np.arange(hands.shape[0]), best]

    def __repr__(self) -> str:
        return (f'<Bulk over {self._slots.shape[0]} splits, '
                f'{self.means.shape[0]} throw classes, EV objective>')


def _slice(job):
    """One worker's range of hand classes. Top level so that it survives pickling."""
    bulk, seat, hands = job
    return bulk.choose(hands, seat)


def sweep(bulk: Bulk, seat, hands=None, batch: int = BATCH, workers: int | None = None):
    """
    The best throw for **every** hand class, as `(classes, thrown)`. One iteration's output.

    Streamed rather than held: the mixture for a whole size would be `classes x classes x ranks`
    floats -- 8.5 GB at the standard size -- where a batch of 8,192 is 72 MB and the answer is
    `classes x 2` cards either way.
    """
    hands = representatives(bulk.size) if hands is None else np.asarray(hands, dtype=np.int64)
    edges = list(range(0, hands.shape[0], batch)) + [hands.shape[0]]
    jobs = [(bulk, seat, hands[edges[i]:edges[i + 1]]) for i in range(len(edges) - 1)]

    # a pool inside a pool: `store.parallel` owns which signal detects it, and why the one this
    # used to test made every `workers=N` call silently serial
    workers = parallel.allowed(workers)
    if workers == 1:
        return np.concatenate([_slice(job) for job in jobs])
    with mp.get_context().Pool(workers) as pool:
        return np.concatenate(pool.map(_slice, jobs))


def throws_of(bulk: Bulk, thrown: np.ndarray, weights=None) -> np.ndarray:
    """
    The throw-class distribution a swept policy induces, for feeding back as `opponent` (§5.8).

    The batched counterpart of `crib.throws_of`. `weights` is how often each hand class occurs --
    classes are **not** equally likely, since a class holding four of a rank has fewer physical
    hands than one holding four ranks -- and defaults to counting each class once, which is what a
    caller sweeping representatives has.
    """
    classes = bulk._pairs[thrown[:, 0], thrown[:, 1]]
    counts = np.bincount(classes, weights=weights,
                         minlength=cribmod.classes(bulk.size)).astype(np.float64)
    floor = 1.0 / counts.shape[0]
    return (counts + floor) / (counts + floor).sum()


def cardinalities(size: Size, hands=None) -> np.ndarray:
    """
    How many physical holdings each isomorphism class holds. `(classes,)`, summing to `C(52, 6)`.

    **A class sweep needs this and a sample does not**, which is the trap in swapping one for the
    other. Classes are not equally likely: a holding with two cards in each of three suits has more
    suit relabellings than one with all six in a single suit, and at the standard size the spread is
    4 to 24. Tallying a swept policy without these weights would build a prior over *classes* where
    the game deals over *holdings*, and nothing downstream would look wrong.

    Counted from the representative's structure rather than by enumerating the deck: a class is an
    assignment of rank-sets to suits, so its size is `suits!` divided by the multiplicity of each
    repeated rank-set. Verified against `C(deck, dealt)` by a test.
    """
    hands = representatives(size) if hands is None else hands
    out = np.zeros(hands.shape[0], dtype=np.int64)
    whole = factorial(size.suits)
    for at, hand in enumerate(hands):
        sets = [[] for _ in range(size.suits)]
        for card in hand:
            sets[card % size.suits].append(card // size.suits)
        key = sorted(tuple(sorted(one)) for one in sets)
        got, i = whole, 0
        while i < len(key):
            j = i
            while j < len(key) and key[j] == key[i]:
                j += 1
            got //= factorial(j - i)
            i = j
        out[at] = got
    return out
