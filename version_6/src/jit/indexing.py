"""
One canonicalization, and a ladder of quotients under it (DESIGN.md §6.3).

Every consumer here wants the same thing: a card combination as a dense integer. They differ only in
**how much suit information survives**, and each rung is *exact* for the rules it covers rather than
an approximation of the rung above. Picking a rung is picking the coarsest sufficient statistic for
what a consumer actually reads.

| consumer | suit rules it reads | rung | classes, four cards |
| --- | --- | --- | --- |
| the play (§3.2) | none | `PEGGING`, the rank multiset | 1,820 |
| the show, flush only | flush | `FLUSH` | 2,535 |
| the show (§3.3) | flush, nobs | `NOBS` | 3,485 |
| naming physical cards | all of them | `FULL` | 16,432 |

**The primitives live here, not beside here.** The construction is nested ranking, so a rung is a
`multiset_index` inside a shape rank. Splitting the primitives into their own module leaves them
with two plausible owners, and a third module unable to tell which to import then writes its own --
which is exactly how version_5 grew a second `binomials` and a second colex.

**The rung selects a kernel, chosen once in Python, never a branch inside one.** The constructions
genuinely differ -- a rank multiset is not a shape rank -- so each rung has its own kernel and the
dispatch happens where it costs nothing.

**What narrows an index here, and what does not.** `graded_index` takes the holding size, so a hand
that has been played down ranks in a smaller span -- `[0, 1, 14, 105, 560, 2380]` at thirteen ranks
and four cards, so two cards rank in `[14, 105)`. That is the only narrowing this module does.

What the play *reveals* about the opponent -- that a go proves they hold nothing under the limit, or
that declining a fifteen is evidence against a five -- never narrows an index. A class has one index
whatever the history, which is what makes the table fixed and allocatable once; a space that
narrowed with public history would be a different table per node and would stop being a table. Those
constraints belong to the **belief** (§4.2, §4.4a). Looking for a `said_go` or a count parameter in
this module and not finding one is the design, not a gap.

**Every index has an inverse and the pair is constructed as a bijection**, not tested into one. An
un-applied permutation returns a legal holding -- the right shape of the wrong hand -- and nothing
downstream notices, which is why §3.7 lists the round trip among the rules that fail quietly.

**One ordering, and it is this one.** A class has exactly one index, arithmetic, with no dictionary
anywhere. version_5 indexed its rank-multiset rung two ways that agree on nothing -- a lexicographic
enumeration with a dict lookup for the discard, and a colexicographic kernel for the pegging key --
and the §5.8 fixed point is the seam those two meet at. Anything wanting the list of classes takes
`holdings`, which is index-aligned with `index_of` by construction.
"""
import functools
import itertools
from math import comb

import numpy as np
from numba import njit

#: the rungs of §6.3's ladder, coarsest first, each named for the suit rule it is the first to
#: resolve. **Not `PLAY` and not `SHOW`**: §5.3's event and award names are canonical and `awards`
#: already holds both, so either here would be two names for different things with different values
#: in one package -- the defect this module exists to remove, found twice while writing it
PEGGING, FLUSH, NOBS, FULL = range(4)


# -- the primitives. Pure combinatorics: no size, no cribbage, exhaustively checkable on their own.

@functools.lru_cache(maxsize=32)
def binomials(most: int, choose: int) -> np.ndarray:
    """
    `C(n, k)` for every `n <= most` and `k <= choose`, as a table a kernel reads.

    Built in Python because it is built once, cached because it is asked for repeatedly with the
    same two arguments, and read-only because a caller that wrote into a shared array would corrupt
    every later use silently.
    """
    out = np.zeros((most + 2, choose + 2), dtype=np.int64)
    for n in range(most + 2):
        for k in range(min(n, choose + 1) + 1):
            out[n, k] = comb(n, k)
    out.flags.writeable = False
    return out


@functools.lru_cache(maxsize=32)
def graded_offsets(ranks: int, largest: int) -> np.ndarray:
    """
    Offsets that make **one** index cover multisets of every size up to `largest`.

    A holding shrinks as a hand is played, so the thing being ranked changes size mid-walk. Ranking
    each size separately would need the size carried alongside to disambiguate it; offsetting each
    size class past the total of the smaller ones makes one number dense over all of them. At
    thirteen ranks and four cards: `[0, 1, 14, 105, 560, 2380]`.
    """
    out = np.zeros(largest + 2, dtype=np.int64)
    for n in range(largest + 1):
        out[n + 1] = out[n] + comb(ranks + n - 1, n)
    out.flags.writeable = False
    return out


@njit(cache=True, inline='always')
def colex_index(row, n, binom):
    """The colex rank of the strictly increasing `row[:n]`."""
    got = 0
    for i in range(n):
        got += binom[row[i], i + 1]
    return got


@njit(cache=True)
def colex_unindex(at, n, binom, out):
    """
    The strictly increasing selection with colex rank `at`, into `out[:n]`.

    Greedy from the top: the largest value whose binomial still fits is this position's, which makes
    the inverse exact rather than a search.
    """
    left = at
    for i in range(n - 1, -1, -1):
        value = i
        while binom[value + 1, i + 1] <= left:
            value += 1
        out[i] = value
        left -= binom[value, i + 1]


@njit(cache=True, inline='always')
def multiset_index(row, n, binom):
    """
    The rank of the non-decreasing `row[:n]`.

    A non-decreasing selection becomes a strictly increasing one by adding each position's index, so
    this is `colex_index` of that and there is one ranking rather than two.
    """
    got = 0
    for i in range(n):
        got += binom[row[i] + i, i + 1]
    return got


@njit(cache=True)
def multiset_unindex(at, n, binom, out):
    """The non-decreasing selection with rank `at`. The inverse of `multiset_index`."""
    colex_unindex(at, n, binom, out)
    for i in range(n):
        out[i] -= i


@njit(cache=True, inline='always')
def graded_index(row, n, offsets, binom):
    """
    One dense index for a non-decreasing `row[:n]` of any size up to the offsets' reach.

    Dense and injective **across** sizes as well as within them, which is what lets a holding keep
    one identity as it is played out rather than needing the count stored beside it.
    """
    return offsets[n] + multiset_index(row, n, binom)


@njit(cache=True)
def graded_unindex(at, offsets, largest, binom, out):
    """The selection with graded rank `at`. Returns its size, which the rank itself carries."""
    n = 0
    while n < largest and offsets[n + 1] <= at:
        n += 1
    multiset_unindex(at - offsets[n], n, binom, out)
    return n


# -- the PEGGING rung: the rank multiset, which is exact for a play that reads no suit.

def pegging_tables(size, held: int):
    """What the `PEGGING` kernels read: one binomial table, sized to the holding."""
    return binomials(size.ranks + held, held)


def pegging_count(size, held: int) -> int:
    """How many rank multisets of `held` cards exist."""
    return comb(size.ranks + held - 1, held)


@njit(cache=True)
def pegging_index(cards, n, suits, binom, scratch):
    """The rank multiset of `cards[:n]`, ranked. The cards need not arrive sorted."""
    for i in range(n):
        scratch[i] = cards[i] // suits
    for i in range(1, n):
        held = scratch[i]
        j = i - 1
        while j >= 0 and scratch[j] > held:
            scratch[j + 1] = scratch[j]
            j -= 1
        scratch[j + 1] = held
    return multiset_index(scratch, n, binom)


@njit(cache=True)
def pegging_unindex(at, n, suits, binom, out):
    """
    A representative holding of class `at`, as cards. Returns whether one exists.

    Repeats of one rank take successive suits, because a representative must be a legal holding and
    the same card twice is not one. Any representative will do: the play reads no suit.

    **The index space is suit-independent and the deck is not.** Every multiset of `n` ranks has an
    index, but a deck with fewer suits than a rank's multiplicity cannot deal it -- at two suits,
    the 169 multisets holding three or four of a kind are unreachable. This returns `False` for
    those rather than writing `rank * suits + seen` past the rank, which would hand back a legal
    holding of the wrong ranks and report nothing (§3.7).
    """
    multiset_unindex(at, n, binom, out)
    previous, seen = -1, 0
    for i in range(n):
        rank = out[i]
        seen = seen + 1 if rank == previous else 0
        if seen >= suits:
            return False
        previous = rank
        out[i] = rank * suits + seen
    return True



# -- the FLUSH rung: the rank multiset plus whether the holding is all one suit.

def flush_count(size, held: int) -> int:
    """
    How many `(ranks, is_flush)` classes exist.

    A flush is all one suit, so it forces `held` **distinct** ranks -- which is why this is the rank
    multisets plus one extra class per distinct-rank *set*, rather than twice the multisets.
    """
    return pegging_count(size, held) + (comb(size.ranks, held) if held <= size.ranks else 0)


def flush_tables(size, held: int):
    """
    What the `FLUSH` kernels read: the binomial table, and where the flush half of the index starts.

    The base is passed rather than derived from the table's shape. Recovering a size from an array
    dimension works and is the kind of implicit coupling that breaks silently when the table is
    built one element larger.
    """
    return binomials(size.ranks + held, held), pegging_count(size, held)


@njit(cache=True)
def flush_index(cards, n, suits, binom, base, scratch):
    """
    The `(ranks, is_flush)` class of `cards[:n]`, ranked.

    Non-flush holdings rank where `PEGGING` puts them, so the two rungs agree on the whole lower
    half of the space and a consumer that only needs ranks can read either.
    """
    at = pegging_index(cards, n, suits, binom, scratch)
    first = cards[0] % suits
    for i in range(1, n):
        if cards[i] % suits != first:
            return at
    #: `scratch` holds the sorted ranks `pegging_index` just wrote, and a flush forces them distinct
    return base + colex_index(scratch, n, binom)


@njit(cache=True)
def flush_unindex(at, n, suits, binom, base, out):
    """
    A representative holding of class `at`, as cards. Returns whether one exists.

    **A non-flush class needs a representative that is not a flush**, which `pegging_unindex` does
    not give: it puts every card in suit zero, so a distinct-rank holding comes back all one suit
    and re-ranks into the flush half. One card moves to another suit to fix it. A multiset with any
    repeat already spans two suits, so this only ever fires on distinct ranks -- and at one suit
    every holding is a flush, so the non-flush classes genuinely have no representative.
    """
    if at >= base:
        colex_unindex(at - base, n, binom, out)
        for i in range(n):
            out[i] = out[i] * suits
        return True
    if not pegging_unindex(at, n, suits, binom, out):
        return False
    for i in range(1, n):
        if out[i] % suits != out[0] % suits:
            return True
    if suits < 2:
        return False
    out[n - 1] = (out[n - 1] // suits) * suits + 1
    return True


# -- the FULL rung: Waugh's single-round suit isomorphism.

@functools.lru_cache(maxsize=32)
def shapes_of(held: int, suits: int) -> tuple:
    """
    Every partition of `held` into at most `suits` parts, descending and padded with zeros.

    `FULL`'s outer ranking. A holding's shape is the sizes of its per-suit rank sets, and there are
    very few of them -- five at four cards and four suits -- so they are enumerated once.
    """
    def walk(left, parts, cap):
        if len(parts) == suits:
            if left == 0:
                yield tuple(parts)
            return
        for take in range(min(left, cap), -1, -1):
            yield from walk(left - take, parts + [take], take)

    return tuple(walk(held, [], held))


def _shape_span(shape, ranks: int) -> int:
    """How many classes one shape holds: a multiset of rank sets within each run of equal sizes."""
    got, at = 1, 0
    while at < len(shape):
        size, run = shape[at], 1
        while at + run < len(shape) and shape[at + run] == size:
            run += 1
        got *= comb(comb(ranks, size) + run - 1, run)
        at += run
    return got


def full_count(size, held: int) -> int:
    """How many suit-isomorphism classes exist. 16,432 at four cards of a standard deck."""
    return sum(_shape_span(shape, size.ranks) for shape in shapes_of(held, size.suits))


@functools.lru_cache(maxsize=32)
def full_tables(size, held: int):
    """
    What the `FULL` kernels read: the binomials, the shapes, where each starts, and the rank count.

    The binomial table serves two uses -- ranking a rank *set* over `ranks`, and ranking a multiset
    of those set-codes -- so one table rather than two that could be built inconsistently.

    **It is sized by the largest alphabet any run uses, not by `C(ranks, held)`.** A shape's runs
    hold sets of every size up to `held`, and `C(ranks, s)` peaks in the middle: at five ranks
    `C(5, 2) = 10` against `C(5, 4) = 5`. Sizing by the holding reads past the end for the middle
    sizes, and numba does not bounds-check, so it returns a plausible number rather than raising.
    """
    shapes = shapes_of(held, size.suits)
    offsets = np.zeros(len(shapes) + 1, dtype=np.int64)
    for i, shape in enumerate(shapes):
        offsets[i + 1] = offsets[i] + _shape_span(shape, size.ranks)
    sizes = np.array(shapes, dtype=np.int64).reshape(len(shapes), size.suits)
    widest = max(comb(size.ranks, s) for s in range(held + 1))
    binom = binomials(widest + size.suits, max(held, size.suits))
    for array in (offsets, sizes):
        array.flags.writeable = False
    return binom, sizes, offsets, size.ranks


def full_scratch(size, held: int) -> np.ndarray:
    """Three rows of working space: the per-suit sizes, their codes, and a rank buffer."""
    return np.zeros((3, max(size.suits, held) + 1), dtype=np.int64)


@njit(cache=True)
def full_index(cards, n, suits, binom, shape_sizes, shape_offsets, ranks, scratch):
    """
    The suit-isomorphism class of `cards[:n]`, ranked.

    Two holdings are isomorphic exactly when their multisets of per-suit rank sets are equal, so the
    canonical form is those sets sorted by size and then by content. The index is the shape's offset
    plus a mixed-radix ranking of the runs of equal size.
    """
    sizes, codes, temp = scratch[0], scratch[1], scratch[2]
    for suit in range(suits):
        held = 0
        for i in range(n):
            if cards[i] % suits == suit:
                temp[held] = cards[i] // suits
                held += 1
        for i in range(1, held):
            carry = temp[i]
            j = i - 1
            while j >= 0 and temp[j] > carry:
                temp[j + 1] = temp[j]
                j -= 1
            temp[j + 1] = carry
        sizes[suit] = held
        codes[suit] = colex_index(temp, held, binom)

    #: canonical order: larger sets first, and equal sizes by their content, so a relabelling of
    #: the suits cannot change what comes out
    for i in range(1, suits):
        key_size, key_code = sizes[i], codes[i]
        j = i - 1
        while j >= 0 and (sizes[j] < key_size or (sizes[j] == key_size and codes[j] > key_code)):
            sizes[j + 1], codes[j + 1] = sizes[j], codes[j]
            j -= 1
        sizes[j + 1], codes[j + 1] = key_size, key_code

    which = 0
    for shape in range(shape_sizes.shape[0]):
        same = True
        for suit in range(suits):
            if shape_sizes[shape, suit] != sizes[suit]:
                same = False
                break
        if same:
            which = shape
            break

    within, at = 0, 0
    while at < suits:
        size, run = sizes[at], 1
        while at + run < suits and sizes[at + run] == size:
            run += 1
        alphabet = binom[ranks, size]
        within = within * binom[alphabet + run - 1, run] + multiset_index(codes[at:at + run],
                                                                         run, binom)
        at += run
    return shape_offsets[which] + within


@njit(cache=True)
def full_unindex(at, n, suits, binom, shape_sizes, shape_offsets, ranks, out):
    """A representative holding of class `at`, as cards. Always exists, so always returns True."""
    shape = 0
    while shape + 2 < shape_offsets.shape[0] and shape_offsets[shape + 1] <= at:
        shape += 1
    within = at - shape_offsets[shape]

    #: the mixed radix was built most-significant run first, so it decodes last run first
    starts = np.zeros(suits + 1, dtype=np.int64)
    runs, cursor = 0, 0
    while cursor < suits:
        size, run = shape_sizes[shape, cursor], 1
        while cursor + run < suits and shape_sizes[shape, cursor + run] == size:
            run += 1
        starts[runs] = cursor
        runs += 1
        cursor += run
    starts[runs] = suits

    codes = np.zeros(suits, dtype=np.int64)
    for which in range(runs - 1, -1, -1):
        first, stop = starts[which], starts[which + 1]
        run = stop - first
        alphabet = binom[ranks, shape_sizes[shape, first]]
        radix = binom[alphabet + run - 1, run]
        multiset_unindex(within % radix, run, binom, codes[first:stop])
        within //= radix

    written = 0
    picked = np.zeros(n + 1, dtype=np.int64)
    for suit in range(suits):
        size = shape_sizes[shape, suit]
        if size == 0:
            continue
        colex_unindex(codes[suit], size, binom, picked)
        for i in range(size):
            out[written] = picked[i] * suits + suit
            written += 1
    return True


# -- the NOBS rung: the rank multiset, the flush, and where the jacks sit.

def _jack_code(cards, suits: int, jack, held: int, binom) -> int:
    """
    How the jacks are placed, as a rank over the sorted counts of their suits.

    **The counts, not their sum.** Nobs fires per suit, and the starters available in a suit are
    the ranks not already held *in that suit*, so a holding with one card in one jack suit and
    three in another is not the holding with two in each. Summing them gives 3,419 classes where
    the show can tell 3,485 apart.
    """
    if jack is None:
        return 0
    wearing = sorted(sum(1 for card in cards if card % suits == suit)
                     for suit in {card % suits for card in cards if card // suits == jack})
    if not wearing:
        return 0
    row = np.array([one - 1 for one in wearing], dtype=np.int64)
    return int(multiset_index(row, len(wearing), binom))


@functools.lru_cache(maxsize=16)
def nobs_tables(size, held: int):
    """
    What the `NOBS` kernels read: the `FLUSH` tables, a composite lookup, and one representative
    holding per class.

    **Built by enumerating the deck once.** The classes are a quotient nobody has a closed form for
    -- version_5 reached 3,485 through strata of `(flush, jacks, distinct)` over 238 lines -- so
    this ranks the composite `(flush class, jack placement)` arithmetically and then compacts the
    reachable composites into a dense range. The compaction is a table lookup inside the kernel and
    never a dictionary, which is what keeps one ordering.
    """
    binom, base = flush_tables(size, held)
    width = comb(2 * held - 1, held)
    lookup = np.full(flush_count(size, held) * width, -1, dtype=np.int64)
    scratch = np.zeros(held, dtype=np.int64)
    examples = []
    for cards in itertools.combinations(range(size.deck), held):
        row = np.asarray(cards, dtype=np.int64)
        at = int(flush_index(row, held, size.suits, binom, base, scratch))
        composite = at * width + _jack_code(cards, size.suits, size.jack, held, binom)
        if lookup[composite] < 0:
            lookup[composite] = len(examples)
            examples.append(cards)
    lookup.flags.writeable = False
    return binom, base, lookup, width, np.array(examples, dtype=np.int64)


def nobs_count(size, held: int) -> int:
    """How many `(ranks, is_flush, jack placement)` classes exist. 3,485 at a standard keep."""
    return len(nobs_tables(size, held)[4])


@njit(cache=True)
def nobs_index(cards, n, suits, binom, base, lookup, width, examples, jack, scratch):
    """The `NOBS` class of `cards[:n]`: the flush class, refined by where the jacks sit."""
    at = flush_index(cards, n, suits, binom, base, scratch)
    code = 0
    if jack >= 0:
        wearing = 0
        for suit in range(suits):
            holds = False
            for i in range(n):
                if cards[i] // suits == jack and cards[i] % suits == suit:
                    holds = True
                    break
            if holds:
                size = 0
                for i in range(n):
                    if cards[i] % suits == suit:
                        size += 1
                scratch[wearing] = size - 1
                wearing += 1
        for i in range(1, wearing):
            carry = scratch[i]
            j = i - 1
            while j >= 0 and scratch[j] > carry:
                scratch[j + 1] = scratch[j]
                j -= 1
            scratch[j + 1] = carry
        if wearing > 0:
            code = multiset_index(scratch, wearing, binom)
    return lookup[at * width + code]


def nobs_unindex(at, n, suits, binom, base, lookup, width, examples, jack, out):
    """A representative holding of class `at`, recorded when the tables were built."""
    if not 0 <= at < examples.shape[0]:
        return False
    for i in range(n):
        out[i] = examples[at, i]
    return True


# -- the rungs as data. The dispatch is Python, where it costs nothing.
#
# **Kept last in the file on purpose.** Every entry names a function defined above
# it, so a rung added in the middle fails at import rather than at a call site.

#: `rung -> (count, tables, index kernel, unindex kernel)`. One place that knows the ladder's shape,
#: so adding a rung is an entry here rather than an edit in every caller
RUNGS = {
    PEGGING: (pegging_count, lambda size, held: (pegging_tables(size, held),),
              pegging_index, pegging_unindex, lambda size, held: np.zeros(held, dtype=np.int64)),
    FLUSH: (flush_count, flush_tables, flush_index, flush_unindex,
            lambda size, held: np.zeros(held, dtype=np.int64)),
    NOBS: (nobs_count, lambda size, held: nobs_tables(size, held) + (size.jack if size.jack
                                                                      is not None else -1,),
           nobs_index, nobs_unindex, lambda size, held: np.zeros(held, dtype=np.int64)),
    FULL: (full_count, full_tables, full_index, full_unindex, full_scratch),
}


def count(size, rung: int, held: int) -> int:
    """How many classes this rung has, which is the size of its index range."""
    return RUNGS[rung][0](size, held)


def tables(size, rung: int, held: int):
    """The lookups this rung's kernels read, as the tuple they take after `cards, n, suits`."""
    return RUNGS[rung][1](size, held)


def index_of(size, rung: int, cards) -> int:
    """The class of `cards`, at this rung. The Python face of the rung's kernel."""
    held = len(cards)
    row = np.asarray(cards, dtype=np.int64)
    return int(RUNGS[rung][2](row, held, size.suits, *tables(size, rung, held),
                              RUNGS[rung][4](size, held)))


def unindex(size, rung: int, held: int, at: int):
    """A representative holding of class `at`, or `None` where this deck cannot deal one."""
    out = np.zeros(held, dtype=np.int64)
    if not RUNGS[rung][3](at, held, size.suits, *tables(size, rung, held), out):
        return None
    return tuple(int(card) for card in out)


def holdings(size, rung: int, held: int) -> tuple:
    """
    Every class of this rung in index order, as a representative holding each.

    Index-aligned with `index_of` by construction, so a caller wanting "the list of classes" and a
    caller wanting "the index of this one" read one ordering. `None` marks a class this deck cannot
    deal, which happens whenever a rank's multiplicity exceeds the suits available.
    """
    return tuple(unindex(size, rung, held, at) for at in range(count(size, rung, held)))


def cardinalities(size, rung: int, held: int) -> np.ndarray:
    """
    How many physical holdings each class carries. The Jacobian of the quotient map.

    Classes are not equally likely -- one holding four of a rank has fewer physical deals than one
    holding four ranks -- so a distribution over classes built without this is a prior over
    *classes* where the game deals over *holdings*.

    Counted rather than formulated: the formula differs per rung and a second derivation of a count
    is a second thing to get wrong, where one enumeration serves every rung.
    """
    out = np.zeros(count(size, rung, held), dtype=np.int64)
    scratch = RUNGS[rung][4](size, held)
    read = tables(size, rung, held)
    for cards in itertools.combinations(range(size.deck), held):
        row = np.asarray(cards, dtype=np.int64)
        out[int(RUNGS[rung][2](row, held, size.suits, *read, scratch))] += 1
    return out
