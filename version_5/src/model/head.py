"""
The CFR solve over the window (DESIGN.md §5.5, §4.4, §6.6).

§5.5 solves plies 1 to 4 **exactly**, by counterfactual regret minimization over the public tree
`window.py` enumerates. The leaves are valued by the frozen continuation (`tail.py`), so what is
solved is the window against a fixed tail rather than the whole play.

**Two flat loops over one linearized order, and no recursion** (§6.6). Forward, parents-first, for
strategies and reach; backward for values and regrets. §6.6 records that this is a *correctness* fix
before it is a speed one: the tree is a DAG, so a recursive descent visits a node reached by two
parents twice and updates its regret between the visits, leaving the second visit reading a strategy
the same iteration already moved. A node's value does not depend on how it was reached and reach
weights simply add, so the correct pass computes each strategy once, accumulates reach over parents,
and updates every regret at the end.

**Values are the pone's differential.** One orientation throughout, so the pone maximises and the
dealer minimises the same number and no sign convention has to be remembered per node (§4.2's rule
about units). §5.1's other objective substitutes a different leaf, not a different solver.

**The go is a mask over holdings, not a branch** (§5.5). A holding with no legal card takes
`pass_to` when the opponent can still answer and `reset_to` -- which awards the go -- when neither
can. Which applies depends on the *opponent's* holding, so both edges are present and the masks pick
between them cell by cell.

**Exploitability is measured by best response, per seat** (§4.4). `epsilon_pegging_h` is the most
the villain gains by best-responding to the hero's average strategy, and the pooled `epsilon` is
their sum -- the duality gap. Both are reported because §4.4 requires it: a pooled figure cannot
certify that either player individually clears a bar.
"""
from __future__ import annotations

import functools
import pathlib
from dataclasses import dataclass
from itertools import combinations_with_replacement as multisets
from math import comb

import numpy as np

from version_5.src.jit import play as kernel
from version_5.src.model import window
from version_5.src.model.window import award_of
from version_5.src.rules.size import Size
from version_5.src.store import artifact

#: what a cached leaf pass is called on disk, and what it must carry to be used rather than merely
#: read (§6.7): the node indices, where each block starts, and the values themselves
LEAVES_STEM = 'head-leaves'
LEAVES_GENERATOR = 'model.head.Head._value_leaves'
LEAVES = ('at', 'start', 'values')

PONE, DEALER = 0, 1


@functools.lru_cache(maxsize=32)
def holdings_of(size: Size, laid: int) -> tuple[tuple[int, ...], ...]:
    """
    Every holding a seat that has laid `laid` cards can have, in a fixed order.

    **Cached, and a tuple so that caching is safe by construction.** Eight callers want this list and
    two of them are per-node, so rebuilding 1,820 multisets each time was the cost of a dict lookup
    done the long way. Returning a tuple rather than a list is what makes one shared copy safe: a
    cached mutable would let one caller's edit reach every other's, which is the failure `head._moves`
    already guards its shared arrays against.
    """
    return tuple(multisets(range(size.ranks), size.kept - laid))


@functools.lru_cache(maxsize=32)
def index_of_keep(size: Size, laid: int = 0) -> dict:
    """
    `holding -> its index in `holdings_of``, which eight sites were building for themselves.

    **The ordering is the load-bearing part** and it is not obvious: `holdings_of` enumerates
    lexicographically while `ranking.multiset_index` is colexicographic, so an arithmetic index here
    would be a different ordering that agrees with this one on nothing. Building the map from the
    enumeration rather than computing it is deliberate; building it *once* is this.
    """
    return {hand: i for i, hand in enumerate(holdings_of(size, laid))}


@functools.lru_cache(maxsize=8)
def keep_counts(size: Size) -> np.ndarray:
    """
    `[keep, rank]` -- how many cards of each rank each keep holds.

    A table of the size and nothing else, so it is built once. `surviving` and `dealt` both derived
    it, which is §6.5's smell at its smallest: not two rules that could disagree, but one fact
    written twice in one module, where the second copy is what a later edit forgets.
    """
    keeps = holdings_of(size, 0)
    got = np.zeros((len(keeps), size.ranks), dtype=np.int64)
    for i, keep in enumerate(keeps):
        for rank in keep:
            got[i, rank] += 1
    return got


def descend(size: Size, laid: int, rank: int) -> np.ndarray:
    """
    `parent holding -> the holding left after laying `rank``, or `-1` if it does not hold one.

    The `-1` is what `legal` masks on: a holding that cannot play a rank has no edge for it, and
    giving it one would let a strategy put weight on a card it does not have.
    """
    parents = holdings_of(size, laid)
    children = index_of_keep(size, laid + 1)
    out = np.full(len(parents), -1, dtype=np.int64)
    for i, hand in enumerate(parents):
        if rank in hand:
            rest = list(hand)
            rest.remove(rank)
            out[i] = children[tuple(rest)]
    return out


def can_act(size: Size, laid: int, count: int) -> np.ndarray:
    """Whether each holding has any card that fits under the limit. The go mask (§5.5)."""
    room = size.limit - count
    return np.array([any(size.value(rank) <= room for rank in hand)
                     for hand in holdings_of(size, laid)], dtype=bool)


def _deaths(nodes, order) -> dict:
    """
    When each node's value stops being needed: the position of its **earliest** parent.

    The backward sweep runs from the end of a parents-first order to the start, so a node is
    produced at its own position and consumed by parents that sit earlier. It is therefore live from
    its own position down to its earliest parent's, and dead below that.
    """
    at = {node: i for i, node in enumerate(order)}
    earliest = {}
    for index, node in enumerate(nodes):
        for child in window.edges(node):
            earliest[child] = min(earliest.get(child, len(order)), at[index])
    return earliest


def _peak_live(nodes, order) -> int:
    """The most interior cells live at once under the arena -- what the sweep actually needs."""
    earliest = _deaths(nodes, order)
    at = {node: i for i, node in enumerate(order)}
    delta = [0] * (len(order) + 2)
    for index, node in enumerate(nodes):
        if node.leaf:
            continue
        cells = node.shape[0] * node.shape[1]
        delta[earliest.get(index, at[index])] += cells
        delta[at[index] + 1] -= cells
    live = peak = 0
    for step in range(len(order)):
        live += delta[step]
        peak = max(peak, live)
    return peak


# --- the chance node: what the deal makes of the two seats' keeps --------------------------------
#
# **Here rather than beside the sweep that feeds it.** `bulk.keeps_of` produces this object from a
# swept policy and `Head` consumes it, so on use alone it could live in either -- but `Head` needs a
# default and `bulk` already imports this module, so putting it there would make the dependency a
# cycle. It is the head's chance node; this is where it belongs.

@functools.lru_cache(maxsize=4)
def surviving(size: Size) -> np.ndarray:
    """
    `[pone keep, dealer keep]` -- the fraction of the dealer's card-realisations the pone leaves.

    **`crib.available`'s correction, on the keep axis instead of the throw axis.** There it is
    inclusion/exclusion over a two-card throw and terminates at the second term; here a keep is
    `kept` cards of known ranks, so the count is direct: the pone holding `c` of a rank leaves
    `suits - c` of it, and the dealer wanting `w` of that rank has `C(suits - c, w)` realisations
    where an untouched deck gives `C(suits, w)`. The ratio multiplies over ranks because the suits
    of one rank constrain no other.

    **Exact, and it subsumes the dealability mask.** A pone keep holding every card of a rank leaves
    `C(0, w) = 0`, so an undealable pair comes out at zero from the same arithmetic rather than from
    a separate test. Scored on 200,000 held-out deals against the product of marginals alone, this
    is worth **+0.0450 nats** where masking the impossible pairs is worth +0.0006 -- the hard zeros
    are the visible part of the dependence and almost none of its mass.

    **Conditioning on the keep rather than the whole dealt hand costs exactly nothing**, which is
    worth stating because it looks like a gap and is not. The two cards each seat threw do block the
    opponent, but a seat's `kept` cards survive a uniform pair drawn from the rest with probability
    `C(left - kept, 2) / C(left, 2)` -- 0.8387 at the standard size -- and that depends only on
    counts, never on which ranks. So the extra blocking is a **constant** over every pair, cancels
    on normalisation, and carries no information about the joint at all. Measured and then derived:
    the factor came out identical to twelve digits across all 3.3 million pairs, and held-out
    log-likelihood was unchanged at -14.5708.

    That is not true of the *crib basis*, where the throws matter and `crib.available` conditions on
    all six. The difference is that this table is a dependence between two keeps and a uniform
    thinning cannot create one.

    Cached because it is a constant of the size: 1,820 x 1,820 at the standard size, 26.5 MB.
    """
    counts = keep_counts(size)
    n = counts.shape[0]

    # `choose[room, want]`, so the per-rank ratio is a gather rather than a call
    choose = np.array([[comb(room, want) for want in range(size.kept + 1)]
                       for room in range(size.suits + 1)], dtype=np.float64)
    got = np.ones((n, n), dtype=np.float64)
    for rank in range(size.ranks):
        want = counts[:, rank]
        room = size.suits - counts[:, rank]
        got *= choose[np.ix_(room, want)] / np.maximum(choose[size.suits, want], 1.0)[None, :]
    return got


@functools.lru_cache(maxsize=4)
def dealt(size: Size) -> np.ndarray:
    """
    The keep joint **before any policy**: what the deal alone makes of it.

    A seat keeping four of the six it was dealt, with no preference, keeps a uniform four of the
    deck -- so a keep's marginal is just how many ways it can be dealt, `prod(C(suits, count))` over
    its ranks. That spans 1 to 256 at the standard size, which is why a uniform prior is wrong
    before a policy is even involved: scored on held-out deals it is **0.388 nats** worse than this,
    against the 0.045 that `surviving`'s dependence is worth.

    Here as the honest starting belief for §5.8's loop. Round zero has no swept policy to tally, and
    the choice is between this and a uniform that models nothing -- `Head`'s own `keeps=None` still
    means uniform, because a solver should not quietly assume a deal it was not told about.
    """
    counts = keep_counts(size)
    ways = np.array([np.prod([comb(size.suits, int(c)) for c in row if c])
                     for row in counts], dtype=np.float64)
    marginal = ways / ways.sum()
    got = np.outer(marginal, marginal) * surviving(size)
    return got / got.sum()


@functools.lru_cache(maxsize=8)
def packed_keeps(size: Size) -> np.ndarray:
    """
    A packed rank code -> keep index, so a batch of keeps indexes in one gather.

    **Taken from `holdings_of`'s enumeration rather than computed**, and that is not a convenience:
    `holdings_of` orders lexicographically while `ranking.multiset_index` is colexicographic, so an
    arithmetic index would be a different ordering that agrees with this one on nothing.
    """
    got = np.full(size.ranks ** size.kept, -1, dtype=np.int64)
    for at, hand in enumerate(holdings_of(size, 0)):
        code = 0
        for rank in hand:
            code = code * size.ranks + rank
        got[code] = at
    return got


#: Pseudo-deals spread over the analytic prior when the joint is sampled, so a keep class the sample
#: missed still carries mass -- `discard.keeps_of`'s floor, at the joint instead of the marginal. One
#: per keep class, which is `floor = 1 / classes` applied to every class rather than to every count,
#: and it vanishes as `1 / deals`.
PSEUDO = 1.0


def sampled(size: Size, classes: dict, deals: int, seed: int, width: int,
            chunks: int = 8) -> np.ndarray:
    """
    The keep joint by dealing: `jit.joint`'s table built once, then `deals` hands counted.

    `classes[seat]` is `hand class -> keep class`, which is what makes the table cheap to fill --
    the policy is already a function of the hand class, so one canonicalisation per *hand* fills it
    and every deal after is a lookup.
    """
    from math import comb

    from version_5.src.jit import isomorphism as iso
    from version_5.src.jit import joint as jointkernel
    from version_5.src.rules.seats import Seat

    whole = iso.count(size.dealt, size.suits, size.ranks)
    for seat in (Seat.PONE, Seat.DEALER):
        if classes[seat].shape[0] != whole:
            raise ValueError(
                f'sampling the joint needs a policy defined on every one of the {whole:,} hand '
                f'classes, and this one covers {classes[seat].shape[0]:,}. A hand subset is a '
                f'different and deliberately noisier prior (§5.8), so it is sampled by its own '
                f'construction rather than by dealing -- pass `deals=0` to ask for that one')

    sizes, offsets, spans, table = iso.tables(size.dealt, size.suits, size.ranks)
    binom = jointkernel.binomials(size.deck, size.dealt)
    room = comb(size.deck, size.dealt)
    pone = np.zeros(room, dtype=np.int16)
    dealer = np.zeros(room, dtype=np.int16)
    jointkernel.build(size.deck, size.dealt, size.suits, size.ranks, sizes, offsets, table, binom,
                      classes[Seat.PONE], classes[Seat.DEALER], pone, dealer)

    out = np.zeros((chunks, width * width), dtype=np.int64)
    jointkernel.tally(deals, chunks, seed, size.deck, size.dealt, binom, pone, dealer, width, out)
    return out.sum(axis=0).reshape(width, width).astype(np.float64)


def keeps_of(size: Size, thrown: dict, hands: np.ndarray, weights: np.ndarray,
             blocked: bool = True, deals: int = 0, seed: int = 0) -> np.ndarray:
    """
    The keep joint a swept discard induces, for the next round's head (§5.8).

    `thrown` is `{seat: (classes, thrown)}` from whichever discard produced it. The per-seat
    marginals are tallied over hand classes weighted by `cardinalities`, then multiplied -- §10.1's
    independence entry -- and `blocked` puts the dependence back exactly through `surviving`.

    **Here rather than beside one of the two discards.** The EV sweep and the board-aware one both
    end by tallying what they kept, and that tally is a property of the *prior*, not of either
    solver. It lived in `bulk` until `prospect` wanted it too, which is the moment §6.5 asks the
    question rather than the moment the second copy appears.

    A class never kept still gets a floor, for the reason `discard.keeps_of` gives: a zero there is
    a keep the head would solve an unconstrained strategy at. The floor goes on the *marginals*, so
    blocking can still drive a genuinely impossible pair to zero -- flooring after it would put mass
    back on pairs no deal produces.

    **`surviving` is normalised per pone class, not over the grand total**, because it is a
    conditional quantity: the share of the dealer's realisations that one pone keep leaves. Dividing
    the blocked product by its grand sum instead charges every pone class the same normaliser, so a
    keep that blocks the dealer heavily loses mass *overall* rather than only redistributing it --
    and the pone's marginal comes out somewhere other than the `marginals[0]` this function just
    tallied. Measured at the mini size, that moved it **0.0187 in total variation** away from what
    the sweep actually counted, with the per-class normaliser ranging over 2.01x. Conditioning
    restores the pone's marginal exactly and leaves the zero pattern -- and so the dealability
    mask -- untouched.
    """
    from version_5.src.rules.seats import Seat

    packed = packed_keeps(size)
    width = len(holdings_of(size, 0))
    counts = np.zeros((2, width), dtype=np.float64)
    classes = {}
    for slot, seat in enumerate((Seat.PONE, Seat.DEALER)):
        gone = thrown[seat]
        keep = np.array([[c for c in hand if c not in set(gone[at].tolist())]
                         for at, hand in enumerate(hands)], dtype=np.int64)
        ranks = np.sort(keep // size.suits, axis=1)
        code = np.zeros(ranks.shape[0], dtype=np.int64)
        for i in range(size.kept):
            code = code * size.ranks + ranks[:, i]
        #: the keep class each hand class produces -- the marginal tally below sums it, and the
        #: sampler tabulates it, so both read the policy through the same mapping
        classes[seat] = packed[code].astype(np.int64)
        np.add.at(counts[slot], classes[seat], weights.astype(np.float64))

    floor = 1.0 / counts.shape[1]
    marginals = (counts + floor) / (counts + floor).sum(axis=1, keepdims=True)
    if not blocked:
        got = np.outer(marginals[0], marginals[1])
    else:
        rows = marginals[1][None, :] * surviving(size)
        room = rows.sum(axis=1)
        if not (room > 0).all():
            raise ValueError(
                'a pone keep blocks every dealer keep, which no real deck allows -- '
                f'{int((room <= 0).sum())} of {room.shape[0]} classes')
        got = marginals[0][:, None] * (rows / room[:, None])
    total = got.sum()
    if total <= 0:
        raise ValueError('every keep pair was blocked, which cannot happen for a real deal')
    got = got / total
    if not deals:
        return got

    # **the sampled joint, with the analytic one as its prior rather than as its answer.** Dealing
    # reaches the joint the policy actually induces, including every dependence `surviving`
    # approximates and the ones it does not represent at all; `PSEUDO` keeps the support the floor
    # above establishes, for a class the sample happened to miss, and is 6e-10 of the mass at a
    # billion deals
    drawn = sampled(size, classes, deals, seed, width)
    return (drawn + PSEUDO * got) / (drawn.sum() + PSEUDO)


@dataclass(frozen=True, slots=True)
class Footprint:
    """What one worker needs, and what that means for how many can run (§6.8)."""

    stored: int
    transient: int

    @property
    def total(self) -> int:
        return self.stored + self.transient

    def workers(self, budget: int) -> int:
        """How many workers fit in `budget` bytes -- §6.8 records memory converting one-for-one."""
        return max(0, budget // self.total)


def footprint(size: Size, dtype=np.float32, plies: int = window.PLIES) -> Footprint:
    """
    Size a worker without building one, from the window's node shapes alone.

    Built this way because the standard head cannot be constructed to be measured -- doing so needs
    the memory the answer is about.
    """
    width = np.dtype(dtype).itemsize
    nodes, _ = window.build(size, plies)
    inner = [node for node in nodes if not node.leaf]

    # the boundary stays resident; only the interior is freed as the sweep passes it
    leaf = sum(node.shape[0] * node.shape[1] for node in nodes if node.leaf)
    value = leaf + _peak_live(nodes, window.order_of(nodes, 0))
    acting = sum((node.shape[0] if node.turn == PONE else node.shape[1]) * len(node.acts)
                 for node in inner)
    marginal = sum(node.shape[0] + node.shape[1] for node in nodes)
    keeps = len(holdings_of(size, 0)) ** 2

    stored = (value + 3 * acting + marginal + keeps) * width

    # **Every block the pass holds at once**, not just the stacked one: `here`, `mixed`, `block`,
    # `opposing` and the gathered chance, plus one per action for `options`. Counting `options`
    # alone understates it by five blocks, which is the difference between a 13x ratio and a 3.6x
    # one at the standard root.
    peak = max((5 + len(node.acts)) * node.shape[0] * node.shape[1] for node in inner)
    return Footprint(stored, peak * width)


@dataclass(frozen=True, slots=True)
class Exploitability:
    """§4.4's four-way report: per seat, and pooled."""

    pone: float
    dealer: float
    value: float

    @property
    def pooled(self) -> float:
        """`epsilon` -- the duality gap, and the right thing to plot (§4.4)."""
        return self.pone + self.dealer

    def __repr__(self) -> str:
        return (f'<epsilon {self.pooled:.5f} = pone {self.pone:.5f} + dealer {self.dealer:.5f}, '
                f'value {self.value:+.4f}>')


class Head:
    """
    The window, flattened and solved.

    Built once from a `Size` and a leaf valuation; `solve` runs iterations over it. The tree's shape
    does not depend on the strategy, so a caller iterating does not rebuild.
    """

    __slots__ = ('size', 'nodes', 'root', 'order', 'keeps', 'picks', 'rows', 'cols', 'value',
                 'regret', 'total', 'sigma', 'legal', 'down', 'spread', 'acting_can',
                 'other_can', 'points', 'reach', 'iterations', 'shared', 'dtype', 'drops',
                 'go', 'blocks')

    def __init__(self, size: Size, leaf_value, keeps: np.ndarray = None,
                 plies: int = window.PLIES, dtype=np.float32, carries: bool = True,
                 cache=None):
        """
        `carries` is **§5.1's objective parameter, at the one place the kernel would otherwise
        decide it.** The backward pass adds each lay's award to the value it carries up, which is
        right for expected points and meaningless for a win probability -- you cannot add two pegs to
        a probability. Under `W` the awards belong *inside* the leaf, folded into the hand's outcome
        before the lattice is read, so the pass must carry them and not add them.

        That is only possible because a node's key fixes its award history (`window.awards` checks
        it), so a leaf can know what was scored on the way without the path being carried. It was
        worth checking rather than assuming: if two routes to one node scored differently, the
        board-aware leaf would be ill-defined and the window would need award-augmented keys.

        `dtype` is **`float32` by default**, which halves every large array here.

        §6.8 measures `value` at 4.13 GB of the solver's 4.65 at the standard size, so the width of
        one number decides the footprint. The quantities are bounded and small -- a differential in
        points, or a probability in `[0, 1]` -- and `float32` carries about seven significant
        digits, comfortably inside §4.5's `1e-3` budget. version_4 reached the same conclusion and
        ran its head at `float32`.

        It is a parameter and not a constant because the regrets *accumulate*: a sum growing over
        thousands of iterations is where a narrow float loses low-order bits, and §6.9 owns which
        intermediate needs what. Passing `float64` is how a caller checks whether it mattered.
        """
        self.size = size
        self.dtype = dtype
        #: what a go pays into the value. Zero when the leaf carries the awards instead -- the go is
        #: an award like any other and would otherwise be the one that leaked into a probability
        self.go = kernel.PER_GO if carries else 0.0
        self.nodes, self.root = window.build(size, plies)
        self.order = window.order_of(self.nodes, self.root)
        window.check_order(self.nodes, self.order)
        self.iterations = 0

        n = len(self.nodes)
        self.value = [None] * n
        self.regret = [None] * n
        self.total = [None] * n
        self.sigma = [None] * n
        self.legal = [None] * n
        self.down = [None] * n
        self.spread = [None] * n
        self.acting_can = [None] * n
        self.other_can = [None] * n
        self.points = [None] * n
        self.reach = [None] * n

        # **`None` is the deal's own prior, not a uniform one.** A uniform joint is not the deal and
        # not any policy: a keep of four distinct ranks has 256 ways to be dealt and four of a kind
        # has one, and it puts 1.15% of its mass on pairs no deal produces. Measured against held-out
        # hands it is 0.344 in total variation from `dealt` and moves the EV root by 0.38 points, so
        # defaulting to it meant every caller that did not think about the prior solved a game
        # nobody plays. The correct prior is *harder* -- concentration costs about 1.6x the
        # iterations to a given epsilon -- and that is the price of the right game, not a regression.
        base = dealt(size) if keeps is None else np.asarray(keeps, dtype=np.float64)
        # in the head's own width: left at `float64` it promotes every expression it touches,
        # which costs the conversions without saving the bandwidth
        self.keeps = (base / base.sum()).astype(dtype)
        #: the gather indices, **shared by what each seat has laid** rather than stored per node.
        #: §6.8: the indices depend only on `laid`, of which there are few distinct values
        self.picks = {}
        #: the derived read-only tables, shared across every node that needs the same one
        self.shared = {}
        self.rows = [None] * n
        self.cols = [None] * n
        #: `chance_of`'s answer, kept once asked. Lazy, so a node the caller never visits costs
        #: nothing, and dropped with the head rather than between solves -- `keeps` does not move
        self.blocks = [None] * n

        for index, node in enumerate(self.nodes):
            rows, cols = node.shape
            self.value[index] = np.zeros((rows, cols), dtype=dtype)
            self.rows[index] = self._picks(node.laid[PONE])
            self.cols[index] = self._picks(node.laid[DEALER])
            if node.leaf:
                continue

            laid = len(node.laid[node.turn])
            acting = rows if node.turn == PONE else cols
            self.regret[index] = np.zeros((acting, len(node.acts)), dtype=dtype)
            self.total[index] = np.zeros((acting, len(node.acts)), dtype=dtype)
            self.sigma[index] = np.zeros((acting, len(node.acts)), dtype=dtype)
            self.points[index] = np.array(
                [award_of(size, node.series, rank) if carries else 0 for rank in node.acts],
                dtype=dtype)

            # The derived tables are **shared, not rebuilt** (§6.8). `down` and `legal` depend only
            # on how many cards this seat has laid and which ranks fit; `can_act` only on that and
            # the count. At the standard size that is 20 and 71 distinct arrays against 4,060 nodes
            # -- 0.156 GB of per-node copies for 0.52 MB of content. It is free on both axes: the
            # solve reads the same arrays, and building one is a dict lookup rather than a rebuild.
            self.down[index], self.legal[index], self.spread[index] = self._moves(
                laid, tuple(node.acts))
            self.acting_can[index] = self._reachable(laid, node.count)
            self.other_can[index] = self._reachable(len(node.laid[1 - node.turn]), node.count)

        self._value_leaves(leaf_value, cache)
        deaths = _deaths(self.nodes, self.order)
        self.drops = [[] for _ in self.order]
        for index, node in enumerate(self.nodes):
            if not node.leaf and index in deaths:
                self.drops[deaths[index]].append(index)

    def _moves(self, laid: int, acts: tuple[int, ...]):
        """
        `(down, legal)` for a seat that has laid `laid` cards and may play `acts`.

        Returned **read-only**, which is what makes sharing them safe: a cached mutable array is a
        shared one, and a caller that wrote into it would corrupt every node that reads the same
        entry, silently. This project's other caches do the same for the same reason.
        """
        got = self.shared.get(('moves', laid, acts))
        if got is None:
            down = np.stack([descend(self.size, laid, rank) for rank in acts])
            legal = down.T >= 0
            spread = (legal / np.maximum(legal.sum(axis=1, keepdims=True), 1)
                      ).astype(self.dtype)
            for array in (down, legal, spread):
                array.flags.writeable = False
            got = (down, legal, spread)
            self.shared[('moves', laid, acts)] = got
        return got

    def _reachable(self, laid: int, count: int) -> np.ndarray:
        """The go mask for a seat that has laid `laid` cards at this count. Shared and read-only."""
        got = self.shared.get(('can', laid, count))
        if got is None:
            got = can_act(self.size, laid, count)
            got.flags.writeable = False
            self.shared[('can', laid, count)] = got
        return got

    def _picks(self, laid: tuple[int, ...]) -> np.ndarray:
        """
        `holding -> which keep it came from`, for a seat that has laid `laid`.

        A holding plus what that seat laid names the keep it started with, so this is the whole of
        what distinguishes one node's prior from another's. **Shared across nodes by `laid`**, of
        which there are few distinct values -- §6.8 measured this as the largest single memory
        finding in version_4: the gathered blocks carried no information that was not already in one
        base matrix plus a few thousand indices.
        """
        got = self.picks.get(laid)
        if got is None:
            keys = index_of_keep(self.size)
            got = np.array([keys[tuple(sorted(hand + laid))]
                            for hand in holdings_of(self.size, len(laid))], dtype=np.int64)
            self.picks[laid] = got
        return got

    def chance_of(self, index: int) -> np.ndarray:
        """
        The prior over this node's holdings: a selection of rows and columns from one keep joint.

        **Held after the first ask, because `keeps` is fixed for the life of a `Head`.** The gather
        itself is nearly free -- measured 0.93-0.98x against reading a stored block, since the row
        being read stays in cache -- but the solve asks for every decision node's block on every
        iteration, which at the standard size is 4,060 gathers an iteration and 812,000 over a
        200-iteration solve, for an answer that cannot have changed. Holding them all costs
        **0.84 GB**; §6.8's 2.07 GB is version_4's tree, which stored a block per node of a deeper
        and wider shape and stored the leaves' too.

        Indexed by broadcasting rather than through `np.ix_`, which spends real time per call on
        dtype checks -- 27,301 `ix_` calls and 164,000 type predicates per three iterations, for two
        arrays this already holds as integers.
        """
        got = self.blocks[index]
        if got is None:
            got = self.keeps[self.rows[index][:, None], self.cols[index]]
            got.flags.writeable = False
            self.blocks[index] = got
        return got

    def _value_leaves(self, leaf_value, cache=None) -> None:
        """
        Ask the caller what each leaf is worth, once -- or read the answer from `cache`.

        `leaf_value(node, pone_holding, dealer_holding) -> differential`. Separated because §5.1
        makes the objective a parameter: points here, `W` at a board there, and the solver does not
        change between them.

        **Cached only when the objective can say what it is.** `cache` is a directory and the key is
        `leaf_value.digest` -- which `board.leaf_for` sets from the size, the window's depth, the
        board, the tail's spec and the lattice, and leaves `None` when it was not told the spec. An
        objective with no digest is computed, never stored: §6.7's first recorded failure is an
        artifact that loads against a generator it was not built from, and a leaf that cannot name
        its own inputs is exactly that artifact waiting to happen.

        The head's own width joins the key, because these are its `value` arrays and a `float32`
        cache handed to a `float64` head would be a silent precision loss rather than a miss.

        **Walked by unit rather than by node index** (`window.leaf_units`). A leaf's cell -- the
        play's outcome from here -- is fixed by the four resume fields and the awards, not by what
        each seat laid, so the leaves of a unit ask the continuation exactly the same questions. At
        the standard size that is 38,485 leaves over 25,314 units and **34.9% of all leaf cells are
        a repeat of one already answered**, which a board-aware `leaf_value` memoises. Node order
        scatters a unit's leaves, so the memo it holds is one every entry of which is asked once;
        this order is what turns that cache from dead weight into the 34.9%.
        """
        digest = getattr(leaf_value, 'digest', None)
        if cache is None or digest is None:
            self._fill_leaves(leaf_value)
            return

        keyed_to = artifact.digest_of(digest, np.dtype(self.dtype).str)
        got = artifact.cached(pathlib.Path(cache) / f'{LEAVES_STEM}-{keyed_to[:16]}.npz',
                              lambda: self._leaves_as_arrays(leaf_value),
                              generator=LEAVES_GENERATOR, keyed_to=keyed_to, requires=LEAVES)
        self._leaves_from_arrays(got.arrays)

    def _fill_leaves(self, leaf_value) -> None:
        """Every leaf's block, into `self.value`. The uncached path, and what the cache stores."""
        size = self.size
        #: a whole block in one call where the objective can, one call a cell where it cannot. §5.1
        #: keeps the objective a parameter, so this asks rather than assumes
        whole = getattr(leaf_value, 'block', None)
        for _, group in window.leaf_units(self.nodes, self.root, size):
            for index in group:
                node = self.nodes[index]
                if whole is not None:
                    self.value[index] = whole(node).astype(self.dtype)
                    continue
                pone = holdings_of(size, len(node.laid[PONE]))
                dealer = holdings_of(size, len(node.laid[DEALER]))
                block = np.zeros(node.shape, dtype=self.dtype)
                for p, mine in enumerate(pone):
                    for d, theirs in enumerate(dealer):
                        block[p, d] = leaf_value(node, mine, theirs)
                self.value[index] = block

    def _leaves_as_arrays(self, leaf_value) -> dict:
        """
        The valued leaves, flattened for storage: `at`, `start`, and one `values` run.

        **One array and an index, not one array a leaf.** At the standard size there are 38,485 leaf
        blocks; an archive member apiece is 38,485 zip entries to open where the values themselves
        are one contiguous 1.23 GB run. `at[i]` is the node index of leaf `i` and `start[i]` where
        its block begins -- the shapes are not stored because the window already fixes them, and a
        window that disagreed would fail the digest before this was read.
        """
        self._fill_leaves(leaf_value)
        at = np.array([i for i, node in enumerate(self.nodes) if node.leaf], dtype=np.int64)
        sizes = np.array([self.value[i].size for i in at], dtype=np.int64)
        start = np.zeros(len(at) + 1, dtype=np.int64)
        np.cumsum(sizes, out=start[1:])

        values = np.empty(int(start[-1]), dtype=self.dtype)
        for i, index in enumerate(at):
            values[start[i]:start[i + 1]] = self.value[index].reshape(-1)
        return {'at': at, 'start': start, 'values': values}

    def _leaves_from_arrays(self, arrays: dict) -> None:
        """The inverse of `_leaves_as_arrays`, refusing a set that is not this window's."""
        at, start, values = arrays['at'], arrays['start'], arrays['values']
        want = [i for i, node in enumerate(self.nodes) if node.leaf]
        if len(at) != len(want) or not np.array_equal(np.asarray(at), np.asarray(want)):
            raise ValueError('the stored leaves are not this window\'s, so the digest was wrong')
        for i, index in enumerate(at):
            index = int(index)
            block = np.asarray(values[int(start[i]):int(start[i + 1])], dtype=self.dtype)
            self.value[index] = block.reshape(self.nodes[index].shape).copy()

    # --- the two passes -------------------------------------------------------------------------

    def _strategy(self, index: int) -> np.ndarray:
        """
        Regret matching at one node: positive regret normalised, uniform where there is none.

        **Computed rather than stored** (§6.8). A strategy is a function of the regrets, not state
        beside them, so keeping one per node is keeping a derived quantity -- 0.136 GB of the head's
        0.41 GB at the standard size. Recomputing costs `acting x acts` per node against the value
        pass's `acts x rows x cols`, which is smaller by a factor of the opponent's holdings: about
        1,820 to one, and unmeasurable beside it.

        The caller must take it **once per node and hold it**, because the backward pass reads the
        strategy twice and updates the regrets between -- recomputing after that update would
        silently mix this iteration's strategy with the next one's.
        """
        positive = np.maximum(self.regret[index], 0.0) * self.legal[index]
        total = positive.sum(axis=1, keepdims=True)
        # The denominator is replaced by one where it would be zero, rather than floored at a tiny
        # constant: `1e-300` underflows to zero in `float32`, so the guard silently stopped
        # guarding and every all-zero row divided by zero. `np.where` evaluates both branches, so
        # the bad division happened even though its result was discarded.
        safe = np.where(total > 0, total, self.dtype(1.0))
        # `uniform` is a function of `legal` alone, so it is shared rather than rebuilt per call
        return np.where(total > 0, positive / safe, self.spread[index]).astype(self.dtype)

    def reach_under(self, strategies, responder=None, dtype=None) -> list:
        """
        Reach at every node under `strategies`, parents-first. `[node][seat]` over that seat's
        holdings.

        **Accumulated over parents**, which is the DAG half of §6.6's fix: a node reached two ways
        has its reach summed, not overwritten -- the counterfactual weights add, and taking the last
        parent's value would silently drop the other path's mass.

        `responder` contributes 1 to its own reach rather than its action probabilities, because a
        counterfactual value asks what a line is worth *given* it was reached and weighting by the
        probability of reaching it counts the same thing twice.

        **Public, and one implementation.** The solve's own pass, `_rooted`'s and the discard's all
        want this loop, and it was written out twice before -- identically but for the dtype and the
        responder -- which is §6.5's smell in a form an import graph cannot see, because both copies
        were inside larger methods.
        """
        dtype = self.dtype if dtype is None else dtype
        reach = [None] * len(self.nodes)
        for index in self.order:
            rows, cols = self.nodes[index].shape
            reach[index] = [np.zeros(rows, dtype=dtype), np.zeros(cols, dtype=dtype)]
        reach[self.root] = [np.ones(self.nodes[self.root].shape[0], dtype=dtype),
                            np.ones(self.nodes[self.root].shape[1], dtype=dtype)]

        for index in self.order:
            node = self.nodes[index]
            if node.leaf:
                continue
            mine, theirs = node.turn, 1 - node.turn
            here = reach[index]
            weights = (np.ones_like(strategies[index]) if mine == responder
                       else strategies[index])

            for slot, child in enumerate(node.kids):
                step = self.down[index][slot]
                moved = step >= 0
                carried = np.zeros(self.nodes[child].shape[0 if mine == PONE else 1], dtype=dtype)
                np.add.at(carried, step[moved], (here[mine] * weights[:, slot])[moved])
                reach[child][mine] += carried
                reach[child][theirs] += here[theirs]

            stuck = ~self.acting_can[index]
            if stuck.any():
                for edge, mask in ((node.pass_to, self.other_can[index]),
                                   (node.reset_to, ~self.other_can[index])):
                    if edge == window.BEYOND:
                        continue
                    reach[edge][mine] += here[mine] * stuck
                    reach[edge][theirs] += here[theirs] * mask
        return reach

    def _forward(self) -> None:
        """
        The solve's own reach pass, under the current strategies.

        The strategies are computed here and **held** in `self.sigma`, because the backward pass
        reads each one twice and updates the regrets between: recomputing after that update would
        silently mix this iteration's strategy with the next one's.
        """
        for index in self.order:
            if not self.nodes[index].leaf:
                self.sigma[index] = self._strategy(index)
        self.reach = self.reach_under(self.sigma)

    def _backward(self) -> None:
        """
        Values and regrets, children-first. One sweep of the reversed order, no recursion.

        Every regret is updated here rather than during the descent, so no node reads a strategy
        this iteration already moved (§6.6).

        An interior value is dropped once the sweep passes its earliest parent -- the last reader it
        will have this pass -- rather than held for the whole solve. At the standard size that is
        **14,077,700 cells live at once against 209,592,110 held**, the root plus its thirteen
        children being the widest node and everything it consumes, taking stored from 2.33 GB to
        1.54 GB (§6.8). Freeing and reallocating each pass measured inside the noise at every size a
        head can be built at, so there is nothing to trade against the saving.

        **The boundary is never dropped.** Those values come from the frozen tail and are read by
        every iteration, so releasing one would mean calling the continuation again -- §6.8's
        amortisation finding, where deriving a leaf per use measured 2.4x slower across a round.
        """
        for position in range(len(self.order) - 1, -1, -1):
            index = self.order[position]
            node = self.nodes[index]
            if node.leaf:
                continue
            mine = node.turn
            rows, cols = node.shape
            here = np.zeros((rows, cols), dtype=self.dtype)
            sign = 1.0 if mine == PONE else -1.0

            weights = self.sigma[index]
            acting = self.acting_can[index]
            weighted = self.chance_of(index)
            opposing = (weighted * self.reach[index][DEALER][None, :] if mine == PONE
                        else weighted * self.reach[index][PONE][:, None])

            # What laying each rank is worth: the award everywhere, plus the child's value wherever
            # the holding actually has that rank to lay. A holding that does not is left at the
            # award alone -- it never reaches the child, so there is nothing to add.
            #
            # Written in place rather than as a zero block added to the award, because only a
            # minority of holdings hold any given rank at the size the sweep runs (§6.8). The mini
            # size is dense enough to invert that, and does not decide it.
            # **Never materialised.** Both contractions are linear in the options, so they
            # distribute over the two terms and the array itself is unnecessary: at the standard
            # size it is 2,231,315,450 cells -- 8.93 GB written and read on **every** iteration, and
            # 172 MB of it for the root alone (§6.8).
            #
            # The award is a constant per action, so its share of each contraction is rank one: a
            # vector over the acting seat's holdings, not a block. What is left reads the child only
            # where the holding has that rank to lay, which is about a fifth of them, so the work
            # follows the moved rows instead of the whole grid. Measured 1.81x on the root's shape,
            # and the answer differs only by `float32` reassociation.
            award = sign * self.points[index]
            mixed = np.empty((rows, cols), dtype=self.dtype)
            counter = np.empty((weights.shape[0], len(node.acts)), dtype=self.dtype)
            # the award's share of both contractions is rank one -- a constant per action, so a
            # vector over the acting seat's holdings rather than a block
            share = (weights * award[None, :]).sum(axis=1)
            edge = opposing.sum(axis=1) if mine == PONE else opposing.sum(axis=0)
            mixed[:] = share[:, None] if mine == PONE else share[None, :]
            counter[:] = edge[:, None] * award[None, :]
            for slot, child in enumerate(node.kids):
                kernel.carry_slot(self.value[child], self.down[index][slot], weights, opposing,
                                  mixed, counter, slot, mine == PONE)
            # the strategy the forward pass computed. **Stored rather than recomputed**: it is a
            # function of the regrets and looks like a derived quantity worth dropping, but
            # recomputing it here measured 9% slower on the whole solve -- the regret matching is
            # small beside the value einsum only once the opponent's holdings are many, and the
            # per-node call overhead dominates below that. The array stays (§6.8's rule is that an
            # optimization whose saving is not measured is a guess, and this one measured negative).
            if mine == PONE:
                here[acting, :] = mixed[acting, :]
            else:
                here[:, acting] = mixed[:, acting]

            # the stuck holdings take an edge instead of an action
            stuck = ~acting
            if stuck.any():
                for edge, mask, award in ((node.pass_to, self.other_can[index], 0.0),
                                          (node.reset_to, ~self.other_can[index], self.go)):
                    if edge == window.BEYOND:
                        # **the transition does not exist, and these cells are dead.** `window.build`
                        # leaves an edge at `BEYOND` when it cannot happen -- the opponent is out of
                        # cards, the series is already `fresh`, or nobody can lead. A stuck holding
                        # whose only edge is missing looks like an unvalued cell, and the zero left
                        # here reads as "the pone loses" under `W`. Measured rather than argued:
                        # filling those cells with the leaf, with one, or with -99 leaves the root
                        # block **bit-identical**, so nothing upstream reads them. 840 nodes at the
                        # standard size, 0 at the mini one -- a difference that looked like the
                        # size-dependent fault and is not one.
                        continue
                    paid = 0.0 if award == 0.0 else (
                        award * (1.0 if node.last == PONE else -1.0) if node.last >= 0 else 0.0)
                    got = self.value[edge] + paid
                    if mine == PONE:
                        here[np.ix_(stuck, mask)] = got[np.ix_(stuck, mask)]
                    else:
                        here[np.ix_(mask, stuck)] = got[np.ix_(mask, stuck)]
            self.value[index] = here

            # Counterfactual regret for the acting seat, weighted by **chance and the opponent's
            # reach** -- both, not just the reach. `counter` was accumulated above either way; what
            # is left is the baseline the gain is measured against.
            # The baseline is the strategy's own mixture of `counter`, which is what `counter`
            # already holds: contracting it against `weights` gives the same number as summing
            # `here * opposing` over the opponent's holdings, and reads `acts` columns instead of
            # theirs. The two differ only where a holding cannot act, and those rows carry no legal
            # action so `legal` discards them.
            base = (counter * weights).sum(axis=1)
            gain = counter - base[:, None]
            self.regret[index] += (gain if mine == PONE else -gain) * self.legal[index]
            self.total[index] += self.reach[index][mine][:, None] * weights

            for spent in self.drops[position]:
                self.value[spent] = None

    def step(self) -> None:
        """
        One CFR iteration: reach forward, then values and regrets back.

        Two passes, not three -- regret matching used to be its own sweep over every node, and it is
        now computed where it is first needed. Folding it in removes a pass and the array it wrote.
        """
        self._forward()
        self._backward()
        self.iterations += 1

    def solve(self, iterations: int = 200) -> float:
        """Run `iterations` and return the root value under the current strategies."""
        for _ in range(iterations):
            self.step()
        return self.root_value()

    def root_value(self) -> float:
        """
        The pone's differential at the root under the **current iterate**, which oscillates.

        That is a property of CFR, not a defect: the current strategy swings while the *average*
        converges, and reading the iterate as "the value of the solve" is how a run looks unstable
        when it is converging fine. Measured here at four budgets: the iterate went -1.059, -0.981,
        -1.068, -1.025 while the average went -1.015, -1.027, -1.035, -1.038. Use `average_value`
        for the answer and this only for diagnosing an iteration.
        """
        return float((self.chance_of(self.root) * self.value[self.root]).sum())

    def average_value(self) -> float:
        """The pone's differential under the average strategy -- the quantity that converges."""
        return self._replay(self.average(), responder=None)

    def pegging(self, strategies=None) -> np.ndarray:
        """
        Per keep pair, the pone's expected differential from the play. **What §5.4 prices `U` off.**

        `[pone keep class, dealer keep class]`, over `holdings_of(size, 0)` in both axes, under the
        **average** strategy -- the iterate oscillates and a discard priced off it would move with
        the swing rather than with the solve.

        This is the coupling §5.4 names: a keep is worth what it is worth to actually play, against
        an opponent also playing well. version_4's pegging value defaulted to zeros for most of its
        life, so every discard it made was priced believing a keep pegs the same as any other.

        `strategies` prices a play this head did not solve -- a stored one, restored through
        `bot.Served` (§12.6). The window and the leaf are what make the values, and the strategy is
        an argument to them, so a head built over the right leaf can evaluate any policy against it.
        That is what lets a board solved before the pegging vectors existed be backfilled without
        re-solving, and what lets a trainer price a discard against a model it did not train.
        """
        return self._rooted(self.average() if strategies is None else strategies, responder=None)

    def _replay(self, strategies, responder) -> float:
        """The root block of `_rooted`, folded against the prior -- one number for the whole tree."""
        return float((self.chance_of(self.root) * self._rooted(strategies, responder)).sum())

    def _rooted(self, strategies, responder) -> np.ndarray:
        """
        Value the tree under `strategies`, with `responder` best-responding instead (or nobody).

        **The response is per information set, not per cell.** A responder sees its own holding and
        the public state, never the opponent's cards, so the action it picks has to be one action
        for all of the opponent's holdings at once -- chosen on the counterfactual value, which sums
        over those holdings weighted by chance and by the opponent's reach. Maximising cell by cell
        would be a clairvoyant response, it would look like a much larger exploitability, and §5.5
        names this as the way a tail bounds a different game.

        The responder's own reach is deliberately left at one: a counterfactual value asks what a
        line is worth *given* it was reached, so weighting by the probability of reaching it would
        be counting the same thing twice.
        """
        reach = self.reach_under(strategies, responder, dtype=np.float64)

        value = [None if block is None else block.copy() for block in self.value]
        for index in reversed(self.order):
            node = self.nodes[index]
            if node.leaf:
                continue
            mine = node.turn
            rows, cols = node.shape
            here = np.zeros((rows, cols))

            options = np.zeros((len(node.acts), rows, cols))
            for slot, child in enumerate(node.kids):
                step = self.down[index][slot]
                moved = step >= 0
                sign = 1.0 if mine == PONE else -1.0
                block = np.zeros((rows, cols))
                if mine == PONE:
                    block[moved, :] = value[child][step[moved], :]
                else:
                    block[:, moved] = value[child][:, step[moved]]
                options[slot] = block + sign * self.points[index][slot]

            if mine == responder:
                opposing = self.chance_of(index) * (
                    reach[index][1 - mine][None, :] if mine == PONE
                    else reach[index][1 - mine][:, None])
                if mine == PONE:
                    counter = np.einsum('apc,pc->pa', options, opposing)
                else:
                    counter = np.einsum('apd,pd->da', options, opposing)
                counter = np.where(self.legal[index], counter,
                                   -np.inf if mine == PONE else np.inf)
                picked = (counter.argmax(axis=1) if mine == PONE else counter.argmin(axis=1))
                chosen = np.zeros_like(strategies[index])
                chosen[np.arange(chosen.shape[0]), picked] = 1.0
            else:
                chosen = strategies[index]

            acting = self.acting_can[index]
            if mine == PONE:
                mixed = np.einsum('ap,apc->pc', chosen.T, options)
                here[acting, :] = mixed[acting, :]
            else:
                mixed = np.einsum('ad,apd->pd', chosen.T, options)
                here[:, acting] = mixed[:, acting]

            stuck = ~acting
            if stuck.any():
                for edge, mask, award in ((node.pass_to, self.other_can[index], 0.0),
                                          (node.reset_to, ~self.other_can[index], self.go)):
                    if edge == window.BEYOND:
                        # **the transition does not exist, and these cells are dead.** `window.build`
                        # leaves an edge at `BEYOND` when it cannot happen -- the opponent is out of
                        # cards, the series is already `fresh`, or nobody can lead. A stuck holding
                        # whose only edge is missing looks like an unvalued cell, and the zero left
                        # here reads as "the pone loses" under `W`. Measured rather than argued:
                        # filling those cells with the leaf, with one, or with -99 leaves the root
                        # block **bit-identical**, so nothing upstream reads them. 840 nodes at the
                        # standard size, 0 at the mini one -- a difference that looked like the
                        # size-dependent fault and is not one.
                        continue
                    paid = 0.0 if award == 0.0 or node.last < 0 else (
                        award * (1.0 if node.last == PONE else -1.0))
                    got = value[edge] + paid
                    if mine == PONE:
                        here[np.ix_(stuck, mask)] = got[np.ix_(stuck, mask)]
                    else:
                        here[np.ix_(mask, stuck)] = got[np.ix_(mask, stuck)]
            value[index] = here

        return value[self.root]

    def exploitability(self, strategies=None) -> Exploitability:
        """
        §4.4's report: what each seat leaves on the table, and the pooled duality gap.

        `epsilon_h` is **the most the villain gains by best-responding to the hero** -- so the pone's
        exploitability is measured by letting the *dealer* respond. Values are the pone's
        differential, so the dealer's response pushes the number down and the pone's pushes it up.
        """
        strategies = self.average() if strategies is None else strategies
        base = self._replay(strategies, responder=None)
        pone = base - self._replay(strategies, responder=DEALER)
        dealer = self._replay(strategies, responder=PONE) - base
        return Exploitability(float(pone), float(dealer), base)

    #: What a stored strategy is scaled by. A probability has a known bounded range, so fixed
    #: point beats floating point at equal width: `uint16` resolves 1.5e-5 everywhere, where
    #: `float16` spends its precision on a dynamic range a probability does not have and resolves
    #: only 4.9e-4 near one -- 32x worse exactly where a serving error changes which card is played.
    #: Measured on a solved strategy: max absolute error 7.6e-6 against float16's 2.4e-4, at the
    #: same two bytes, with zero and one both exact. §6.9 makes the same choice for the tail's
    #: totals and its ordering, for the same reason.
    SCALE = 65535

    def packed_average(self, strategies=None):
        """
        The average strategy as `(values uint16, offsets int64)`, for storing beside a round.

        **Node order is the contract**, so the offsets are stored rather than recomputed: a reader
        rebuilds the window from `(size, plies)` and unpacks in the same order, and `board_digest`
        carries the window's identity so a renumbered tree refuses instead of answering every
        lookup with another position's move (§6.7).

        Rows are not renormalised on the way out. `bot.Bot._in_window` divides by the row sum when
        it serves, so quantisation drift is absorbed there and a stored row need not sum to
        `SCALE` exactly.
        """
        got = self.average() if strategies is None else strategies
        keep = [np.asarray(a, dtype=np.float64) for a in got if a is not None]
        offsets = np.zeros(len(keep) + 1, dtype=np.int64)
        for i, a in enumerate(keep):
            offsets[i + 1] = offsets[i] + a.size
        flat = np.zeros(int(offsets[-1]), dtype=np.uint16)
        for i, a in enumerate(keep):
            flat[offsets[i]:offsets[i + 1]] = np.rint(
                np.clip(a.ravel(), 0.0, 1.0) * self.SCALE).astype(np.uint16)
        return flat, offsets

    def unpack_average(self, flat, offsets) -> list:
        """`packed_average` inverted, against this head's own nodes."""
        return unpacked(self.nodes, flat, offsets, self.dtype)


    def value_under(self, keeps, strategies=None) -> float:
        """
        The solved strategies' value against a **different** keep joint.

        `exploitability` and `root_value` both weight by `self.keeps`, which is the belief the head
        was solved against. That is the right prior for the solve and the wrong one for reporting,
        because §5.9's damping makes the belief a running average over earlier rounds while the
        policy a caller would serve is this round's response -- two different opponents. At a
        fixed point they coincide; away from one they do not, and the difference is not small:
        measured at `(120, 120)`, the belief and the served policy's own induced joint sit 0.2566
        apart in total variation, and pricing the same leaves under each moves the value by 0.033.

        Reported rather than solved against, deliberately. The strategies stay the ones that were
        solved, so this is what *this* policy scores against that opponent -- a lower bound on what
        a head solved against it would get, and the honest number for a value the lattice will
        carry. §5.7's induction reads these as `W`, so a value measured against an opponent nobody
        plays propagates into every board below.

        The prior is restored afterwards, so this leaves the head exactly as it found it.
        """
        held_keeps, held_blocks = self.keeps, self.blocks
        try:
            base = np.asarray(keeps, dtype=np.float64)
            self.keeps = (base / base.sum()).astype(self.dtype)
            self.blocks = [None] * len(self.nodes)
            return self._replay(self.average() if strategies is None else strategies,
                                responder=None)
        finally:
            self.keeps, self.blocks = held_keeps, held_blocks

    def average(self) -> list:
        """
        The average strategy per node -- what §5.5 says the solve produces.

        An information set no iteration has reached yet has no average to take, and falls back to
        uniform over its legal actions. **The divide is substituted, not floored.** A floor of
        `1e-300` underflows to zero in `float32` and stopped guarding the moment the head's default
        width changed, leaving every unreached row a `0 / 0`; a floor of `1.0` guards but is also
        larger than a legitimate mass, so a row that *was* reached a little comes out unnormalized.
        Replacing the divisor only where the quotient is discarded has neither failure.
        """
        out = []
        for index, node in enumerate(self.nodes):
            if node.leaf:
                out.append(None)
                continue
            mass = self.total[index].sum(axis=1, keepdims=True)
            reached = mass > 0
            uniform = self.legal[index] / np.maximum(self.legal[index].sum(axis=1, keepdims=True), 1)
            out.append(np.where(reached, self.total[index] / np.where(reached, mass, 1.0), uniform))
        return out


def unpacked(nodes, flat, offsets, dtype=np.float32) -> list:
    """
    A stored strategy against a window, as `average()` would have returned it.

    A module function rather than a method because **serving a stored play must not need a solved
    head** -- that is the whole point of storing it. `bot.Served` rebuilds the window and calls
    this; §6.7's refusal comes from the round file's own digest, and the shape check below is the
    second guard, because a mismatched window is the failure that answers every lookup with another
    position's move.
    """
    out: list = []
    at = 0
    for index, node in enumerate(nodes):
        if node.leaf:
            out.append(None)
            continue
        rows, cols = node.shape
        acting = rows if node.turn == PONE else cols
        want = acting * len(node.acts)
        got = np.asarray(flat[offsets[at]:offsets[at + 1]], dtype=np.float64) / Head.SCALE
        if got.size != want:
            raise ValueError(
                f'node {index} wants {want} strategy cells and the artifact holds {got.size} -- '
                f'this policy was built against a different window (§6.7)')
        out.append(got.reshape(acting, len(node.acts)).astype(dtype))
        at += 1
    return out
