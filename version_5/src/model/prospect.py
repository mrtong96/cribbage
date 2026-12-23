"""
A keep's board-free prospect: the opponent marginalised out (DESIGN.md §5.4, §5.6, §5.8).

`bulk.py` prices the discard as a matrix and refuses a curved `U`, for three reasons and it only
checks one (§5.4). The crib collapsing to its mean is the checkable one; the others are that every
other term is collapsed too -- the hero's show pre-averaged over the starter, `Pegging` reducing the
head's keep-pair matrix to one scalar, heels a weighted constant -- and that the four are **added**.
Under `W` none of that is legal, because §5.3's order decides who crossed first and a sum cannot
express it.

**So the factorisation moves rather than disappears.** `boundary.py` takes the board out of the
play; this takes the *opponent's keep* out of the hand, one level up and by the same argument. For a
hero keep `k` and a starter rank `s`, sum over every opponent keep `k'` under the prior, applying
heels and both shows in §5.3's order, and compress. What is left reads no score and no opponent -- a
`Boundary` like any other -- so one build serves every board, and the crib stays outside because
being last it only shifts a total, which is exactly what `Boundary.at` already takes as a parameter.

**What that buys, measured.** Charging a full evaluation to every `(hand, split, opponent keep)`
triple is 26.3 billion of them, 144 h at fourteen threads **per board**. Marginalising first makes
the per-hand work a contraction against a table -- `bulk`'s own shape -- and the whole pass about
2.5 hours. Four orders of magnitude, and the marginalisation is all of it.

**The hero's suit half needs an axis and the opponent's does not, which is §5.3's order again.** The
pone shows first, so its show *extends the ladder* and cannot be applied after the fact; a hero
sitting pone therefore carries its own suit half into the object. The dealer shows last and only
shifts a total, so that case needs no axis at all -- measured at M13, the pone's outcome count rises
1.024x across the suit values and the dealer's exactly 1.000x. Both are built here for uniformity,
and a size where that mattered should build only the pone's.

**The opponent's show is rank-level, and that is §10.1's deferred entry rather than an oversight.**
Naming it exactly: the suit half of the *opponent's* show would need the head's axis to be §6.3's
show class, which §6.3 prices at 3.96x memory and defers. Its cost here is the same one measured
there -- p99 0.008 once the class is available, against 0.240 without it.
"""
from __future__ import annotations

import multiprocessing as mp
import pathlib
import resource
import shutil
import tempfile
from itertools import combinations

import numpy as np

from version_5.src.jit import leaf as leafkernel
from version_5.src.model import boundary as bnd
from version_5.src.model import window
from version_5.src.model.closing import Ranked, starters, suit_rows
from version_5.src.model.discard import class_of
from version_5.src.model.head import holdings_of, index_of_keep, surviving
from version_5.src.model.tail import cards_for
from version_5.src.rules.seats import Seat, slot_of
from version_5.src.rules.size import Size
from version_5.src.store import parallel

#: what `boundary.suited` can produce: no suit half, nobs, a four-flush, a five-flush, and a
#: five-flush that also holds the starter's jack. Enumerated rather than ranged, because the values
#: are not contiguous and an axis of width seven would be mostly zeros
SUITS = (0, 1, 4, 5, 6)

PONE, DEALER = 0, 1

#: What one process of this stage may hold before it is stopped, in bytes. **A guard, not a budget.**
#: An unbounded cell memo here took eight workers to 14-16 GB each and stalled the machine into a
#: watchdog panic -- 20.5 GB compressed, 15 MB free, and the pageout losing 3,091 pages wanted to 466
#: reclaimed. No process was killed, because the kernel never got far enough to kill one; the machine
#: simply stopped. A run that dies with a traceback naming its own footprint is strictly better than
#: one that takes the host with it, and §6.8's rule is to measure the resource that binds.
PER_PROCESS = 6 << 30


def footprint() -> int:
    """
    This process's peak resident size in bytes. `ru_maxrss` is already bytes on macOS.

    **A high-water mark, not a current reading**, which shapes what a ceiling built on it can
    catch. It sees a leak -- memory that only ever grows sets a new peak at every step, which is
    exactly the failure this guards -- and it does not see churn that stays under an earlier peak.
    That is the right trade for a guard: the thing that stopped the machine grew monotonically for
    twenty minutes.
    """
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _within(ceiling: int, where: str, base: int = 0) -> None:
    """
    Stop this process before it stops the machine.

    **Measured as growth from `base`, not as absolute size**, because `ru_maxrss` is a monotonic
    peak that includes whatever the process already held. A serial `grid` runs in the process that
    just built the head -- 5.8 GB of it at the standard size -- so an absolute ceiling would refuse
    the work before it started, while a worker starting near zero would not. The question this asks
    is how much *this stage* has added, which is the thing that ran away.
    """
    grown = footprint() - base
    if ceiling and grown > ceiling:
        raise MemoryError(
            f'{where} has added {grown / 1e9:.1f} GB (now {footprint() / 1e9:.1f} GB), over the '
            f'{ceiling / 1e9:.1f} GB ceiling -- raise `ceiling=` if that is genuinely wanted, but '
            f'check first that nothing here is caching without a bound (§6.8)')


class Prospect:
    """
    `[seat, keep, hero suit half, starter rank]` -- each a board-free `Boundary`.

    The hero's seat is an axis rather than a sign because §5.3's order is not symmetric: whose show
    extends the ladder depends on who is the pone. Everything is stored pone-first regardless, so a
    dealer-hero reads the same object and complements the answer -- one convention, applied once.
    """

    __slots__ = ('size', 'cells', 'keeps', 'ranked')

    def __init__(self, size: Size, cells: list, ranked: Ranked):
        self.size = size
        self.cells = cells
        self.keeps = holdings_of(size, 0)
        self.ranked = ranked

    def _at(self, seat: int, keep: int, suit: int, starter: int) -> int:
        return ((seat * len(self.keeps) + keep) * len(SUITS) + SUITS.index(suit)) * \
            self.size.ranks + starter

    @property
    def objects(self) -> int:
        return len(self.cells)

    def at(self, seat: int, keep: int, suit: int, starter: int):
        """One object, or `None` where the starter cannot be cut from that keep."""
        return self.cells[self._at(seat, keep, suit, starter)]

    def value(self, seat: int, keep: int, suit: int, starter: int, lattice, board,
              crib=None) -> float:
        """
        The **hero's** win probability, for one keep, suit half, starter and crib distribution.

        `Boundary.at` answers for the pone, so a dealer-hero complements it. That is the only place
        the seat changes the arithmetic rather than the indexing.
        """
        cell = self.at(seat, keep, suit, starter)
        if cell is None:
            raise ValueError(f'a rank-{starter} starter cannot be cut from keep {keep}')
        got = cell.at(lattice, board, crib=crib)
        return got if seat == PONE else 1.0 - got

    def table(self, lattice, board, width: int) -> np.ndarray:
        """
        `G[seat, keep, suit, starter, crib]` -- every object contracted against one board.

        The per-board half of the work, and the only half. A hand's fifteen splits are then a
        contraction against this, which is what makes the discard affordable at all.
        """
        n, k = self.size.ranks, len(self.keeps)
        out = np.zeros((2, k, len(SUITS), n, width), dtype=np.float64)
        for seat in (PONE, DEALER):
            for keep in range(k):
                for at, suit in enumerate(SUITS):
                    for starter in range(n):
                        cell = self.at(seat, keep, suit, starter)
                        if cell is None:
                            continue
                        got = cell.over_crib(lattice, board, width=width)
                        out[seat, keep, at, starter] = got if seat == PONE else 1.0 - got
        return out

    def __repr__(self) -> str:
        live = sum(1 for c in self.cells if c is not None)
        return f'<Prospect over {live:,} live objects of {len(self.cells):,} at {self.size}>'


class Played:
    """
    The play's outcome for a keep pair, **under a solved head** rather than the frozen tail.

    §5.4 makes the discard and the play a fixed point rather than a pipeline: a keep is priced by
    what it is worth to actually play, and the head is what knows that. Reading the play off the
    tail instead prices every keep against a policy the solver has already improved on -- which is
    the shape of version_4's error, where the pegging value defaulted to zeros and every discard was
    made believing a keep pegs the same as any other.

    **A leaf's weight is the head's own reach, and it factors.** A seat's strategy reads its own
    holding and the public state, so the reach of a leaf splits into one factor per seat -- and at a
    leaf the remainder plus what that seat laid names the keep it started with, uniquely. So the
    weight for keep pair `(i, j)` at leaf `L` is `reach[L][pone][i'] * reach[L][dealer][j']` with the
    primes the remainders, normalised over the leaves that pair can reach at all.

    Built from the **average** strategy, not the current one: §4.4 states the bar against the average,
    and the last iterate of a CFR run is not the thing that converged.

    **Holds the window's nodes, not the head.** Everything this needs from the solve is taken in
    `__init__` -- the awards, the reach under the average strategy, and the keep each leaf's
    remainder came from -- and the only later use is `nodes[at]`. Keeping the head would mean a
    `Played` could not cross a process boundary without its value arrays going too, which at the
    standard size is gigabytes to move for something no worker reads (§6.8).
    """

    __slots__ = ('size', 'nodes', 'tail', '_totals', '_ladders', '_reach', '_into', '_from',
                 '_leaves', '_cells', '_touching')

    def __init__(self, head, tail, strategies=None):
        self.size = head.size
        self.nodes = head.nodes
        self.tail = tail
        self._totals, self._ladders = window.awards(head.nodes, head.root, head.size)
        self._reach = head.reach_under(head.average() if strategies is None else strategies,
                                       dtype=np.float64)
        self._leaves = [i for i, node in enumerate(head.nodes) if node.leaf]

        # `Head._picks` maps a leaf's remainder to the keep it came from; this is the inverse, which
        # is what a caller holding a *keep* needs. Injective in that direction, so a plain array
        # serves and `-1` marks a keep that cannot have laid what this leaf says it laid
        self._into: dict = {}
        #: and the inverse, `remainder -> the keep it came from`, which is `Head._picks` itself.
        #: A leaf fixes what each seat laid, so its remainders are a **bijection** onto the keeps
        #: that contain it -- 91 of the 1,820 at the standard size. Walking that way round is what
        #: lets `by_opponent` visit a leaf once instead of testing every keep against every leaf
        self._from: dict = {}
        for laid in {node.laid[seat] for node in head.nodes if node.leaf for seat in (PONE, DEALER)}:
            got = np.full(len(holdings_of(self.size, 0)), -1, dtype=np.int64)
            got[head._picks(laid)] = np.arange(len(head._picks(laid)))
            self._into[laid] = got
            self._from[laid] = np.asarray(head._picks(laid), dtype=np.int64)
        self._cells: dict = {}

        # which leaves a hero keep can reach at all, per seat, so the walk skips the rest. Keyed by
        # what that seat laid, of which there are few distinct values beside 38,485 leaves
        self._touching: dict = {}
        for at in self._leaves:
            node = head.nodes[at]
            for seat in (PONE, DEALER):
                self._touching.setdefault((seat, node.laid[seat]), []).append(at)

    def _cell(self, at: int, mine, theirs):
        key = (at, mine, theirs)
        got = self._cells.get(key)
        if got is None:
            node = self.nodes[at]
            got = bnd.of_cell(*cards_for(mine, theirs, self.size), self.size, tail=self.tail,
                              node=node, carried=tuple(self._totals[at]),
                              order=self._ladders[at])
            self._cells[key] = got
        return got

    def by_opponent(self, hero: int, seat: int) -> dict:
        """
        `{opponent keep: (cells, weights)}` for one hero keep -- `of` for every opponent, at once.

        **Leaf-first, which is the whole difference.** `of` is asked about a pair and scans all
        38,485 leaves to find the few that pair reaches; asking it once per opponent keep is
        1,820 x 38,485 scans of which at most 546 iterations can survive, and that ratio -- about
        128,000 to 1 -- is where this stage's hours went.

        Turned around, a leaf is visited once. It fixes what each seat laid, so the hero either
        contains that or the leaf is skipped outright, and the **opponent's keep is then a bijection
        with the leaf's 91 remainders** rather than a search over 1,820. The weight factors per seat
        (`reach[pone][i] * reach[dealer][j]`), so it is a product of two lookups.

        Weights are normalised per opponent exactly as `of` does -- verified to sum to one before
        division, so the division only defends against a pair that reaches no leaf.

        **Drops the cell memo on the way in, which bounds it to one hero keep and one seat.** Held
        across keeps it is unbounded: the memo is keyed `(leaf, pone remainder, dealer remainder)`,
        which is the 199.8M-cell boundary space at about 800 bytes each, and a pool gives every
        worker its own copy. That is what took eight workers to 14-16 GB apiece and stalled the
        machine into a watchdog panic, with 20.5 GB in the compressor and 15 MB free.

        **It costs almost nothing, because there is almost no reuse to lose.** At a leaf the hero's
        remainder is fixed by its keep, so one `(keep, seat)` touches `(leaf, mine, *)` -- 91 cells
        a leaf, each exactly once -- and the 91 hero keeps sharing that `laid` cover the leaf's
        91x91 cells with no overlap at all. The only reuse the memo can ever capture is the same
        cell seen once as pone-hero and once as dealer-hero, a factor of two, and only when both
        land in the same worker.
        """
        self._cells.clear()
        other = DEALER if seat == PONE else PONE
        out: dict = {}
        for laid, ats in ((k[1], v) for k, v in self._touching.items() if k[0] == seat):
            i = int(self._into[laid][hero])
            if i < 0:
                continue                        # this keep cannot have laid what these leaves laid
            mine = holdings_of(self.size, len(laid))[i]
            for at in ats:
                got = float(self._reach[at][seat][i])
                if got <= 0.0:
                    continue
                node = self.nodes[at]
                theirs_laid = node.laid[other]
                rows = self._from[theirs_laid]
                spread = self._reach[at][other]
                for j, keep in enumerate(rows):
                    weight = got * float(spread[j])
                    if weight <= 0.0:
                        continue
                    them = holdings_of(self.size, len(theirs_laid))[j]
                    pair = ((mine, them) if seat == PONE else (them, mine))
                    held = out.setdefault(int(keep), ([], []))
                    held[0].append(self._cell(at, *pair))
                    held[1].append(weight)
        return {keep: (cells, np.asarray(w) / np.sum(w)) for keep, (cells, w) in out.items()}

    def of(self, pone: int, dealer: int):
        """`(cells, weights)` over the leaves this keep pair reaches, weights summing to one."""
        keeps = holdings_of(self.size, 0)
        cells, weights = [], []
        for at in self._leaves:
            node = self.nodes[at]
            i = int(self._into[node.laid[PONE]][pone])
            j = int(self._into[node.laid[DEALER]][dealer])
            if i < 0 or j < 0:
                continue
            got = float(self._reach[at][PONE][i]) * float(self._reach[at][DEALER][j])
            if got <= 0.0:
                continue
            mine = holdings_of(self.size, len(node.laid[PONE]))[i]
            them = holdings_of(self.size, len(node.laid[DEALER]))[j]
            cells.append(self._cell(at, mine, them))
            weights.append(got)
        if not cells:
            raise ValueError(f'{keeps[pone]} against {keeps[dealer]} reaches no leaf of the window')
        got = np.asarray(weights, dtype=np.float64)
        return cells, got / got.sum()

    def __repr__(self) -> str:
        return f'<Played over {len(self._leaves):,} leaves, {len(self._cells):,} cells cached>'


def _fold(packed, share, extend, shift, heels):
    """
    One object: the opponent's keep summed out, with §5.3's order applied.

    Three events, each entering where §5.3 puts it. **Heels is event 2**, before a card, so it lifts
    every ladder entry the play wrote rather than a total. **`extend` is the pone's show**, event 4,
    the first thing after the play to move the pone -- so it lengthens the ladder. **`shift` is the
    dealer's**, event 5, after the pone is finished, so it moves a total and nothing else.

    Both arrive as arrays over the live opponent keeps rather than one array and one scalar, which is
    what lets the two seats share this. A hero sitting pone has a constant `extend` and a varying
    `shift`; a hero sitting dealer has exactly the reverse. Writing it twice -- once per seat, with
    the constant inlined -- was the first version, and the two copies differed only in which argument
    was indexed, which is §6.5's smell at its purest.

    **Two stages, because the merge wants a dictionary and a kernel has none.** `jit.leaf.fold_rows`
    emits every row with the order applied -- that half is a loop over cards and compiles -- and the
    identical ones are then merged with a lexsort. Interpreted, this allocated an array and hashed a
    ladder per outcome, about 68 us an iteration and half the round.
    """
    return _merge(*_emit(packed, share, extend, shift, heels))


def _packed(cells):
    """
    The cells as flat arrays the kernel can walk, with `owner` saying which opponent each row is.

    **Called once per `(hero keep, seat)`**, which is the only rate the cells change at -- a fold
    repeats over thirteen starters and five suit values and the cells read neither. This used to be
    called from inside the fold and carry a one-entry cache to compensate; the cache missed on every
    starter, because the caller rebuilt the list it was keyed on. Hoisting the call was worth more
    than any cache could be, and removed the cache with it (§6.8).
    """
    width = max(cell.ladder.shape[1] for cell in cells)
    rows = sum(cell.outcomes for cell in cells)
    pone = np.zeros(rows, dtype=np.int64)
    dealer = np.zeros(rows, dtype=np.int64)
    weight = np.zeros(rows, dtype=np.float64)
    ladder = np.zeros((rows, width), dtype=np.int64)
    owner = np.zeros(rows, dtype=np.int64)
    at = 0
    for who, cell in enumerate(cells):
        n = cell.outcomes
        pone[at:at + n] = cell.pone
        dealer[at:at + n] = cell.dealer
        weight[at:at + n] = cell.weight
        ladder[at:at + n, :cell.ladder.shape[1]] = cell.ladder
        owner[at:at + n] = who
        at += n
    return pone, dealer, weight, ladder, owner


def _emit(packed, share, extend, shift, heels):
    """The compiled half: every row, with §5.3's order applied."""
    pone, dealer, weight, ladder, owner = packed
    width = int(ladder.shape[1] + np.max(extend)) + 1
    rows = pone.shape[0]
    out = (np.zeros(rows, dtype=np.int64), np.zeros(rows, dtype=np.int64),
           np.zeros((rows, width), dtype=np.int64), np.zeros(rows))
    n = leafkernel.fold_rows(pone, dealer, weight, ladder, owner,
                             np.asarray(share, dtype=np.float64),
                             np.asarray(extend, dtype=np.int64),
                             np.asarray(shift, dtype=np.int64), int(heels), *out)
    return out, n


def _merge(out, n):
    """The other half: identical outcomes summed, by a lexsort rather than a dictionary."""
    pone, dealer, ladder, weight = (one[:n] for one in out)
    width = int(pone.max()) + 1
    keyed = np.column_stack([pone, dealer, ladder[:, :width]])
    uniq, back = np.unique(keyed, axis=0, return_inverse=True)
    got = np.zeros(uniq.shape[0])
    np.add.at(got, back.ravel(), weight)
    return bnd.Boundary(np.ascontiguousarray(uniq[:, 0]), np.ascontiguousarray(uniq[:, 1]),
                        np.ascontiguousarray(uniq[:, 2:]), got / got.sum())


def build(size: Size, tail, prior: np.ndarray, ranked: Ranked = None, report=None,
          played: 'Played' = None) -> Prospect:
    """
    Every object, from a prior over the opponent's keep and a play to value it with.

    `prior` is `[keep]`, renormalised per hero keep against what that keep leaves -- the same
    blocking `head.surviving` applies, so a pair no deal produces carries no weight rather than a
    small one.

    **`played` is what closes §5.8's loop.** Given a `Played` the play comes from the solved head
    over plies 1 to 4 and the tail after that; given `None` it comes from the tail throughout, which
    is the cold start a first round has and nothing else should. The difference is the whole of why
    the two stages are a fixed point: without it the discard prices keeps against a policy the
    solver has already improved on.

    Rebuilt whenever the prior or the head moves, which is once a §5.8 round rather than once a
    board: the objects read no score. Measured at 828 outcomes each and 0.8 h for the standard
    size's 236,600.
    """
    ranked = Ranked(size) if ranked is None else ranked
    keeps = holdings_of(size, 0)
    prior = np.asarray(prior, dtype=np.float64)
    if prior.shape != (len(keeps),):
        raise ValueError(f'a keep prior is one weight per class, got {prior.shape}')

    survive = surviving(size)
    cells: list = [None] * (2 * len(keeps) * len(SUITS) * size.ranks)
    got = Prospect(size, cells, ranked)
    seen: dict = {}

    for keep in range(len(keeps)):
        for (seat, suit, starter), cell in _objects(size, keep, prior, survive, ranked, tail,
                                                    played, seen).items():
            cells[got._at(seat, keep, suit, starter)] = cell
        if report is not None:
            report(keep, len(keeps))
    return got


def _pieces(size: Size, keep: int, prior, survive, ranked: Ranked, tail, played, seen: dict):
    """
    One hero keep's folds, before anything is folded: `(seat, starter, flat, spread, extend,
    shift, base, heels)` per starter and seat.

    **The shared front half of both paths.** `_objects` folds these into `Boundary` objects for
    `build`; `_contract` collapses them against a board for `grid`. Everything up to the fold is the
    same work, and §6.5 says it should exist once -- the two used to be one function because only
    one path existed.

    **One hero keep is the unit of this whole stage**, which is why it is a function. A keep's
    objects read the prior, the play and the rank table and nothing another keep produces, so the
    loop over keeps is independent -- that is what lets `grid` split it across processes, and what
    lets it throw each keep's objects away once they are contracted. `build` keeps them; the two
    paths differ in that and in nothing else.
    """
    keeps = holdings_of(size, 0)
    hero = keeps[keep]

    share = prior * survive[keep]
    total = share.sum()
    if total <= 0:
        return
    live = np.nonzero(share)[0]
    weights = share[live]

    for seat in (PONE, DEALER):
        # one entry per opponent keep: the play's outcome, and how much of `weights` it carries.
        # A head splits a keep pair across the leaves it can reach, so the two lists are longer
        # than `live` once the loop is closed -- which is why the weight travels beside the cell
        # rather than being indexed by the opponent
        #
        # **Asked for every opponent at once**, because `of` scans all 38,485 leaves per pair to
        # find the handful that pair reaches -- see `Played.by_opponent`
        reached = None if played is None else played.by_opponent(keep, seat)
        plays, share = [], []
        for at, j in enumerate(live):
            if played is None:
                pair = ((hero, keeps[int(j)]) if seat == PONE else (keeps[int(j)], hero))
                cell = seen.get(pair)
                if cell is None:
                    cell = bnd.of_cell(*cards_for(*pair, size), size, tail=tail)
                    seen[pair] = cell
                plays.append(([cell], np.ones(1)))
            else:
                # a live opponent missing from the walk reaches no leaf, which is what `of` raises
                # on; ask it rather than inventing a different answer here
                plays.append(reached[int(j)] if int(j) in reached
                             else played.of(keep, int(j)) if seat == PONE
                             else played.of(int(j), keep))
            share.append(weights[at])

        # **Hoisted out of the starter loop, because none of it reads the starter.** The cells and
        # their weights are fixed by `(keep, seat)`; what the starter changes is the opponent's show
        # and the hero's, which are two integer vectors. Built per starter this packed the same
        # ~9,000 cells thirteen times over -- 26 packs a hero keep where two will do, and 29% of the
        # stage (§6.8). `owner` is which opponent each row came from, so the per-starter vector is a
        # gather rather than a rebuild.
        flat, spread, owner = [], [], []
        for at, (block, mix) in enumerate(plays):
            for cell, part in zip(block, mix):
                flat.append(cell)
                spread.append(share[at] * part)
                owner.append(at)
        packed = _packed(flat)
        spread = np.asarray(spread)
        owner = np.asarray(owner, dtype=np.int64)
        rows = len(flat)

        for starter in range(size.ranks):
            if size.suits - sum(1 for r in hero if r == starter) <= 0:
                continue                   # this keep holds every card of that rank
            heels = bnd.PER_HEELS if size.jack is not None and starter == size.jack else 0
            other = np.array([ranked.at(keeps[int(j)], starter) for j in live], dtype=np.int64)
            # the opponent's show, per row. `extend` and `shift` were always this same vector --
            # each consumer uses it on one side and a constant on the other
            moves = other[owner]
            yield seat, starter, packed, rows, spread, moves, ranked.at(hero, starter), heels


def _objects(size: Size, keep: int, prior, survive, ranked: Ranked, tail, played,
             seen: dict) -> dict:
    """Every object for one hero keep, keyed `(seat, suit, starter)`. `build`'s half of `_pieces`."""
    out: dict = {}
    for seat, starter, packed, rows, spread, moves, base, heels in _pieces(
            size, keep, prior, survive, ranked, tail, played, seen):
        if seat == DEALER:
            # **folded once for all five suit values.** As dealer the hero shows last, so
            # its suit half moves one total and touches neither the ladder nor the pone's
            # score -- which means every outcome merges with exactly the same partner
            # whatever the suit is. M13 measured that directly: the dealer's outcome count
            # is identical across the suit axis to three decimals, where the pone's rises
            # 1.024x. So the fold runs once and the variants are a constant added to one
            # column, which is five times less work on half the objects.
            one = _fold(packed, spread, moves, np.full(rows, base), heels)
            for suit in SUITS:
                out[seat, suit, starter] = bnd.Boundary(
                    one.pone, one.dealer + suit, one.ladder, one.weight)
        else:
            for suit in SUITS:
                out[seat, suit, starter] = _fold(
                    packed, spread, np.full(rows, base + suit), moves, heels)
    return out


def grid(size: Size, tail, prior: np.ndarray, lattice, board, width: int, ranked: Ranked = None,
         played: 'Played' = None, report=None, workers: int | None = None,
         ceiling: int = PER_PROCESS) -> np.ndarray:
    """
    `G[seat, keep, suit, starter, crib]` directly -- `build` and `Prospect.table`, fused.

    **The objects are never all held at once, and that is the point.** `build` keeps all 236,600 of
    them so a caller can ask about one; the only caller that matters asks for `G` and then never
    looks again. Contracting each hero keep as it is built and dropping the objects takes the peak
    from the whole `Prospect` -- 1.25 GB at the mini size, tens of gigabytes at the standard one --
    to one keep's worth, and leaves an answer of 73.8 GB/1820 a keep.

    That is also what makes it parallel. A keep reads the prior, the play and the rank table and
    nothing another keep produces, so the work splits on the keep axis -- and because each worker
    returns its slice of `G` rather than its objects, what crosses the process boundary is the
    73.8 MB answer instead of the gigabytes of working set. `boundary.build` reached the same shape
    from the other side: it returns counts and writes its cells to disk, because handing them back
    cost more than the build (§6.8).

    Identical to `build(...).table(...)` and a test requires it, workers or not.
    """
    ranked = Ranked(size) if ranked is None else ranked
    keeps = holdings_of(size, 0)
    prior = np.asarray(prior, dtype=np.float64)
    if prior.shape != (len(keeps),):
        raise ValueError(f'a keep prior is one weight per class, got {prior.shape}')

    out = np.zeros((2, len(keeps), len(SUITS), size.ranks, width), dtype=np.float64)
    workers = parallel.allowed(workers)
    if workers == 1:
        survive = surviving(size)
        seen: dict = {}
        base = footprint()
        scratch = Scratch(size)
        for keep in range(len(keeps)):
            out[:, keep] = _contract(size, keep, prior, survive, ranked, tail, played, seen,
                                     lattice, board, width, scratch)
            _within(ceiling, f'the grid at keep {keep}', base)
            if report is not None:
                report(keep, len(keeps))
        return out

    spans = _spans(len(keeps), workers)
    done = 0
    with mp.get_context().Pool(workers, initializer=_ready,
                               initargs=(size, tail, prior, ranked, played, lattice, board,
                                         width, ceiling)) as pool:
        for first, block in pool.imap_unordered(_keeps, spans):
            out[:, first:first + block.shape[1]] = block
            done += block.shape[1]
            if report is not None:
                report(done, len(keeps))
    return out


class Scratch:
    """
    The buffers `_collapse` accumulates into, sized once and reused by every fold of a hero keep.

    `span` bounds both totals. `jit.leaf.reach` is the rules' own bound on what one seat can score
    in a hand and is deliberately loose, which is what makes it safe to index by -- but it is a
    bound on a *hand*, and these totals are a hand's play plus a show, so the fit is checked rather
    than assumed. §3.7: an undersized buffer is a silent overwrite.
    """

    __slots__ = ('span', 'acc', 'seen', 'touched')

    def __init__(self, size: Size):
        self.span = leafkernel.reach(size) + 1
        cells = self.span * self.span * 2
        self.acc = np.zeros(cells)
        self.seen = np.zeros(cells, dtype=np.uint8)
        self.touched = np.zeros(cells, dtype=np.int64)

    def fits(self, top: int, below: int) -> bool:
        return 0 <= top < self.span and 0 <= below < self.span


def _collapse(packed, spread, extend, shift, heels, need_pone, need_dealer, scratch: Scratch):
    """
    One fold's rows, reduced to `(top, below, first)` and summed -- `_fold` without the ladder.

    `_fold` merges on the totals **and the whole ladder**, which is what a board-free object needs.
    Given a board, `crossed_first` reads the ladder at one index and compares it with one constant,
    so everything else about the order is unobservable and the rows merge much further: 591 keys to
    1 at the corner, and still about 3x where nothing decides (§6.8).

    **Emitted and merged in one pass** by `jit.leaf.collapse_rows`: the key is an index, so the
    merge is a scatter and the rows never need to exist. Sorting them instead was 131.85 ms against
    the kernel's 1.25, and about 65% of the whole discard stage.
    """
    pone, dealer, weight, ladder, owner = packed
    biggest = int(pone.max(initial=0) + extend.max(initial=0))
    lowest = int(dealer.max(initial=0) + heels + shift.max(initial=0))
    if not scratch.fits(biggest, lowest):
        raise ValueError(f'a fold reaching ({biggest}, {lowest}) does not fit a span of '
                         f'{scratch.span} -- `jit.leaf.reach` is meant to bound this (§3.7)')

    room = min(scratch.touched.shape[0], pone.shape[0])
    top = np.zeros(room, dtype=np.int64)
    below = np.zeros(room, dtype=np.int64)
    first = np.zeros(room, dtype=np.int64)
    mass = np.zeros(room)
    n = leafkernel.collapse_rows(pone, dealer, weight, ladder, owner, spread, extend, shift,
                                 int(heels), int(need_pone), int(need_dealer), scratch.span,
                                 scratch.acc, scratch.seen, scratch.touched,
                                 top, below, first, mass)
    got = mass[:n]
    # normalised exactly as `_merge` is, because the emitted mass is not a distribution and
    # `Boundary` renormalises on the way in -- the collapsed rows have no such constructor to
    # do it for them, which is the one thing this path has to remember for itself
    return top[:n], below[:n], first[:n], got / got.sum()


def _contract(size: Size, keep: int, prior, survive, ranked, tail, played, seen,
              lattice, board, width: int, scratch: Scratch = None) -> np.ndarray:
    """
    One hero keep's folds, valued at this board and then let go: `[2, SUITS, ranks, crib]`.

    **Collapsed against the board rather than folded into objects.** `build` needs `Boundary`
    objects because a caller may ask about one at any board; `grid` asks at exactly one, so the
    ladder can be resolved to a single bit on the way past and the merge keys collapse with it.
    Identical to folding and then contracting, and a test requires it.
    """
    out = np.zeros((2, len(SUITS), size.ranks, width), dtype=np.float64)
    plane = lattice.values[:, :, slot_of(Seat.DEALER)]
    need_pone = size.target - int(board[0])
    need_dealer = size.target - int(board[1])
    # one buffer for every fold of this keep; `collapse_rows` hands it back zeroed
    scratch = Scratch(size) if scratch is None else scratch

    for seat, starter, packed, rows, spread, moves, base, heels in _pieces(
            size, keep, prior, survive, ranked, tail, played, seen):
        if seat == DEALER:
            # the hero's suit half is last in §5.3's order, so it shifts one total and the rows
            # collapse once for all five -- the same argument `_objects` makes for folding once
            got_rows = _collapse(packed, spread, moves, np.full(rows, base), heels,
                                 need_pone, need_dealer, scratch)
            for at, suit in enumerate(SUITS):
                got = np.zeros(width)
                leafkernel.over_collapsed(*got_rows, plane, int(board[0]), int(board[1]),
                                          size.target, int(suit), got)
                out[seat, at, starter] = 1.0 - got
        else:
            for at, suit in enumerate(SUITS):
                got_rows = _collapse(packed, spread, np.full(rows, base + suit), moves, heels,
                                     need_pone, need_dealer, scratch)
                got = np.zeros(width)
                leafkernel.over_collapsed(*got_rows, plane, int(board[0]), int(board[1]),
                                          size.target, 0, got)
                out[seat, at, starter] = got
    return out


#: Per-worker state for `grid`, built once by `_ready` rather than once a span. The play carries the
#: window's nodes but not the head, which is what keeps this shippable (see `Played`).
_BUILDER: dict = {}


def _ready(size, tail, prior, ranked, played, lattice, board, width, ceiling) -> None:
    _BUILDER.update(size=size, tail=tail, prior=prior, ranked=ranked, played=played,
                    lattice=lattice, board=board, width=width, ceiling=ceiling,
                    survive=surviving(size), seen={}, base=footprint())


def _keeps(span):
    """One run of hero keeps, contracted. Returns `(where it starts, [2, run, SUITS, ranks, crib])`."""
    first, stop = span
    held = _BUILDER
    out = np.zeros((2, stop - first, len(SUITS), held['size'].ranks, held['width']))
    scratch = Scratch(held['size'])
    for at in range(first, stop):
        out[:, at - first] = _contract(held['size'], at, held['prior'], held['survive'],
                                       held['ranked'], held['tail'], held['played'],
                                       held['seen'], held['lattice'], held['board'],
                                       held['width'], scratch)
        # checked per keep rather than per span: a span is hundreds of keeps and the point is to
        # stop before the host is in trouble, not to discover it afterwards
        _within(held['ceiling'], f'a grid worker at keep {at}', held['base'])
    return first, out


def values(size: Size, table: np.ndarray, basis, hand, seat: int, opponent=None) -> np.ndarray:
    """
    `(splits,)` -- every candidate's win probability for one six-card hand at one board.

    **Takes the size, not the `Prospect`.** It used to take the whole object and read `size` off it,
    which read as though the objects were needed here -- they are not. `G` is already the
    contraction of every one of them, so once `Prospect.table` has run, this reads `G` and the crib
    basis and nothing else. That is what makes `sweep` parallel for the price of one 73.8 MB array
    rather than 189,280 boundary objects, and the signature is where a reader should be able to see
    it.

    The contraction §5.4 describes, with `G` standing where the crib basis stands in the EV one:
    sum over the starter, over the hero's own suit half, and over what the crib scores.

    **The hero's own throw is known, so the stock knows about it.** `closing.starters` is told the
    crib's composition -- this seat's two cards exactly, and the opponent's as an expectation from
    §5.8's throw belief -- which is the correction §10.1 measures at -0.0031 against the true stock.

    **One contraction a split, not three nested loops.** Profiled, the cost here was never the
    arithmetic: `class_of` was recomputed 143 times a hand for fifteen distinct keeps, and the suit
    spread was re-enumerated per `(split, starter)` with `show.rules_of` rebuilt inside it 68,874
    times per 300 hands. So the fusion is to hoist what does not vary and let `einsum` do the rest --
    the same lesson as `over_starters`, where compiling the inner loop bought 1.3x and moving the
    outer one inside bought the rest.
    """
    keys = index_of_keep(size)
    basis.begin(hand, opponent)
    guess = basis.in_crib(opponent) / 2.0                 # one seat's half of the crib
    held = tuple(sorted(card // size.suits for card in hand))
    ranks = size.ranks

    out = np.zeros(len(list(combinations(range(size.dealt), size.thrown))))
    for at, throw in enumerate(combinations(hand, size.thrown)):
        keep = tuple(card for card in hand if card not in throw)
        where = keys[class_of(keep, size)]                # once a split, not once a cell
        mine = np.zeros(ranks)
        for card in throw:
            mine[card // size.suits] += 1.0
        spread = starters(size, held, in_crib=mine + guess)
        rows = basis.by_starter(throw)
        live = spread > 0.0
        if not live.any():
            continue

        # `[starter, suit half]`, and zero where this keep cannot be cut that rank at all -- which
        # is the same test `got.at(...) is None` was making one cell at a time
        suits = _suit_rows(keep, size)
        block = table[seat, where][:, live, :rows.shape[1]]        # (suit, starter, crib)
        # **not `einsum`.** With `optimize=True` it re-plans the contraction on every call, which on
        # arrays this small is all overhead -- measured at 1,603 us a hand against 940 for the loops
        # it replaced. Two explicit reductions do the same work and carry no planner.
        inner = (block * rows[live][None, :, :]).sum(axis=2)       # (suit, starter)
        out[at] = float((spread[live] * (suits[live] * inner.T).sum(axis=1)).sum())
    return out


def _suit_rows(keep, size: Size) -> np.ndarray:
    """
    `[starter rank, suit half]` -- `closing.suits_of` as a dense array, cached on the keep.

    A hand has fifteen keeps and asks each of them about every starter, so the dict form was
    rebuilt `ranks` times a split for an answer that depends on the keep and the rank alone. Rows
    for a rank this keep exhausts are left at zero, which is the same thing the per-cell `is None`
    test was checking and costs nothing to carry here.
    """
    got = _SUITS.get(keep)
    if got is None:
        dense = suit_rows(tuple(int(card) for card in keep), size)
        got = np.ascontiguousarray(dense[:, list(SUITS)])
        _SUITS[keep] = got
    return got


#: keyed on the cards, because the suit half reads them. Bounded by clearing rather than by an LRU:
#: a sweep walks 962,988 hand classes and only the fifteen keeps of the hand in flight are live
_SUITS: dict = {}


def sweep(size: Size, basis, hands: np.ndarray, seat: int, table: np.ndarray, opponent=None,
          report=None, workers: int | None = None, ceiling: int = PER_PROCESS) -> np.ndarray:
    """
    `(classes, thrown)` -- the best throw for every hand class at one board.

    One `table` for the whole sweep, which is the point of the factorisation: the per-board work is
    building `G` and everything after it is a contraction. `bulk.sweep`'s shape, under an objective
    `bulk` cannot take.

    **`table` is required, and the size is all else this needs.** `G` covers both seats and a round
    sweeps both, so building it inside made a caller pay twice -- 54 s each at the mini size against
    8.4 ms a hand class for the contraction it feeds. It used to be optional, with a `Prospect`
    passed in to build it from; but `G` is the contraction of every object that `Prospect` holds, so
    once it exists the objects are dead weight. Asking for the table and the size says that.

    **`workers` splits the classes, and this is the cheap kind of parallelism** (§6.8). Each class is
    independent and nothing is accumulated across them, so unlike the CFR solver -- whose workers
    each need their own mutable arrays -- a worker here holds only read-only state: `G` at 73.8 MB,
    memory mapped so the pages are shared, and a crib basis at 5.6 MB. The answer is
    `classes x thrown` int64, 15.4 MB for the whole standard sweep, so the runs come back through
    the pool rather than going to disk as `boundary.build`'s do.

    The result does not depend on `workers`: the runs are contiguous and each is written back at the
    position it came from, so a parallel sweep is the serial one's array exactly.
    """
    workers = parallel.allowed(workers)
    if workers == 1:
        return _over(size, table, basis, hands, seat, opponent, report=report)

    # **`G` goes to the workers as a file, not as an argument.** A spawned worker unpickles its
    # initargs privately, so passing the array would put a 73.8 MB copy in each of them; memory
    # mapped, they share one set of pages and the footprint stays flat in the worker count -- which
    # is the property §6.8 says this sweep has and the CFR solver does not.
    out = np.zeros((hands.shape[0], size.thrown), dtype=np.int64)
    room = pathlib.Path(tempfile.mkdtemp(prefix='prospect-G-'))
    try:
        held = room / 'table.npy'
        np.save(held, np.ascontiguousarray(table))
        spans = _spans(hands.shape[0], workers)
        done = 0
        with mp.get_context().Pool(workers, initializer=_prepare,
                                   initargs=(size, held, seat, opponent, ceiling)) as pool:
            for first, block in pool.imap_unordered(
                    _span, [(begin, hands[begin:stop]) for begin, stop in spans]):
                out[first:first + block.shape[0]] = block
                done += block.shape[0]
                if report is not None:
                    report(done, hands.shape[0])
    finally:
        shutil.rmtree(room, ignore_errors=True)
    return out


def _spans(n: int, workers: int, per: int = 8) -> list[tuple[int, int]]:
    """
    `n` classes cut into about `workers * per` contiguous runs.

    More runs than workers because the last one to start decides when the sweep ends: at exactly one
    run each, a worker that draws a slow stretch holds everyone else at the end. Contiguous rather
    than strided because the classes are enumerated in an order, and a reader comparing a parallel
    answer with a serial one should be able to see the same rows in the same places.
    """
    chunk = max(1, -(-n // max(1, workers * per)))
    return [(at, min(at + chunk, n)) for at in range(0, n, chunk)]


def _over(size: Size, table, basis, hands, seat: int, opponent=None, report=None) -> np.ndarray:
    """The sweep itself, over whatever classes it is given. One body, serial or in a worker."""
    slots = np.array(list(combinations(range(size.dealt), size.thrown)), dtype=np.int64)
    out = np.zeros((hands.shape[0], size.thrown), dtype=np.int64)
    for at, hand in enumerate(hands):
        six = tuple(int(card) for card in hand)
        _SUITS.clear()                     # only this hand's fifteen keeps are live
        best = int(values(size, table, basis, six, seat, opponent).argmax())
        out[at] = hand[slots[best]]
        if report is not None and at % 200 == 0:
            report(at, hands.shape[0])
    return out


#: Per-worker state, built once by `_prepare` rather than once a span. The crib basis is rebuilt
#: here rather than shipped because `values` calls `basis.begin`, which mutates it -- one shared
#: basis across workers would be a race, and the object is 5.6 MB to rebuild.
_WORKER: dict = {}


def _prepare(size: Size, held, seat: int, opponent, ceiling: int = PER_PROCESS) -> None:
    from version_5.src.model import crib as cribmod

    _WORKER['ceiling'] = ceiling
    _WORKER['base'] = footprint()
    _WORKER['size'] = size
    _WORKER['table'] = np.load(held, mmap_mode='r')
    _WORKER['basis'] = cribmod.crib_for(size)
    _WORKER['seat'] = seat
    _WORKER['opponent'] = opponent


def _span(work):
    """One run of classes, as `(where it starts, the throws)`. The position comes back with it
    because `imap_unordered` is what keeps a slow run from holding up the rest."""
    first, hands = work
    got = _over(_WORKER['size'], _WORKER['table'], _WORKER['basis'], hands,
                _WORKER['seat'], _WORKER['opponent'])
    # nothing here accumulates -- `G` is mapped and `_SUITS` is cleared a hand -- but that was the
    # reasoning about the other pool too, the day before it took the machine down (§6.8)
    _within(_WORKER['ceiling'], 'a sweep worker', _WORKER['base'])
    return first, got
