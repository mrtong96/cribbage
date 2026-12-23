"""
The hand after the last card is laid: §5.3's events 2, 4, 5 and 6, applied to a boundary cell.

`boundary.py` stores what the play produced and deliberately stores nothing else, because the play
never reads the starter and the rest of the hand reads nothing else. This is the other half of that
factorisation: given a cell and the two keeps, enumerate the starter and fold in what each one is
worth, in the order §5.3 fixes.

**The order is the whole content.** Heels is event 2, *before* a card is laid, so it lifts every
entry of the ladder rather than a total. The pone shows at event 4, which is the first thing after
the play that moves the pone, so it extends the ladder. The dealer shows at 5 and the crib pays at
6, both to the same seat and both after the pone is finished, so neither can reorder anything --
they only shift the dealer's final total. `Boundary.at` takes the four in exactly those roles and
this module is what decides the numbers.

**The starter is uniform over what neither seat kept, and that is exact for what is known here.**
Eight cards are held between the two keeps; the other 44 are the four in the crib and the 40 in the
stock, and nothing at a leaf distinguishes them. What it ignores is that the crib is *chosen*: a
policy that throws fives makes a five likelier to be in the crib and so less likely to be cut.
`crib.Crib.starters` measures the same shape of bias on the discard side at -0.051 points, so this
is named rather than assumed small -- it needs the discard policy, which a leaf does not have.

**Half of the show fits this axis and half does not** (§3.3, §6.3). `show.ranked` reads the rank
multiset and the starter's rank, which is exactly what a head leaf carries, and is exact. The other
half -- the flush and his nobs -- reads suits, and the head's axis is a rank multiset. So it is a
**parameter** here rather than a silent zero or a silent average:

  * `None`, the default, omits it and biases both shows low. Nothing is assumed.
  * `spread_of(size)` supplies it as a distribution over suit assignments of the keep. That is the
    best the rank axis can do and it is still wrong in a *policy-dependent* direction: a seat
    holding four of a suit keeps them, so a real keep is a flush far more often than a uniform suit
    assignment makes it. §6.3 measured 19% of rank-multiset collisions differing on the show by up
    to 4.19 points, which is this.

Making it exact means moving the head's axis to §6.3's show class, which carries `is_flush` and the
jack suits, at 3.67x the cells. That is a decision about the solver rather than about this module,
so what this module owes it is a measurement, and `drift` is it. Over 150 random keep pairs with a
real continuation, against `exactly`:

```
objective          suit half     mean gap   p95 |gap|     worst
EV (points)        off            +0.0291      0.3932    4.4091
EV (points)        on             +0.0201      0.1114    4.2045
W at (0, 0)        off            +0.0001      0.0008    0.0088
W at (0, 0)        on             +0.0000      0.0002    0.0084
W at (100, 100)    off            +0.0000      0.0014    0.0088
W at (100, 100)    on             +0.0001      0.0012    0.0084
W at (115, 115)    off            +0.0129      0.0541    0.5582
W at (115, 115)    on             +0.0066      0.0136    0.6775
```

**Far from the target the rank axis is free and near it the rank axis is not enough.** At (0, 0) and
(100, 100) the mean gap is `1e-4`, comfortably inside §4.5's `1e-3` budget, and the suit half buys
almost nothing. Six points from the target it is `0.0129` without the suit table and `0.0066` with
it -- over budget either way, by 13x and 6.6x -- and the worst case is `0.68`, which is most of a
win probability, because four points of flush decide who crossed first.

**The uniform-suit table halves the mean and does nothing for the tail, so do not reach for it.**
Measured against `exactly` over 250 keep pairs at (110, 110): with the suit half off, p99 is `0.240`
and the worst case `0.364`; with the table, `0.238` and `0.358`. It moves the *mean* because it is
right about the typical hand, and it is useless exactly when the hand is a flush -- which is the
case that decides games. Quoting the mean alone here would be §7.7's failure: a number that bounds
nothing, read as though it bounded the tail. What does close it is the show class, at `0.008` and
`0.011`, and that is a decision about the solver's axis rather than about this table.

So the axis decision has an answer with a shape: the rank axis is sufficient for the body of the
board and insufficient near the target, which is also where §5.2 says the board-aware model is the
only one that is right at all.

**The crib is the caller's**, because a leaf does not know the throws -- they were chosen in the
discard phase, and §5.8 makes the two a fixed point rather than a pipeline. `Boundary.at` folds it
in last, which is where §5.3 puts it.

**But it is evaluated per starter, and that is not a detail.** Being last, the crib cannot reorder
the ladder, which made it look separable from the cut. It is not: how *big* the crib is depends on
the starter, and the same cut that improves a hand improves the crib. `Cribs` carries that
conditioning and `Closing` evaluates it inside the starter loop. Measured against the rules at
`(110, 110)` a marginal read **-0.0047** where the conditioned basis reads `-0.0005`, and on a
single position where the crib decides the game the two differ by **0.106** -- the cuts that make a
`5C 5D JH 4S` crib huge are the cuts that make a `5S 5H 4D 6C` hand huge, so averaging hands the
dealer a crib on exactly the cuts where the pone would already have crossed.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from version_5.src.jit import leaf as leafkernel
from version_5.src.jit import show as showkernel
from version_5.src.model import boundary as bnd
from version_5.src.model.board import Lattice
from version_5.src.model.head import holdings_of, index_of_keep
from version_5.src.rules.seats import Seat, slot_of
from version_5.src.rules.size import Size

PONE, DEALER = 0, 1

#: the widest the suit half of a show can be, as a bound on the histogram: a flush of `kept` plus
#: one for the starter matching it, plus his nobs. Loose on purpose -- it sizes an axis (§3.7).
SUIT_SPAN = 8


def unseen(size: Size, *keeps) -> np.ndarray:
    """
    Rank counts of the cards none of `keeps` holds. The starter comes from here.

    **Clamped at zero rather than refused**, which matters because of who calls it. A head
    enumerates the full cross product of both seats' keeps, and at `kept` cards each that includes
    pairs no deal can produce -- both seats holding four aces wants eight. Those cells are real
    entries in the leaf matrix and something has to be written into them.

    Refusing was the first version and it stopped the solve. What a negative count means is that the
    pair is undealable, and the honest response is that such a cell carries no meaning: it should be
    weighted out by the caller's keep distribution (`Head.keeps`), not valued sensibly here. The
    clamp keeps it finite so that a caller who has *not* zeroed it gets a number in range rather
    than an exception halfway through valuing 38,485 leaves.

    `crib.Crib.starters` clamps the same way for the same reason, one phase over.
    """
    return np.maximum(_room(size, keeps), 0.0)


def dealable(size: Size, *keeps) -> bool:
    """Whether `keeps` can be dealt at all -- what `unseen` clamps away rather than refusing."""
    return bool((_room(size, keeps) >= 0).all())


def _room(size: Size, keeps) -> np.ndarray:
    """
    Cards of each rank the deck has left, **signed**: negative means over-subscribed.

    The sign is the whole reason this is one function. `unseen` clamps it and `dealable` tests it,
    and they had the same body with different last lines -- so the two answers could have drifted
    apart while each still looked right on its own.
    """
    got = np.full(size.ranks, size.suits, dtype=np.float64)
    for keep in keeps:
        for rank in keep:
            got[rank] -= 1.0
    return got


def starters(size: Size, *keeps, in_crib=None) -> np.ndarray:
    """
    `P(starter rank)`, given what the seats kept and what is already in the crib.

    **The cut comes from the stock, not from everything unseen.** Four of the cards neither seat
    kept were thrown, and a dealt card cannot be cut. Without `in_crib` this spreads the starter
    over all `deck - 2 * kept` unseen cards, which is the leaf's own information and is biased by
    what it is missing -- measured at **-0.0031** against the true stock at `(110, 110)`, three
    times §4.5's budget at the board where it is worst.

    `in_crib` closes it: the expected number of cards of each rank already in the crib, which
    `crib.Crib.in_crib` builds from §5.8's throw belief. It is an expectation rather than a count
    because a leaf does not know the throws, so the correction is only as good as that belief -- but
    the belief is a thing the loop already maintains, and ignoring it was strictly worse.

    What it still cannot see is that the crib is *chosen*: a policy that throws fives makes a five
    likelier to be in the crib than this correction's own weights say, if those weights came from a
    policy that has not converged. `crib.Crib.starters` measures the same shape one phase over at
    -0.051 points, and notes that measuring it with a random policy reads +0.006 -- so the easy
    measurement concludes there is nothing here.
    """
    got = unseen(size, *keeps)
    if in_crib is not None:
        got = np.maximum(got - np.asarray(in_crib, dtype=np.float64), 0.0)
    total = got.sum()
    if total <= 0:
        raise ValueError(f'{keeps} leaves no card that could be cut')
    return got / total


class Ranked:
    """
    The rank half of a show: `[keep rank multiset, starter rank]`, exact on this axis.

    Holds `boundary.shows`'s table together with the index that reaches it, because a caller with a
    rank multiset has no other way in and building the dict per call is most of the lookup.
    """

    __slots__ = ('size', 'table', '_at')

    def __init__(self, size: Size, table: np.ndarray = None):
        self.size = size
        self.table = bnd.shows(size) if table is None else table
        self._at = index_of_keep(size)

    def at(self, keep, starter: int) -> int:
        """What `keep` counts against this starter, suits excluded."""
        return int(self.table[self._at[tuple(sorted(keep))], starter])

    def index_of(self, keep) -> int:
        return self._at[tuple(sorted(keep))]

    def __repr__(self) -> str:
        return f'<Ranked over {self.table.shape[0]} keeps x {self.table.shape[1]} starters>'


@dataclass(frozen=True, slots=True)
class Suits:
    """
    The suit half of a show as a **distribution**, `[keep, starter rank, value]`.

    A distribution and not a mean, because `W` is not linear: a keep that is a flush one time in
    sixty-four is not a keep that scores 4/64 points. Averaging here would be the same mistake as
    averaging points across tie lines, which §5.6 already refuses one level down.
    """

    size: Size
    table: np.ndarray

    def spread(self, index: int, starter: int) -> np.ndarray:
        """
        `P(suit half = v)` for `v` in `0 .. SUIT_SPAN - 1`.

        **A row of zeros means the starter is impossible**, not that the show is worth nothing: a
        keep holding all `suits` cards of a rank leaves no card of it to cut. `starters` gives those
        the weight they deserve, which is none, so reaching one here means a caller enumerated a
        starter the keeps rule out.
        """
        got = self.table[index, starter]
        if not got.any():
            raise ValueError(
                f'keep {index} cannot be cut a rank-{starter} starter -- it holds every one of '
                f'them, and `starters` weights that at zero')
        return got

    @property
    def mean(self) -> float:
        return float((self.table * np.arange(self.table.shape[2])).sum() / self.table.shape[0]
                     / self.table.shape[1])

    def __repr__(self) -> str:
        return f'<Suits over {self.table.shape[0]} keeps, mean {self.mean:.4f}>'


def spread_of(size: Size) -> Suits:
    """
    Build `Suits` by enumerating suit assignments and asking the scorer (§6.5).

    **Enumerated rather than reasoned about.** The flush and nobs rules interact with the starter --
    a five-card flush needs the starter to match, and a hand cannot hold the jack that was cut --
    and `show.suited` already states both. Restating them as probabilities here would be the second
    implementation §6.5 exists to prevent, so this calls the kernel over every assignment instead.

    **Uniform over assignments, which is the assumption that limits it.** It conditions on the keep's
    ranks alone: not on the other seat's suits, and -- the one that matters -- not on the discard
    policy that chose the keep. See the module note.

    A `(keep, starter rank)` with no assignments at all is left as a row of zeros rather than made
    uniform: the keep holds every card of that rank, so there is nothing to cut. `Suits.spread`
    refuses such a row rather than returning a distribution over an impossible event.
    """
    rules = showkernel.rules_of(size)
    keeps = holdings_of(size, 0)
    got = np.zeros((len(keeps), size.ranks, SUIT_SPAN), dtype=np.float64)
    cards = np.zeros(size.kept, dtype=np.int64)

    for at, keep in enumerate(keeps):
        counts: dict = {}
        for rank in keep:
            counts[rank] = counts.get(rank, 0) + 1
        # one choice of suits per rank, which is what makes the cards distinct within a rank
        picks = [list(combinations(range(size.suits), many)) for _, many in sorted(counts.items())]
        ranks = sorted(counts)
        assignments = []
        for choice in product(*picks):
            hand = [rank * size.suits + suit
                    for rank, suits in zip(ranks, choice) for suit in suits]
            assignments.append(hand)

        for starter_rank in range(size.ranks):
            for hand in assignments:
                held = set(hand)
                for suit in range(size.suits):
                    starter = starter_rank * size.suits + suit
                    if starter in held:
                        continue            # the cut cannot be a card already in the hand
                    cards[:] = hand
                    value = int(showkernel.suited(cards, size.kept, starter, rules, False))
                    if value >= SUIT_SPAN:
                        raise ValueError(
                            f'{hand} against {starter} scores {value} on suits and SUIT_SPAN is '
                            f'{SUIT_SPAN} -- the histogram axis is too narrow (§3.7)')
                    got[at, starter_rank, value] += 1.0

    total = got.sum(axis=2, keepdims=True)
    return Suits(size, np.divide(got, total, out=np.zeros_like(got), where=total > 0))


@dataclass(frozen=True, slots=True)
class Cribs:
    """
    §5.4's crib basis as a distribution over crib points, **conditioned on the starter**.

    The crib is §5.3's last event and so can never reorder the ladder -- it only shifts the dealer's
    final total. That made it look separable, and it is not: how *big* the crib is depends on the
    cut, and the same cut that improves a hand improves the crib. Applying one marginal distribution
    across every starter averages exactly that correlation away. Measured against the rules at
    `(110, 110)`, the marginal read **-0.0047** where the per-starter basis read `-0.0005`, which is
    over §4.5's `1e-3` budget for the one term that was easiest to get right.

    **The axis travels with the table, because the two axes are not interchangeable.** A head
    enumerates starter *ranks* -- that is all its keep axis can name (§6.3). A caller holding cards
    enumerates *cards*, and has to: a crib flush needs all five of a suit, so the crib's score is not
    a function of the starter's rank alone. A rank-indexed basis can serve a card-indexed caller, by
    being coarser; the reverse cannot happen, and asking for it raises rather than reading another
    starter's row.
    """

    #: what `spread` is indexed by
    RANK, CARD, FLAT = 'rank', 'card', 'flat'

    by: str
    at: object

    @classmethod
    def flat(cls, weights) -> 'Cribs':
        """One distribution for every starter -- what a caller with no basis at all can supply."""
        return cls(cls.FLAT, np.asarray(weights, dtype=np.float64))

    @classmethod
    def by_rank(cls, at) -> 'Cribs':
        """`starter rank -> distribution`. The finest basis a head's axis can carry."""
        return cls(cls.RANK, at)

    @classmethod
    def by_card(cls, at) -> 'Cribs':
        """`starter card -> distribution`. Exact, and the only axis that can price a crib flush."""
        return cls(cls.CARD, at)

    def spread(self, starter: int, axis: str, size: Size):
        """
        The distribution at one starter, named on `axis`.

        Raises rather than coercing when this basis is too coarse for what the caller enumerates --
        a card-indexed basis asked for a rank has no answer that is not a silent average.
        """
        if self.by == self.FLAT:
            return self.at
        if self.by == axis:
            return self.at(starter)
        if self.by == self.RANK and axis == self.CARD:
            return self.at(starter // size.suits)
        raise ValueError(
            f'this basis is indexed by {self.by} and the caller enumerates by {axis}. A crib flush '
            f'needs five of a suit, so a card-indexed basis cannot answer for a rank without '
            f'averaging over the thing that distinguishes them.')


def as_cribs(crib) -> Cribs | None:
    """Accept `None`, a raw distribution, or a `Cribs`. Raw means flat, which is what it is."""
    if crib is None or isinstance(crib, Cribs):
        return crib
    if callable(crib):
        raise TypeError(
            'a bare callable does not say whether it is indexed by starter rank or starter card. '
            'Wrap it: `Cribs.by_rank(...)` or `Cribs.by_card(...)`.')
    return Cribs.flat(crib)


def crib_of(thrown, size: Size, ranked: Ranked = None) -> Cribs:
    """
    The crib's **exact** score per starter, for a caller that knows all four cards thrown to it.

    `thrown` is every card in the crib, from both seats. Scored through the same kernel a hand is,
    with `is_crib` set -- the one rule that differs is that a crib flush needs the starter too, and
    `show.flush` owns it (§6.5).
    """
    cards = np.asarray(sorted(int(card) for card in thrown), dtype=np.int64)
    rules = showkernel.rules_of(size)
    counts, ways = showkernel.scratch_of(size)

    def at(starter: int):
        showkernel.tally(cards, cards.shape[0], starter, rules, counts)
        points = int(showkernel.ranked(counts, rules, ways))
        points += int(showkernel.suited(cards, cards.shape[0], starter, rules, True))
        got = np.zeros(points + 1, dtype=np.float64)
        got[points] = 1.0
        return got

    return Cribs.by_card(at)


def coarsen(crib: Cribs, size: Size, pool, to: str = Cribs.FLAT) -> Cribs:
    """
    Collapse a card-indexed basis onto a coarser axis by averaging over `pool`.

    Two destinations, and both are worth having as measurements rather than only as descriptions.
    `FLAT` is exactly what applying the crib outside the starter loop amounted to, so the old and
    new behaviour can be run side by side on one cell. `RANK` is the finest basis a head's axis can
    hold: it keeps the conditioning that a five-cut makes a big crib and drops only the suit, which
    is what a rank multiset cannot name anyway.
    """
    pool = list(pool)
    if not pool:
        raise ValueError('a basis cannot be averaged over an empty pool')
    rows = {card: np.asarray(crib.spread(card, Cribs.CARD, size), dtype=np.float64)
            for card in pool}
    width = max(row.shape[0] for row in rows.values())

    def over(cards) -> np.ndarray:
        got = np.zeros(width, dtype=np.float64)
        for card in cards:
            got[:rows[card].shape[0]] += rows[card] / len(cards)
        return got

    if to == Cribs.FLAT:
        return Cribs.flat(over(pool))
    if to != Cribs.RANK:
        raise ValueError(f'{to} is not a coarser axis than a card')

    # a rank with nothing left in the pool cannot be cut, so `starters` weights it at zero and this
    # row is never read -- it is filled with the pool's average rather than left as garbage
    table = np.repeat(over(pool)[None, :], size.ranks, axis=0)
    for rank in range(size.ranks):
        here = [card for card in pool if card // size.suits == rank]
        if here:
            table[rank] = over(here)
    return Cribs.by_rank(lambda rank: table[rank])


class Closing:
    """
    §5.3's events 2, 4, 5 and 6, over one boundary cell.

    `suits` is the suit half of the show, or `None` to omit it. Everything else is exact on the
    axis a head leaf carries.
    """

    __slots__ = ('size', 'ranked', 'suits', 'in_crib')

    def __init__(self, size: Size, ranked: Ranked = None, suits: Suits = None, in_crib=None):
        self.size = size
        self.ranked = Ranked(size) if ranked is None else ranked
        self.suits = suits
        #: expected cards of each rank already in the crib, so the starter comes from the stock
        #: rather than from everything unseen. `None` spreads it over the unseen, which is biased
        self.in_crib = None if in_crib is None else np.asarray(in_crib, dtype=np.float64)

    def _shows(self, keep, starter: int):
        """`(values, weights)` for one seat's show at one starter. One spike when suits are off."""
        base = self.ranked.at(keep, starter)
        if self.suits is None:
            return (base,), (1.0,)
        spread = self.suits.spread(self.ranked.index_of(keep), starter)
        live = np.nonzero(spread)[0]
        return tuple(base + int(v) for v in live), tuple(float(spread[v]) for v in live)

    def value(self, cell: bnd.Boundary, lattice: Lattice, board, pone_keep, dealer_keep,
              crib=None) -> float:
        """
        The **pone's** win probability for this cell, averaged over the starter.

        `pone_keep` and `dealer_keep` are each seat's whole `kept` cards as a rank multiset -- what
        they show, which at a leaf is what they still hold *plus* what they laid. Passing only the
        remainder is the mistake this argument's name is trying to prevent.

        **Compiled when the suit half is off, which is the path a head takes.** A head values every
        leaf cell through here -- 140,625 of them at the mini size and 306,954,193 at the standard
        one -- and the interpreted loop spent most of a cell on numba entry overhead, once a starter.
        With `suits` on, each seat's show is a distribution rather than a value and the loop stays in
        Python; `_slowly` is that loop and a test requires the two to agree.
        """
        if self.suits is None:
            return self._quickly(cell, lattice, board, pone_keep, dealer_keep, crib)
        return self._over(cell, pone_keep, dealer_keep, crib,
                          lambda mine, theirs, heels, here: cell.at(lattice, board, mine=mine,
                                                                    theirs=theirs, heels=heels,
                                                                    crib=here))

    def _quickly(self, cell, lattice, board, pone_keep, dealer_keep, crib) -> float:
        """The whole closing in one kernel entry: every starter, every crib score."""
        size = self.size
        spread = starters(size, pone_keep, dealer_keep, in_crib=self.in_crib)
        crib = as_cribs(crib)

        # `[starter, crib score]`, rectangular. A basis may hand back rows of different lengths --
        # `crib_of` sizes each to the score it carries -- and a starter the keeps rule out has no
        # row at all, so the width is taken from the widest and the rest are padded with zero mass
        if crib is None:
            rows = np.ones((size.ranks, 1), dtype=np.float64)
        else:
            live = [np.asarray(crib.spread(s, Cribs.RANK, size), dtype=np.float64)
                    if spread[s] > 0.0 else None for s in range(size.ranks)]
            width = max((row.shape[0] for row in live if row is not None), default=1)
            rows = np.zeros((size.ranks, width), dtype=np.float64)
            for s, row in enumerate(live):
                if row is not None:
                    rows[s, :row.shape[0]] = row
        mine = np.array([self.ranked.at(pone_keep, s) for s in range(size.ranks)], dtype=np.int64)
        theirs = np.array([self.ranked.at(dealer_keep, s) for s in range(size.ranks)],
                          dtype=np.int64)
        heels = np.zeros(size.ranks, dtype=np.int64)
        if size.jack is not None:
            heels[size.jack] = bnd.PER_HEELS
        room = np.zeros(cell.ladder.shape[1] + int(mine.max()) + 1, dtype=np.int64)
        return float(leafkernel.over_starters(
            cell.pone, cell.dealer, cell.weight, cell.ladder,
            lattice.values[:, :, slot_of(Seat.DEALER)], int(board[0]), int(board[1]), size.target,
            np.asarray(spread, dtype=np.float64), mine, theirs, heels, rows, room))

    def block(self, packed: bnd.Packed, lattice: Lattice, board, pone_keeps, dealer_keeps,
              idle: float) -> np.ndarray:
        """
        `value` over a whole leaf block at once: `[len(pone_keeps), len(dealer_keeps)]`.

        **The same answer as calling `value` per cell**, and a test requires it. What changes is
        where the work sits. Per cell, `value` rebuilt both shows and the starter spread from the
        two keeps; here each show is read once per row or per column, because it depends on one
        seat's keep alone, and the deck's remaining ranks separate into a per-row and a per-column
        histogram whose difference from the full deck is the whole of `_room`.

        That leaves the starter spread as the only per-cell quantity, and one kernel entry a block
        rather than one a cell.

        Available only where `value` takes its compiled path: no suits, and no crib. A crib basis is
        a distribution per cell, so batching it would mean an array indexed by both keeps as well as
        starter and score, which is a different object than this one.
        """
        if self.suits is not None:
            raise ValueError('the suit half is per cell, so a block cannot carry it')
        size = self.size
        rows, cols = len(pone_keeps), len(dealer_keeps)

        shows_pone = np.ascontiguousarray(
            self.ranked.table[[self.ranked.index_of(keep) for keep in pone_keeps]])
        shows_dealer = np.ascontiguousarray(
            self.ranked.table[[self.ranked.index_of(keep) for keep in dealer_keeps]])

        # `_room`, split: the deck less what each seat holds, and neither term reads the other
        held_pone = np.zeros((rows, size.ranks), dtype=np.float64)
        for p, keep in enumerate(pone_keeps):
            for rank in keep:
                held_pone[p, rank] += 1.0
        held_dealer = np.zeros((cols, size.ranks), dtype=np.float64)
        for d, keep in enumerate(dealer_keeps):
            for rank in keep:
                held_dealer[d, rank] += 1.0
        room = size.suits - held_pone[:, None, :] - held_dealer[None, :, :]

        playable = (room >= 0).all(axis=2)
        free = np.maximum(room, 0.0)
        if self.in_crib is not None:
            free = np.maximum(free - self.in_crib, 0.0)
        total = free.sum(axis=2)
        # an undealable cell takes `idle` and never reads its spread, so a zero row is safe here
        # where `starters` raises -- it is asked about one pair and this is asked about every pair
        spread = np.where(total[:, :, None] > 0, free / np.where(total[:, :, None] > 0,
                                                                total[:, :, None], 1.0), 0.0)

        heels = np.zeros(size.ranks, dtype=np.int64)
        if size.jack is not None:
            heels[size.jack] = bnd.PER_HEELS
        scratch = np.zeros(packed.width + int(shows_pone.max()) + 1, dtype=np.int64)
        out = np.zeros((rows, cols), dtype=np.float64)
        return leafkernel.over_block(
            packed.start, packed.count, packed.pone, packed.dealer, packed.weight, packed.ladder,
            spread, shows_pone, shows_dealer, heels, playable, float(idle),
            lattice.values[:, :, slot_of(Seat.DEALER)], int(board[0]), int(board[1]), size.target,
            scratch, out)

    def _slowly(self, cell: bnd.Boundary, lattice: Lattice, board, pone_keep, dealer_keep,
                crib=None) -> float:
        """The interpreted starter loop `_quickly` replaced, kept so the kernel answers to it."""
        return self._over(cell, pone_keep, dealer_keep, crib,
                          lambda mine, theirs, heels, here: cell.at(lattice, board, mine=mine,
                                                                    theirs=theirs, heels=heels,
                                                                    crib=here))

    def differential(self, cell: bnd.Boundary, pone_keep, dealer_keep, crib=None) -> float:
        """
        §5.1's other objective over the same events, for checking `value` against the EV solve.

        The same enumeration with the same weights, which is what makes the affine check mean
        something: if the two disagreed in what they enumerate, an affine `W` could reproduce the
        EV answer while both were wrong.
        """
        return self._over(cell, pone_keep, dealer_keep, crib,
                          lambda mine, theirs, heels, here: cell.differential(
                              mine=mine, theirs=theirs, heels=heels, crib=here))

    def _over(self, cell, pone_keep, dealer_keep, crib, apply) -> float:
        """The starter enumeration both objectives share. Only `apply` differs."""
        heels_rank = self.size.jack
        spread = starters(self.size, pone_keep, dealer_keep, in_crib=self.in_crib)
        crib = as_cribs(crib)

        got = 0.0
        for starter in range(self.size.ranks):
            share = float(spread[starter])
            if share <= 0.0:
                continue
            heels = bnd.PER_HEELS if heels_rank is not None and starter == heels_rank else 0
            # **inside the loop, which is the whole point.** The crib's size depends on the cut, so
            # a basis evaluated once outside averages away the correlation between a good starter
            # and a good crib
            here = None if crib is None else crib.spread(starter, Cribs.RANK, self.size)
            mine, mine_at = self._shows(pone_keep, starter)
            theirs, theirs_at = self._shows(dealer_keep, starter)
            for a, one in enumerate(mine):
                for b, two in enumerate(theirs):
                    got += share * mine_at[a] * theirs_at[b] * apply(one, two, heels, here)
        return float(got)

    def __repr__(self) -> str:
        return (f'<Closing at {self.size}, suits {"off" if self.suits is None else "on"}, '
                f'stock {"known" if self.in_crib is not None else "unseen"}>')


def suits_of(cards, starter: int, size: Size) -> dict:
    """
    `{suit half: probability}` for one concrete holding and one **starter rank**.

    A head enumerates starter ranks and the flush and nobs read the starter's *suit*, so a caller
    holding cards still has a small distribution rather than a value. Exact -- it enumerates the
    cards of that rank the holding leaves and asks `boundary.suited` for each, which is the rule
    itself rather than a second statement of it (§6.5).

    This is the hero's own half. The opponent's is the one that needs §6.3's show class and is
    §10.1's deferred entry.

    One row of `suit_rows`, which is where the work is -- see there for why it is done all ranks at
    once rather than one at a time.
    """
    row = suit_rows(tuple(int(card) for card in cards), size)
    if not row[starter].any():
        raise ValueError(f'{cards} holds every card of rank {starter}, so none can be cut')
    return {value: float(row[starter, value]) for value in np.nonzero(row[starter])[0]}


@functools.lru_cache(maxsize=4096)
def suit_rows(cards: tuple, size: Size) -> np.ndarray:
    """
    `[starter rank, suit half]` -- the hero's flush and nobs against every cut, for one holding.

    **All ranks at once, and cached, because the per-rank form was the sweep's largest cost.** A
    hand asks its fifteen keeps about every starter, so the one-rank version was called 75 times a
    hand and reached `boundary.suited` 240 times -- and each of those converted the holding to an
    array and rebuilt `show.rules_of` again. Hoisting both out of the loop is the whole optimisation;
    the arithmetic underneath was never the cost.

    A rank the holding exhausts leaves a row of zeros rather than an error: `starters` weights that
    cut at zero anyway, and a caller sweeping every rank should not have to know which ones to skip.
    """
    got = np.zeros((size.ranks, SUIT_SPAN))
    hand = np.asarray(sorted(cards), dtype=np.int64)
    rules = showkernel.rules_of(size)
    held = set(cards)
    for starter in range(size.ranks):
        live = [starter * size.suits + suit for suit in range(size.suits)
                if starter * size.suits + suit not in held]
        for card in live:
            value = int(showkernel.suited(hand, hand.shape[0], card, rules, False))
            got[starter, value] += 1.0 / len(live)
    return got


def exactly(cell: bnd.Boundary, size: Size, pone_cards, dealer_cards, lattice: Lattice = None,
            board=None, crib=None, ranked: Ranked = None, pool=None) -> float:
    """
    The same closing for a caller that holds **cards**, which makes every term exact.

    The starter is enumerated by card rather than by rank, and the suit half comes from
    `boundary.suited` off the actual holding rather than from a distribution over suit assignments.
    Nothing is approximated here -- this is what `Closing` is an approximation *of*, and `drift`
    measures the gap.

    The discard phase has cards and should use this. The head does not: its axis is a rank multiset
    (§6.3), which is the whole reason `Closing` exists.

    `lattice` selects the objective the way §5.1 does: given one, the pone's win probability at
    `board`; without one, the pone's differential.

    `pool` is which cards could be cut, defaulting to **everything neither seat kept**. That default
    is the leaf's information and is not the truth: the four cards in the crib are dealt and cannot
    be the starter. A caller that knows the throws should pass the real stock, and the difference
    between the two is one of the approximations `Closing` inherits.

    **`crib` is a `Cribs`, and for an exact answer it has to be indexed by card.** The crib's score
    is a function of the starter -- the same cut that improves a hand improves the crib -- so a
    single distribution across every starter averages away the correlation that matters. A caller
    holding the throws should pass `crib_of(thrown, size)`; a raw array is still accepted and means
    a flat basis, which is what a head with no throw distribution is left with.
    """
    ranked = Ranked(size) if ranked is None else ranked
    if pool is None:
        held = set(pone_cards) | set(dealer_cards)
        pool = [card for card in range(size.deck) if card not in held]
    pool = list(pool)
    if not pool:
        raise ValueError('there is no card left to cut')

    pone_keep = tuple(sorted(card // size.suits for card in pone_cards))
    dealer_keep = tuple(sorted(card // size.suits for card in dealer_cards))
    crib = as_cribs(crib)

    got = 0.0
    for starter in pool:
        rank = starter // size.suits
        mine = ranked.at(pone_keep, rank) + bnd.suited(pone_cards, starter, size)
        theirs = ranked.at(dealer_keep, rank) + bnd.suited(dealer_cards, starter, size)
        heels = bnd.PER_HEELS if size.jack is not None and rank == size.jack else 0
        here = None if crib is None else crib.spread(starter, Cribs.CARD, size)
        got += (cell.differential(mine, theirs, heels, here) if lattice is None
                else cell.at(lattice, board, mine, theirs, heels, here))
    return got / len(pool)


def drift(cell: bnd.Boundary, size: Size, pone_cards, dealer_cards, lattice: Lattice = None,
          board=None, crib=None, suits: Suits = None, ranked: Ranked = None,
          pool=None) -> tuple[float, float, float]:
    """
    What the rank axis costs on one cell: `(rank axis, exact, difference)`.

    The number the head-axis decision needs, and the same shape of measurement `shows.drift` makes
    one level down -- named and measured rather than absorbed.

    **Run it with and without `suits`.** Without, the gap is the whole suit half and is biased one
    way: both shows are low, so hands cross later than they should. With, the gap is what a uniform
    suit assignment gets wrong about a keep that was *chosen*, which is the part no rank-indexed
    table can fix and the part that decides whether the head's axis has to move to §6.3's show class.
    """
    ranked = Ranked(size) if ranked is None else ranked
    shut = Closing(size, ranked=ranked, suits=suits)
    pone_keep = tuple(sorted(card // size.suits for card in pone_cards))
    dealer_keep = tuple(sorted(card // size.suits for card in dealer_cards))
    approx = (shut.differential(cell, pone_keep, dealer_keep, crib) if lattice is None
              else shut.value(cell, lattice, board, pone_keep, dealer_keep, crib))
    want = exactly(cell, size, pone_cards, dealer_cards, lattice, board, crib, ranked, pool)
    return approx, want, want - approx
