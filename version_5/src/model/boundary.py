"""
The board-free boundary: a hand's ordered outcome, valued at any board (DESIGN.md §5.5, §5.6, §5.1).

§5.5 makes the continuation **score-free** so that one evaluation serves all 14,641 boards, and calls
that a constraint rather than a convenience. This carries the same property one level up: what a leaf
of the window produces is not a number but a distribution over *ordered* hand outcomes, and a board
turns one into a win probability by reading a lattice. Build it once, contract it per board.

**An outcome is `(pone points, dealer points, ladder)`**, which is exactly what §5.6 says a leaf must
carry. The totals alone cannot decide a hand near the target, because when both seats would cross the
winner is whoever crossed first; the ladder records the dealer's running total at the moment the pone
first reached each score, and `jit.leaf.crossed_first` reads it in `O(1)`.

**The crib is last in §5.3's order, and that is worth more than it looks.** Being last, it can never
reorder the ladder -- it only shifts the dealer's final total. So it does not belong in the stored
outcome at all: a caller convolves it in at use time from §5.4's basis, and one boundary serves every
throw distribution as well as every board. The dealer's show is last-but-one and shifts nothing else
either, so the ladder is complete once the pone has shown.

Heels is the opposite case and has to be folded in **first**: two to the dealer before a card is laid
(§5.3's event 2), so it raises every ladder entry rather than a total. §5.6 records version_4 placing
it at the boundary instead and reading 0.4109 where the rules play 0.3871.

**The shows are not stored here, and that is a factorisation rather than an approximation.** The play
never reads the starter and the shows read nothing else, so given the keeps the two are exactly
independent -- and storing the shows per cell repeats one shared table 307 million times. Folding
them in measured **83.1 GB against 6.75**, for the same answer. `shows` is that table.

The order still composes deterministically, because §5.3 runs the play to completion before either
seat shows: a cell's ladder is finished when it is stored, and a show only extends it.

**The sweep that builds all of them writes shards and returns counts** (`build`, §6.7, §6.8).
Handing the cells back through a process pool instead measured 0.6 s to move 18.7 MB at fourteen
workers, which at the sweep's 7.6 GB is about four minutes of pickle against a five-minute build --
so each worker writes its own file and the parent learns a number. That also makes a kill cost one
shard rather than the run. Memory is not what binds this one: a worker holds the tail's table
read-only and nothing is written back, so peak RSS is flat in the worker count at 0.5-0.6 GB, where
§6.8's CFR solver grows with it because each of its workers needs a mutable accumulator.

**The show splits the way §3.3 does, and only half of it fits a rank axis** (§6.3). `show.ranked`
reads the rank multiset and the starter's rank -- exact on the axis a boundary cell already has.
`show.suited` reads the flush and his nobs, which need cards: **19% of holdings sharing a rank
multiset differ on their show, by up to 4.19 points**, which is the flush, and is the +4.11 §6.3
records version_4 losing by taking the play's quotient for the show. So the suited half is applied by
whoever holds the cards and is never averaged into a cell.
"""
from __future__ import annotations

import multiprocessing as mp
import pathlib
import time
from dataclasses import dataclass

import numpy as np

from version_5.src.jit import leaf as leafkernel
from version_5.src.jit import show as showkernel
from version_5.src.model import tail as tailmod
from version_5.src.model import window
from version_5.src.model.board import Lattice, winrate
from version_5.src.model.head import holdings_of
from version_5.src.model.tabular import Tabular
from version_5.src.rules.seats import Seat, slot_of
from version_5.src.rules.size import Size
from version_5.src.store import artifact, checkpoint, parallel

#: the dealer's two for turning a jack (§5.3's event 2), re-exported so this module's order is
#: readable in one place rather than assembled from three
PER_HEELS = 2


@dataclass(frozen=True, slots=True)
class Boundary:
    """
    What one leaf cell produces, as weighted ordered outcomes. **No board anywhere.**

    `pone` and `dealer` are totals through the dealer's show; `ladder[i]` is the order for outcome
    `i`, complete because nothing after the pone's show moves the pone. `weight` sums to one.

    Stored column-wise rather than as a list of objects because the contraction is a reduction over
    outcomes and a caller with many cells wants them contiguous.
    """

    pone: np.ndarray
    dealer: np.ndarray
    ladder: np.ndarray
    weight: np.ndarray

    def __post_init__(self) -> None:
        n = self.pone.shape[0]
        if not (self.dealer.shape[0] == n == self.weight.shape[0] == self.ladder.shape[0]):
            raise ValueError('every column must describe the same outcomes')
        # **a plain comparison, not `np.isclose`.** This validates one scalar and `isclose` is a
        # general broadcasting routine -- 7.5 us against 0.5, which was 23% of the whole build.
        # A check that costs a quarter of the thing it checks gets skipped by the next person.
        got = float(self.weight.sum())
        if abs(got - 1.0) > 1e-9:
            raise ValueError(f'the weights are a distribution and sum to {got}')

    @property
    def outcomes(self) -> int:
        return int(self.pone.shape[0])

    @property
    def nbytes(self) -> int:
        return int(self.pone.nbytes + self.dealer.nbytes + self.ladder.nbytes
                   + self.weight.nbytes)

    def at(self, lattice: Lattice, board, mine: int = 0, theirs: int = 0,
           heels: int = 0, crib=None) -> float:
        """
        The **pone's** win probability, with one starter's shows applied (§5.3's order).

        `mine` and `theirs` are the two shows and `heels` the dealer's two for a jack, all supplied
        by the caller because they read the starter and a stored cell does not. `crib` is §5.4's
        basis, which the head cannot know because it does not know the throws.

        Each lands where §5.3 puts it. **Heels is event 2**, before a card, so it lifts every entry
        the play wrote rather than a total -- §5.6 records version_4 putting it at the boundary and
        reading 0.4109 where the rules play 0.3871. **The pone's show extends the ladder**, being
        the first thing after the play to move the pone. **The dealer's show and the crib are last
        and move only a total**, which is why neither can reorder anything.
        """
        crib = np.array([1.0]) if crib is None else np.asarray(crib, dtype=np.float64)
        return float(self.over_crib(lattice, board, mine, theirs, heels, crib.shape[0]) @ crib)

    def over_crib(self, lattice: Lattice, board, mine: int = 0, theirs: int = 0,
                  heels: int = 0, width: int = 1) -> np.ndarray:
        """
        `[crib score]` -- the pone's win probability at each, in **one pass** over the outcomes.

        `at` is this contracted against a distribution, and is written that way rather than beside
        it: a caller that wants every crib score -- `prospect.Prospect.table` does, for all of them
        at once -- was otherwise calling `at` once per score and walking the outcomes `width` times.
        39x at the standard size, for one loop moved inside another.

        The crib is last in §5.3's order and only shifts the dealer's total, which is exactly why
        the sweep over it can sit inside the outcome loop instead of outside it.

        **Compiled, because near the target Python was at its worst.** The branch depends on whether
        both seats could cross, and interpreted that cost tracked the crossing fraction -- 333 us an
        object where nothing crosses against 22,202 where everything does. §8's sweep *starts* at the
        corner, so the expensive case was the first one it would meet. `jit.leaf.over_crib` is flat
        at 27-37 us either way; the loop below is kept as `_over_crib`, and a test requires the two
        to agree.
        """
        got = np.zeros(width, dtype=np.float64)
        leafkernel.over_crib(
            self.pone, self.dealer, self.weight, self.ladder,
            lattice.values[:, :, slot_of(Seat.DEALER)],
            int(board[0]), int(board[1]), lattice.size.target, int(mine), int(theirs), int(heels),
            np.zeros(self.ladder.shape[1] + mine + 1, dtype=np.int64), got)
        return got

    def _over_crib(self, lattice: Lattice, board, mine: int = 0, theirs: int = 0,
                   heels: int = 0, width: int = 1) -> np.ndarray:
        """
        The interpreted reference `over_crib` replaced, kept so the kernel has something to answer to.

        §7.1's argument in miniature: the thing that exists to be read and disbelieved is worth
        keeping beside the thing that is fast. It reaches `winrate` -- which is where §5.6's three
        cases are written in prose -- so the kernel is checked against the rule rather than against
        another copy of itself.
        """
        value = winrate(lattice, board)
        room = np.zeros(self.ladder.shape[1] + mine + 1, dtype=np.int64)
        got = np.zeros(width, dtype=np.float64)
        for i in range(self.outcomes):
            pone, dealer = int(self.pone[i]), int(self.dealer[i]) + heels
            room[:pone + 1] = self.ladder[i][:pone + 1]
            room[1:pone + 1] += heels
            room[pone + 1:pone + mine + 1] = dealer
            for c in range(width):
                got[c] += self.weight[i] * value(pone + mine, dealer + theirs + c, room)
        return got

    def differential(self, mine: int = 0, theirs: int = 0, heels: int = 0, crib=None) -> float:
        """
        The pone's expected point differential -- §5.1's other objective, read off the same cell.

        Here so that a boundary can be checked against the EV solve without a lattice, and because
        an affine `W` must reproduce exactly this (`at` against `Lattice.affine`).
        """
        mean = 0.0 if crib is None else float((np.arange(len(crib)) * crib).sum())
        got = float((self.weight * (self.pone - self.dealer)).sum())
        return got + mine - theirs - heels - mean

    def __repr__(self) -> str:
        return (f'<boundary of {self.outcomes} outcome(s), pone {self.pone.min()}-'
                f'{self.pone.max()}, dealer {self.dealer.min()}-{self.dealer.max()}, '
                f'{self.nbytes / 1e3:.1f} kB>')


def compress(pone, dealer, ladder, weight) -> Boundary:
    """
    Merge outcomes that are identical in totals **and** order, summing their weights.

    Worth doing rather than storing one row per starter: the shows repeat heavily across starters,
    and two starters that produce the same totals by the same route are the same outcome. The order
    has to be part of the key -- two hands with equal totals and different ladders are the pair §5.6
    says a point pair cannot tell apart.
    """
    # **trimmed to the pone's reach, not the rules' bound.** `jit.leaf.reach` sizes a buffer and is
    # deliberately loose -- 245 entries at the standard size where a hand uses about 25. Keeping the
    # slack would make a cell 31.7 kB where it is 3.2, and this is the object §6.8 says is large.
    width = int(max(pone)) + 1 if len(pone) else 1
    ladder = ladder[:, :width]

    # most cells have one outcome (measured at 1.58 with a real continuation), and there is nothing
    # to merge in that case -- the dict, the key bytes and the rebuild are all pure overhead
    if len(pone) == 1:
        return Boundary(np.asarray(pone), np.asarray(dealer),
                        np.ascontiguousarray(ladder), np.asarray(weight, dtype=np.float64))

    rows = len(pone)
    out = (np.zeros(rows, dtype=np.int64), np.zeros(rows, dtype=np.int64),
           np.zeros((rows, width), dtype=np.int64), np.zeros(rows, dtype=np.float64))
    n = leafkernel.merge_lines(np.ascontiguousarray(pone, dtype=np.int64),
                               np.ascontiguousarray(dealer, dtype=np.int64),
                               np.ascontiguousarray(ladder, dtype=np.int64),
                               np.ascontiguousarray(weight, dtype=np.float64), width, *out)
    return Boundary(out[0][:n], out[1][:n], np.ascontiguousarray(out[2][:n]), out[3][:n])


@dataclass(frozen=True, slots=True)
class Packed:
    """
    A whole leaf block's outcomes in one set of arrays, for `jit.leaf.over_block`.

    Cell `(p, d)` owns rows `start[p, d]` through `start[p, d] + count[p, d]`. `ladder` is padded to
    the block's widest, which `compress` trims per cell -- 8 to 17 at the standard size against the
    245 `jit.leaf.reach` allows, so padding to the block's own maximum and not to the rules' bound
    is what keeps a block at a few megabytes.
    """

    start: np.ndarray
    count: np.ndarray
    pone: np.ndarray
    dealer: np.ndarray
    ladder: np.ndarray
    weight: np.ndarray

    @property
    def width(self) -> int:
        return int(self.ladder.shape[1])


def packed_block(cells, rows: int, cols: int) -> Packed:
    """
    Pack `rows * cols` boundaries, given row-major, into one `Packed`.

    The cells of a block are produced one at a time and consumed all at once, and this is the join
    between those two shapes. Nothing here reads the board or a keep, so one pack answers every leaf
    of a unit (`window.leaf_units`) -- which is the whole reason the blocks are built per unit.
    """
    counts = np.array([one.outcomes for one in cells], dtype=np.int64)
    width = max((one.ladder.shape[1] for one in cells), default=1)
    total = int(counts.sum())

    pone = np.zeros(total, dtype=np.int64)
    dealer = np.zeros(total, dtype=np.int64)
    weight = np.zeros(total, dtype=np.float64)
    ladder = np.zeros((total, width), dtype=np.int64)

    at = 0
    starts = np.zeros(len(cells), dtype=np.int64)
    for i, one in enumerate(cells):
        n = one.outcomes
        starts[i] = at
        pone[at:at + n] = one.pone
        dealer[at:at + n] = one.dealer
        weight[at:at + n] = one.weight
        ladder[at:at + n, :one.ladder.shape[1]] = one.ladder
        at += n
    return Packed(starts.reshape(rows, cols), counts.reshape(rows, cols),
                  pone, dealer, ladder, weight)


def shows(size: Size) -> np.ndarray:
    """
    `[keep rank multiset, starter rank]` -- the rank half of a show, shared by every cell.

    §3.3's split, and the half that fits the axis a boundary already has. The suit half is `suited`
    below, which needs cards. 1,820 x 13 at the standard size -- **0.19 MB against the 76 GB folding
    it into the cells would cost**, for the same answer.
    """
    rules = showkernel.rules_of(size)
    _, ways = showkernel.scratch_of(size)
    out = np.zeros((len(holdings_of(size, 0)), size.ranks), dtype=np.int64)
    for at, hand in enumerate(holdings_of(size, 0)):
        for starter in range(size.ranks):
            counts = np.zeros(size.ranks, dtype=np.int64)
            for rank in hand:
                counts[rank] += 1
            counts[starter] += 1
            out[at, starter] = showkernel.ranked(counts, rules, ways)
    return out


def suited(cards, starter, size: Size) -> int:
    """
    The suit half of a show: the flush and his nobs, for one concrete holding (§3.3).

    **Not tabulated by rank class on purpose.** A rank multiset does not say whether a holding is a
    flush, and the two differ by four points -- §6.3's measured +4.11, and version_4's mistake. So
    this is asked of whoever holds the cards rather than averaged into a cell.
    """
    got = np.asarray(cards, dtype=np.int64)
    return int(showkernel.suited(got, got.shape[0], starter, showkernel.rules_of(size), False))


def of_cell(pone_keep, dealer_keep, size: Size, tail=None, node=None,
            carried=(0, 0), order=None) -> Boundary:
    """
    The board-free outcome of one leaf cell: **the play, and nothing after it**.

    Args:
        pone_keep, dealer_keep: the cards each seat kept, for the continuation to play out.
        tail: a `tail.Tail` for the plies past the window, or `None` to stop at the window.
        node: the window node this cell sits at, for the continuation to resume from.
        carried: `(pone, dealer)` awarded inside the window, from `window.awards`.
        order: the window's ladder, likewise. `None` means nothing has been scored.

    No starter is enumerated here and no show is added. Those belong to `shows` and `suited`,
    applied per starter at use time -- the factorisation that takes a cell from 1.25 kB to about a
    hundred bytes, exactly because the play never reads the starter.
    """
    # `leafkernel.reach`, not `ladder_for`: the latter allocates the 246-int64 array it is sizing,
    # and this only wants the size. Two kilobytes a cell is 7% of one at the sweep's scale.
    width = leafkernel.reach(size) + 1
    base = np.zeros(width, dtype=np.int64) if order is None else np.asarray(order)[:width]
    if tail is None:
        return compress(np.array([int(carried[0])]), np.array([int(carried[1])]),
                        base[None, :], np.array([1.0]))

    play = tail.resume(pone_keep, dealer_keep, node)
    pone, dealer, ladder, weight = tail.outcomes(play, carried=carried, order=base)
    return compress(pone, dealer, ladder, weight)


#: How the tail's frozen model is trained: `(episodes, temperature, seed)`.
#:
#: **A constant and part of the digest, not a default each worker picks.** Every shard has to be
#: built against the *same* continuation -- a boundary half-built against one policy and half
#: against another is a blend of two games, and being a plausible number rather than a crash,
#: nothing downstream would report it. §6.7's renumbered-tree failure in another costume. So this
#: travels into `keyed_to`, and a shard written under different training reads as not-done.
TAIL = (40_000, 1.0, 1)

#: a spec whose first element is this names an enumerated tail rather than a trained one
EXACT = 'exact'


def tail_for(size: Size, spec: tuple = TAIL):
    """
    The frozen continuation a spec describes, trained and ready.

    `spec` is `(episodes, temperature, seed)` and may carry a fourth element, the table capacity --
    which belongs in the spec rather than beside it, because the capacity changes *what is learned*
    once the budget passes the load ceiling and so has to travel into `keyed_to` with everything
    else. A three-element spec takes `Tabular`'s own default, which is what every artifact built
    before the fourth element existed was keyed against.
    """
    from version_5.src.model.tabular import Tabular

    if spec and spec[0] == EXACT:
        # a tail computed by enumeration (§9.15) rather than trained: `spec[1]` names the file,
        # and it travels in the digest like every other way a continuation can be made
        import numpy as np

        where = artifact.RESOURCES / f'model/exacttail-{spec[1]}.npz'
        saved = np.load(where)
        got = Tabular(size, capacity=saved['keys'].shape[0])
        got.keys[:] = saved['keys']
        got.stamps[:] = saved['stamps']
        got.value[:] = saved['value']
        got.generation = int(saved['stamps'].max())
        got.live = int((got.stamps == got.generation).sum())
        # **`visits` is the sampled trainer's counter and nothing serving reads it.** At the
        # capacity an enumerated tail needs it is half a gigabyte a worker, and the solve holds
        # one of these per worker -- which is how eight of them reached the swap ceiling.
        got.visits = np.zeros((1, size.kept), dtype=np.int32)
        return got
    got = Tabular(size) if len(spec) < 4 else Tabular(size, capacity=int(spec[3]))
    got.train(int(spec[0]), temperature=float(spec[1]), seed=int(spec[2]))
    return got

#: Cells a shard carries. **This is what a kill costs**, and nothing else follows from it.
#:
#: Measured at 15.4 us a cell, so a shard is about 16 s of work and about 40 MB on disk, and the
#: standard size is 190 of them. Finer would put 25,314 files in one directory for no gain -- the
#: unit is already small against a run measured in minutes; coarser starts to make a kill expensive.
PER_SHARD = 1 << 20

#: What a shard must carry to be resumable (§6.7's shelf-without-values, per unit).
PROVIDES = ('unit', 'begin', 'cell', 'pone', 'dealer', 'ladder', 'weight')

GENERATOR = 'model.boundary.build'

#: Points and ladder entries are stored narrow. A total is bounded by `jit.leaf.reach` -- 245 at the
#: standard size -- so 16 bits is ample and halves the two largest arrays. `weight` stays at 64 bits
#: because `Boundary` checks it sums to one within 1e-9, which float32 cannot honour.
OUT = np.int16


@dataclass(frozen=True, slots=True)
class Unit:
    """
    One distinct continuation, and the leaves that share it.

    **The dedup is free and worth 1.54x.** Two leaves reached by different routes with the same
    series, count, turn and last have the same continuation, because those four are all
    `tail.resume` reads; and they are the same *cell* when their awards agree too, which at the
    standard size is 99.6% of the time (25,212 play positions become 25,314 units). That takes the
    sweep from 306,954,193 cells to 199,025,554 with no change to any answer.

    The awards are in the key rather than composed afterwards because `of_cell` folds them into the
    outcome, and a unit whose stored cells are exactly what `of_cell` returns needs no fixup at read
    time. The 102 extra units are what that costs.

    **This is deliberately shaped like the `window.Node` fields `tail.resume` reads**, so it can be
    passed as `node=` directly. Handing `resume` a whole node here would mean carrying 38,485 of
    them through a pickle to say four numbers.
    """

    series: tuple[int, ...]
    count: int
    turn: int
    last: int
    carried: tuple[int, int]
    order: tuple[int, ...]
    #: how many cards each seat has laid, which is what says which holding list each axis runs over
    laid: tuple[int, int]
    shape: tuple[int, int]
    #: node indices in `window.build`'s numbering that this unit serves
    leaves: tuple[int, ...]

    @property
    def cells(self) -> int:
        return int(self.shape[0] * self.shape[1])


def units(size: Size, plies: int = window.PLIES) -> list[Unit]:
    """
    Every distinct leaf cell-block of the window, in a fixed order.

    Fixed because a shard is named by its position in this list, so a resumed run must enumerate
    them identically or it would restore another range's cells under this range's name. The order
    is by first leaf index, which `window.build` fixes.

    **The grouping itself is `window.leaf_units`**, because it is a fact about the window rather
    than about storage, and `head` needs the same one to value a unit's leaves together. What is
    added here is the shapes, which is what a shard needs and the window does not.
    """
    nodes, root = window.build(size, plies)
    return [Unit(*key, laid=(len(nodes[ats[0]].laid[0]), len(nodes[ats[0]].laid[1])),
                 shape=nodes[ats[0]].shape, leaves=tuple(ats))
            for key, ats in window.leaf_units(nodes, root, size)]


def shards(over: list[Unit], per_shard: int = PER_SHARD) -> list[tuple[int, int]]:
    """Contiguous runs of units of about `per_shard` cells each, as `(first, stop)` index pairs."""
    out, first, held = [], 0, 0
    for at, unit in enumerate(over):
        held += unit.cells
        if held >= per_shard:
            out.append((first, at + 1))
            first, held = at + 1, 0
    if first < len(over):
        out.append((first, len(over)))
    return out


def key_of(span: tuple[int, int]) -> str:
    """A shard's checkpoint key. Zero-padded so a directory listing sorts in build order."""
    return f'shard{span[0]:06d}_{span[1]:06d}'


def digest_of(size: Size, plies: int = window.PLIES, spec: tuple = TAIL) -> str:
    """
    What a shard is keyed against: the size, the window, and the continuation that valued it --
    which is both how the tail was *trained* (`spec`) and how it *decides* (`tabular.POLICY`).

    All three change the numbers and none of them change the shape, which is exactly the case
    §6.7 wants refused at the load rather than discovered downstream.
    """
    from version_5.src.model.tabular import POLICY

    return artifact.digest_of(size, plies, spec, POLICY, PER_HEELS, OUT().dtype.str)


class _Pile:
    """
    Append-only flat buffers for one shard's outcomes, doubled rather than grown per cell.

    The ladder is **ragged**: outcome `i` keeps `pone[i] + 1` entries, which is all of it that is
    ever read, and storing the rectangle `compress` hands back instead would pad every short line
    out to the longest in its cell.
    """

    __slots__ = ('pone', 'dealer', 'weight', 'ladder', 'n', 'wide')

    def __init__(self, room: int = 1 << 16):
        self.pone = np.zeros(room, dtype=OUT)
        self.dealer = np.zeros(room, dtype=OUT)
        self.weight = np.zeros(room, dtype=np.float64)
        self.ladder = np.zeros(room * 8, dtype=OUT)
        self.n = 0
        self.wide = 0

    def _grow(self, more: int, span: int) -> None:
        if self.n + more > self.pone.shape[0]:
            room = max(self.pone.shape[0] * 2, self.n + more)
            for name in ('pone', 'dealer', 'weight'):
                held = getattr(self, name)
                bigger = np.zeros(room, dtype=held.dtype)
                bigger[:self.n] = held[:self.n]
                setattr(self, name, bigger)
        if self.wide + span > self.ladder.shape[0]:
            room = max(self.ladder.shape[0] * 2, self.wide + span)
            bigger = np.zeros(room, dtype=OUT)
            bigger[:self.wide] = self.ladder[:self.wide]
            self.ladder = bigger

    def add(self, one: Boundary) -> None:
        n = one.outcomes
        span = int(one.pone.sum()) + n
        self._grow(n, span)
        at = self.n
        self.pone[at:at + n] = one.pone
        self.dealer[at:at + n] = one.dealer
        self.weight[at:at + n] = one.weight
        for i in range(n):
            reach = int(one.pone[i]) + 1
            self.ladder[self.wide:self.wide + reach] = one.ladder[i, :reach]
            self.wide += reach
        self.n += n




def pack(over: list[Unit], tail, size: Size, first: int = 0) -> dict:
    """
    Build a run of units and flatten them into one shard's arrays.

    Cells run unit-major, then row-major over `(pone holding, dealer holding)` -- the order
    `head.Head` indexes a leaf's matrix in, so a reader needs no permutation. `begin[u]` is where
    unit `u` starts on that axis and `cell[c]` where cell `c`'s outcomes start.

    **Every keep pair here is a legal deal, and that is checked rather than assumed.** At four
    plies a leaf has exactly `kept` cards left between the two hands, so no rank can appear more
    than `suits` times. Raise the ply count and that stops holding, and `tail.cards_for` would
    quietly hand out a card belonging to the next rank rather than refusing -- so the guard is here
    and not in a comment.
    """
    pile = _Pile()
    begin = np.zeros(len(over) + 1, dtype=np.int64)
    cell = [0]
    width = leafkernel.reach(size) + 1

    for at, unit in enumerate(over):
        rows = holdings_of(size, unit.laid[0])
        cols = holdings_of(size, unit.laid[1])
        # converted once a unit rather than once a cell: `of_cell` calls `np.asarray` on this, and
        # over ~8,000 cells a per-cell conversion of 245 ints is most of the unit
        order = np.asarray(unit.order, dtype=np.int64)[:width]
        begin[at + 1] = begin[at] + len(rows) * len(cols)

        for mine in rows:
            held = [0] * size.ranks
            for rank in mine:
                held[rank] += 1
            for theirs in cols:
                for rank in theirs:
                    held[rank] += 1
                    if held[rank] > size.suits:
                        raise ValueError(
                            f'{mine} against {theirs} needs {held[rank]} cards of rank {rank} and '
                            f'a deck holds {size.suits} -- at more than {window.PLIES} plies the '
                            f'keep pairs are no longer all dealable and this sweep needs a mask')
                pone_keep, dealer_keep = tailmod.cards_for(mine, theirs, size)
                one = of_cell(pone_keep, dealer_keep, size, tail=tail, node=unit,
                              carried=unit.carried, order=order)
                pile.add(one)
                cell.append(pile.n)
                for rank in theirs:
                    held[rank] -= 1

    return {
        'unit': np.arange(first, first + len(over), dtype=np.int64),
        'begin': begin,
        'cell': np.asarray(cell, dtype=np.int64),
        'pone': pile.pone[:pile.n].copy(),
        'dealer': pile.dealer[:pile.n].copy(),
        'ladder': pile.ladder[:pile.wide].copy(),
        'weight': pile.weight[:pile.n].copy(),
    }


class Shard:
    """
    One written shard, read back. `at(i)` rebuilds cell `i` as a `Boundary`.

    The ragged ladder's offsets are **recomputed on open rather than stored**: a cumulative sum over
    1.5 million outcomes costs about 5 ms, against 0.8 GB across the whole sweep to keep them.
    """

    __slots__ = ('unit', 'begin', 'cell', 'pone', 'dealer', 'ladder', 'weight', '_wide')

    def __init__(self, arrays):
        for name in PROVIDES:
            setattr(self, name, arrays[name])
        self._wide = np.zeros(self.pone.shape[0] + 1, dtype=np.int64)
        np.cumsum(self.pone.astype(np.int64) + 1, out=self._wide[1:])

    @property
    def cells(self) -> int:
        return int(self.cell.shape[0] - 1)

    @property
    def nbytes(self) -> int:
        return int(sum(getattr(self, name).nbytes for name in PROVIDES))

    def at(self, index: int) -> Boundary:
        """Cell `index` within this shard, re-widened into the rectangle `Boundary` wants."""
        head, stop = int(self.cell[index]), int(self.cell[index + 1])
        pone = self.pone[head:stop].astype(np.int64)
        width = int(pone.max()) + 1
        ladder = np.zeros((stop - head, width), dtype=np.int64)
        for i in range(stop - head):
            reach = int(pone[i]) + 1
            ladder[i, :reach] = self.ladder[self._wide[head + i]:self._wide[head + i] + reach]
        return Boundary(pone, self.dealer[head:stop].astype(np.int64), ladder,
                        self.weight[head:stop])

    def of_unit(self, unit: int) -> tuple[int, int]:
        """The `(first, stop)` cell range of one unit, by its global index."""
        at = int(np.searchsorted(self.unit, unit))
        if at >= self.unit.shape[0] or int(self.unit[at]) != unit:
            raise KeyError(f'unit {unit} is not in this shard ({self.unit[0]}..{self.unit[-1]})')
        return int(self.begin[at]), int(self.begin[at + 1])

    def __repr__(self) -> str:
        return (f'<shard of {len(self.unit)} unit(s), {self.cells:,} cells, '
                f'{self.nbytes / 1e6:.1f} MB>')


#: Per-worker state, built once by `_prepare` rather than once a shard. Training the tail costs
#: about 0.4 s and enumerating the units about 1 s; a pool that redid both per shard would spend
#: more on setup than on the ~190 shards themselves.
_WORKER: dict = {}


def _prepare(size, plies, spec, root, keyed_to) -> None:
    # **Through `tail_for`, not by training inline.** Doing it here missed `spec`'s fourth
    # element, the table capacity -- so a boundary was built against a tail of one size while the
    # served model used another, which is §5.5's drift with nothing to report it.
    _WORKER['size'] = size
    _WORKER['tail'] = tailmod.Tail(tail_for(size, spec))
    _WORKER['units'] = units(size, plies)
    _WORKER['board'] = checkpoint.Checkpoint(root, keyed_to=keyed_to, generator=GENERATOR,
                                             requires=PROVIDES)


def _shard(span: tuple[int, int]) -> int:
    """
    Build one shard, write it, and return **only the cell count**.

    The return value is the whole point of the shape. Handing the cells back through the pool
    instead measured 0.3 s of arithmetic against 2.2 s of pickle at 14 workers, and at the full
    24 GB that return path costs about thirteen minutes -- twice the build. So a worker writes its
    own file and the parent learns a number.

    A shard already on disk returns 0 without rebuilding, which is what makes a resumed run the
    same loop as a fresh one (§6.7).
    """
    board = _WORKER['board']
    key = key_of(span)
    if board.done(key):
        return 0
    over = _WORKER['units'][span[0]:span[1]]
    arrays = pack(over, _WORKER['tail'], _WORKER['size'], first=span[0])
    board.record(key, arrays, seed=TAIL[2], extra={'first': span[0], 'stop': span[1]})
    return int(arrays['cell'].shape[0] - 1)


@dataclass(frozen=True, slots=True)
class Sweep:
    """What a build did, as opposed to what it produced -- which is on disk."""

    root: pathlib.Path
    keyed_to: str
    units: int
    shards: int
    resumed: int
    cells: int
    seconds: float

    @property
    def nbytes(self) -> int:
        return sum(path.stat().st_size for path in self.root.glob('shard*.npz'))

    def __repr__(self) -> str:
        rate = self.seconds / self.cells * 1e6 if self.cells else 0.0
        return (f'<sweep of {self.cells:,} cells over {self.shards} shard(s), '
                f'{self.resumed} resumed, {self.seconds:.1f} s ({rate:.1f} us a cell), '
                f'{self.nbytes / 1e9:.2f} GB in {self.root}>')


def build(size: Size, root, *, workers: int | None = None, plies: int = window.PLIES,
          spec: tuple = TAIL, per_shard: int = PER_SHARD, limit: int | None = None) -> Sweep:
    """
    The whole boundary, built into `root` one shard at a time (§6.7, §6.8).

    Args:
        root: a directory of shards. Resumed from if it already holds some.
        workers: processes, or `None` for this one. Measured at 8.5x on 8 and 10.3x on 14 of 14
            physical cores. **Eight is most of what fourteen buys**: per-cell cost is flat at
            15.4 us through 8 and jumps to 22.1 at 14, which is memory bandwidth on the tail's
            201 MB table rather than coordination, and turns a 6.4-minute sweep into a 5.2-minute
            one. `store.parallel` decides whether a pool may be started at all.
        limit: stop after this many shards. For a partial run that is resumed later, and for tests.

    **Memory does not bind this one, which is worth stating because it binds its neighbours.** A
    worker holds the tail's table read-only at 201 MB plus about 1 MB of buffers and one shard in
    flight; peak RSS measures 0.51-0.61 GB flat in the worker count, 6.74 GB across all fourteen
    against §6.8's 36 GB. The CFR solver cannot do this because each of its workers needs its own
    *mutable* accumulator; here nothing is written back, so the footprint does not grow with the
    pool. The whole sweep is 199,846,556 cells in 190 shards, about 38 bytes a cell and 7.6 GB.
    """
    root = pathlib.Path(root)
    keyed_to = digest_of(size, plies, spec)
    over = units(size, plies)
    spans = shards(over, per_shard)
    if limit is not None:
        spans = spans[:limit]

    board = checkpoint.Checkpoint(root, keyed_to=keyed_to, generator=GENERATOR, requires=PROVIDES)
    resumed = sum(1 for span in spans if board.done(key_of(span)))

    began = time.perf_counter()
    # a pool inside a pool: `store.parallel` owns which signal detects it, and why the one this
    # used to test made every `workers=N` call silently serial
    workers = parallel.allowed(workers)
    if workers == 1:
        _prepare(size, plies, spec, root, keyed_to)
        got = [_shard(span) for span in spans]
    else:
        with mp.get_context().Pool(workers, initializer=_prepare,
                                   initargs=(size, plies, spec, root, keyed_to)) as pool:
            got = pool.map(_shard, spans)

    return Sweep(root=root, keyed_to=keyed_to, units=len(over), shards=len(spans),
                 resumed=resumed, cells=int(sum(got)), seconds=time.perf_counter() - began)


def read(root, key: str, size: Size, plies: int = window.PLIES, spec: tuple = TAIL) -> Shard:
    """One shard back off disk, refused if it was built against anything else (§6.7)."""
    board = checkpoint.Checkpoint(root, keyed_to=digest_of(size, plies, spec),
                                  generator=GENERATOR, requires=PROVIDES)
    return Shard(board.restore(key).arrays)


def packed_from(shard: Shard, first: int, stop: int, rows: int, cols: int) -> Packed:
    """
    One unit's stored cells as a `Packed`, without rebuilding a `Boundary` for any of them.

    `first` and `stop` are the unit's cell range, from `Shard.of_unit`. The store already runs
    cells unit-major then row-major, which is the order a block wants, so this is a re-widening of
    the ragged ladders and a change of integer width -- no permutation and no per-cell object.

    `Shard.at` answers the same question one cell at a time and stays, because a caller checking a
    single cell should not have to think about offsets. This is the bulk form: the sweep asks for
    whole units, and at four plies a unit is about 8,000 cells.
    """
    head, tail = int(shard.cell[first]), int(shard.cell[stop])
    pone = shard.pone[head:tail].astype(np.int64)
    width = int(pone.max()) + 1 if pone.shape[0] else 1

    # the flat ladder offsets, rebased so the slice can be passed without copying the whole store
    base = shard._wide[head:tail] - shard._wide[head]
    ladder = leafkernel.widen(shard.ladder[shard._wide[head]:shard._wide[tail]].astype(np.int64),
                              base, pone, np.zeros((pone.shape[0], width), dtype=np.int64))

    edges = shard.cell[first:stop + 1] - head
    return Packed(edges[:-1].reshape(rows, cols), np.diff(edges).reshape(rows, cols),
                  pone, shard.dealer[head:tail].astype(np.int64), ladder,
                  shard.weight[head:tail])


class Cells:
    """
    The stored boundary, read back as leaf blocks: `block(node) -> Packed`.

    **This is the point of the boundary being board-free.** A cell is the play's outcome from a
    leaf, which no board and no lattice enters; `build` computes all of them once and shards them,
    and without this every board's head recomputed the lot -- 0.71 h at the standard size, at each
    of 14,641 boards (§6.8).

    **One shard is resident at a time**, which is enough because the caller walks units in order:
    `window.leaf_units` and `units` enumerate identically, and `shards` cuts that order into
    contiguous runs. A walk in node order instead would fault a shard per leaf.
    """

    __slots__ = ('size', 'plies', 'spec', 'root', 'units', 'spans', '_at', '_held', '_span')


    def __init__(self, root, size: Size, plies: int = window.PLIES, spec: tuple = TAIL,
                 per_shard: int = PER_SHARD):
        self.size = size
        self.plies = plies
        self.spec = spec
        self.root = root
        self.units = units(size, plies)
        self.spans = shards(self.units, per_shard)
        # keyed by the node's own key rather than by its index, so a caller holding nodes from
        # its own `window.build` is answered without the two enumerations having to be the
        # same object -- they are equal, and equal is what this needs to rely on
        nodes, _ = window.build(size, plies)
        self._at = {nodes[leaf].key(): u
                    for u, unit in enumerate(self.units) for leaf in unit.leaves}
        self._held = None
        self._span = None

    def _shard_for(self, unit: int) -> Shard:
        """The shard holding this unit, loading it only when the walk has left the last one."""
        for at, span in enumerate(self.spans):
            if span[0] <= unit < span[1]:
                if self._span != at:
                    self._held = read(self.root, key_of(span), self.size, self.plies, self.spec)
                    self._span = at
                return self._held
        raise KeyError(f'unit {unit} is in none of the {len(self.spans)} shard spans')

    def block(self, node) -> Packed:
        """The `Packed` for the leaf `node`, which must be one this window enumerates."""
        at = self._at.get(node.key())
        if at is None:
            raise KeyError(f'{node.key()} is not a leaf of this window')
        held = self._shard_for(at)
        first, stop = held.of_unit(at)
        unit = self.units[at]
        return packed_from(held, first, stop, unit.shape[0], unit.shape[1])

    def __repr__(self) -> str:
        return (f'<cells over {len(self.units):,} units in {len(self.spans)} shard(s), '
                f'{"none" if self._held is None else repr(self._held)} resident>')
