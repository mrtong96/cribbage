"""
The 4-ply head solved against win probability (DESIGN.md §18.6 W5).

§18.5 solves the opening for the pegging **differential**. This solves it for `W` at one
hand-boundary score, which is the objective §1 is about and the one §8.1.4 showed the discard
already collects half of. Three pieces already exist and this assembles them:

* **the point pair** (W3). A leaf needs both seats' points, not their difference, because crossing
  121 depends on both absolute scores. `tail.split` gives the tail's pair and `warm.accumulated`
  gives the head's, exactly — a head node's key determines the running score, measured as zero nodes
  reachable at two accumulations;
* **the hand boundary** (W4). `win_values.boundary` is `G[a, b]`, the hero's win probability having
  banked `(a, b)` when the play ends. Everything after the play is the same for every leaf of one
  hand, so it is one table per score and a leaf becomes an index;
* **the tree and the solver**, unchanged. `W` is zero-sum (`W_pone + W_dealer = 1`), so the pone
  maximises it and the dealer minimises it — the same sign convention `head_kernel` already has for
  a differential to the pone.

**The tree stops adding points.** Under a differential each action carries its own points and they
sum along the path; here the leaf already accounts for every point taken to reach it, so `pts` and
`award` are zeroed. Leaving them would count the play twice.

**His heels is awarded before the play, because that is where the rules put it.** `grid` can fold it
into the boundary — it is independent of the play, so pulling it back along the dealer's axis is
exact for the *value* — but that is wrong about the *order*: heels lands first, so a dealer it
carries over has already won and the play never happens. At `(120, 120)` the dealer needs one point,
so folding it read `W` as 0.4109 where the engine plays 0.3871.

So **`heels=False` everywhere**, and `evaluate` mixes the two boards at the end: the hand *with*
heels is the hand at `(pone, dealer + 2)`. The solve, the crib basis and the reported value all
price the same no-heels boundary, which is what stops the discard being ranked under a bias the
value no longer carries.

**One strategy serves both boards, and that is measured rather than assumed.** The starter is public
before any card is laid, so in principle each board deserves its own solve. Solving both and mixing
differs from solving one and evaluating it on both by **0.0002** at `(110, 110)` and by nothing at
all at `(120, 120)`, where `dealer + 2` is already past the target — against a doubled solve cost and
an oracle band of 0.004. One solve.
"""
from __future__ import annotations

import numpy as np

from version_4.src.discard.win_values import _before_one, boundary
from version_4.src.lattice.state import SEAT_SLOTS
from version_4.src.pegging import head, tail
from version_4.src.rules.hand import TARGET
from version_4.src.rules.seats import Seat
from version_4.src.score_histogram.by_keep import (PHASE_FOE_SHOW, PHASE_HEELS,
                                                    PHASE_OWN_SHOW)

#: the hand's pone is the hero throughout: `W` is quoted from its side, and it deals the next hand,
#: which is the slot `win` is read in
PONE_SLOT = SEAT_SLOTS.index(Seat.PONE)

#: scores where folding heels into the boundary is not exact — see the module note
HEELS_ORDERING = 2


def grid(win, phase, crib, pone: int, dealer: int, heels: bool = True) -> np.ndarray:
    """
    `G[a, b]` — `W` to the pone, having banked `(a, b)` in the play at score `(pone, dealer)`.

    `phase` and `crib` are `by_keep`'s sampled distributions for the two shows and the crib. They
    are the accuracy floor of this whole construction and they are inherited from `win_values`
    rather than introduced here (§18.6).
    """
    table = boundary(phase, crib, TARGET - pone, TARGET - dealer, False, win, pone, dealer,
                     PONE_SLOT)
    if heels:
        # two to the dealer, who is not the hero here, so it comes off the villain's axis
        table = _before_one(table, phase[PHASE_HEELS], False, table.shape[0], table.shape[1])
    return table


#: the show distributions enumerated exactly per `(keep class, flush)`, and the flush rate the
#: served discard actually plays. `by_keep`'s shows are conditioned on the rank multiset alone and
#: measured they are the **uniform-suit** conditional -- 1.56% flushes against the 7.0% a discard
#: that values flushes really keeps (§18.6).
SHOWS = 'version_4/resources/models/shows_by_flush.npz'


def marginal_phases(table, keeps, shows: str = SHOWS) -> tuple[np.ndarray, np.ndarray]:
    """
    `(phase, crib)` for the boundary: the two shows, his heels and the crib.

    Two things here are not what an average over `by_keep` gives, and both were measured against the
    engine rather than reasoned about.

    **The shows are conditioned on the flush.** A keep *class* is a rank multiset, so it averages
    over suit assignments — and a discard does not choose them uniformly. `SolvedDiscards` values a
    flush, so it keeps four of a suit **7.0%** of the time against the 1.56% a uniform assignment
    gives, and a flush is worth 4.17 points. `by_keep`'s stored shows are the uniform conditional,
    confirmed to three decimals against an exact enumeration, so they read the pone's show as 7.815
    where the engine plays 8.143. Mixing the exact per-flush distributions at the played rate reads
    8.079, and moves `W(110, 110)` from 0.4162 to 0.4457 against the engine's 0.4529 ± 0.0040.

    **And they are per seat, not averaged across seats.** `OWN_SHOW` is the hero's and the hero here
    is always the pone, so averaging it with the dealer's throws away a real 0.15-point difference
    between two seats that keep different cards.

    Everything else still comes off `by_keep`, weighted by **how often a keep is dealt** and never by
    how often it was sampled: `seen` runs from 64 to 19,357 because the sampler stratifies for
    coverage (§10.3), and using it as a population weight read the pone's show as 4.77.
    """
    weight = np.asarray(keeps, dtype=np.float64)
    weight = weight / np.maximum(weight.sum(axis=0, keepdims=True), 1e-12)
    phase = np.einsum('ks,kspq->pq', weight, table.phases()) / weight.shape[1]
    phase /= np.maximum(phase.sum(axis=1, keepdims=True), 1e-12)

    with np.load(shows) as data:
        split, rate, mass = data['shows'], data['rate'], data['mass']
    share = mass / np.maximum(mass.sum(axis=0, keepdims=True), 1e-300)
    for slot, row in ((0, PHASE_OWN_SHOW), (1, PHASE_FOE_SHOW)):
        mixed = ((1.0 - rate[:, slot])[:, None] * split[:, 0]
                 + rate[:, slot][:, None] * split[:, 1])
        got = share[:, slot] @ mixed
        phase[row] = got / np.maximum(got.sum(), 1e-300)

    _mine, _theirs, crib = table.distribution()
    thrown = np.asarray(table.thrown, dtype=np.float64)
    share = thrown / np.maximum(thrown.sum(axis=0, keepdims=True), 1e-12)
    marginal = np.einsum('ts,tsq->q', share, crib) / share.shape[1]
    return phase, marginal / np.maximum(marginal.sum(), 1e-12)


def pairs(nodes, accum: np.ndarray, blocks: dict, totals: dict) -> dict:
    """
    `{leaf node -> (a, b)}` as integer indices into `grid`, from the exact pair rather than a split.

    `warm.pairs` splits the tail's differential by sign because W1 and W2 ran before the companion
    table existed. This is the same map with the real second array behind it, so the only rounding
    left is the one the grid forces: it is indexed by whole points, and 4.39% of tail cells carry a
    fractional expectation because the frozen policy ties there (§18.6 W3).

    **Kept exact, as floats.** A tail expectation is fractional wherever the frozen policy ties, and
    that is real information — rounding it here would bake an approximation into the map that every
    caller then inherits. `revalue` rounds instead, because a *table* is what needs whole points;
    the approximation belongs at the index, where it is one line and visible.
    """
    out = {}
    for index, node in enumerate(nodes):
        if node.leaf is None:
            continue
        rows, cols = node.shape
        differential = blocks.get(node.leaf)
        total = totals.get(node.leaf)
        if differential is None or total is None:
            a = np.full((rows, cols), float(accum[index, 0]), np.float32)
            b = np.full((rows, cols), float(accum[index, 1]), np.float32)
        else:
            pone, dealer = tail.split(np.asarray(differential)[:rows, :cols],
                                      np.asarray(total)[:rows, :cols])
            # `float32`: a hand awards tens of points, not billions, and this map is two arrays
            # over 307 million leaf cells -- 2.5 GB a worker at double precision
            a = (accum[index, 0] + pone).astype(np.float32)
            b = (accum[index, 1] + dealer).astype(np.float32)
        out[index] = (a, b)
    return out


def revalue(flat, leaf_pairs: dict, value_of) -> None:
    """
    Point every leaf at one score's value, and stop the tree adding points on the way.

    Args:
        value_of: the `G` table from `grid`, or any callable `(a, b) -> array` of the same shape.
            A table is the production path and is indexed by whole points, so the pair is rounded
            here — **the one place this construction rounds**. A callable takes the pair as it is,
            which is what lets an affine objective be checked against the EV solve with no tolerance
            at all.

    **A pair past the grid is a game already over, not an edge to clamp to.** `boundary` runs only
    as far as each seat still *needs*, so banking that much during the play is a win outright — and
    clamping to the last row values it as though the play had scored one point fewer than enough.
    Near the target that is not a corner case: at `(120, 120)` the grid is a single cell, so every
    leaf would read the same number and the solve would be vacuous. Both crossing resolves to the
    pone, matching `boundary`'s own convention, because a point pair does not record which landed
    first.
    """
    if callable(value_of):
        lookup = value_of
    else:
        table = np.asarray(value_of)
        wants = table.shape

        def lookup(a, b):
            mine = np.rint(a).astype(np.int64)
            theirs = np.rint(b).astype(np.int64)
            got = table[np.clip(mine, 0, wants[0] - 1), np.clip(theirs, 0, wants[1] - 1)]
            got = np.where(mine >= wants[0], 1.0, got)
            return np.where((mine < wants[0]) & (theirs >= wants[1]), 0.0, got)

    for index, (a, b) in leaf_pairs.items():
        lo, hi = flat.voff[index], flat.voff[index + 1]
        flat.value[lo:hi] = lookup(a, b).ravel()
    flat.pts[:] = 0.0
    flat.award[:] = 0.0


def absorb(flat, nodes, accum: np.ndarray, pone: int, dealer: int, target: int = TARGET) -> int:
    """
    Cut the tree wherever the play has already won it, and say for whom. Returns how many nodes.

    **A point pair does not record which point landed first, and near the target that is the whole
    question.** `revalue` has to guess when both seats' totals cross, and it guesses the pone. That
    is harmless when a seat needs eleven points and both crossing is rare; at `(120, 120)` each
    needs one, **71.9% of the leaf mass has both crossing**, and the guess decides three-quarters of
    the board. Measured, it read `W` as 0.776 where the induced surface says 0.387.

    The head does not have to guess. `warm.accumulated` is the running score at every node and the
    tree's nodes *are* the play order, so the first node at which either total crosses is where the
    hand ended — and at that node exactly one seat can have crossed, because a lay awards to one
    seat only. Marking it terminal is exact, and its descendants then take no reach at all.

    What is left ambiguous is the **tail's** contribution, which arrives as a pair with no order.
    That is a smaller residue: it only matters for a board still undecided after four plies.
    """
    wants = (target - pone, target - dealer)
    cut = 0
    for index, node in enumerate(nodes):
        if flat.leafy[index]:
            continue
        if accum[index, 0] >= wants[0]:
            value = 1.0
        elif accum[index, 1] >= wants[1]:
            value = 0.0
        else:
            continue
        flat.leafy[index] = True
        flat.value[flat.voff[index]:flat.voff[index + 1]] = value
        cut += 1
    return cut


def total_leaves(nodes, layout, totals, verbose: bool = False) -> dict:
    """
    `head.leaves` for the companion table: one dense block per distinct leaf position.

    **Call it after `head.leaves`**, which rewrites `node.leaf` from a position key to the row it
    lives at. Reading that row is what keys the two tables to each other, so the pair a leaf
    reconstructs is the pair that position actually leaves.
    """
    blocks: dict = {}
    for node in nodes:
        row = node.leaf
        if row is None or row < 0 or row in blocks:
            continue
        lo, hi = layout.offsets[row], layout.offsets[row + 1]
        # `float32` is exact for eighths, which is all the packed table can hold
        dense = np.zeros(layout.values[row].shape(), dtype=np.float32)
        dense[layout.mask(row)] = tail.expand(totals[lo:hi])
        blocks[row] = dense[:node.shape[0], :node.shape[1]]
    if verbose:
        held = sum(block.nbytes for block in blocks.values())
        print(f'{len(blocks):,} total blocks, {held / 1e9:.2f} GB', flush=True)
    return blocks


def per_keep(flat, nodes, root: int) -> np.ndarray:
    """
    `(keeps, 2)` — what the tree's current leaf values are worth to each keep, per seat.

    Read off the **root value matrix**, which is `[pone keep, dealer keep]` because a holding at
    depth zero *is* a keep. Marginalising the opponent's keep with the deal's own weights is what
    turns a matrix into a per-keep number, and it is `head.peg_ev`'s reduction in kernel form.

    **Deliberately off the value pass and not off `reach`.** Leaf mass looks like it should be the
    deal's chance times each seat's own reach, and that is what a per-seat reach factorisation
    means — but summed over the tree it comes to **1.062, not 1**, so something at depth four does
    not factorise that way. The value pass has no such question hanging over it: it reproduces
    §18.5's `-1.1732` to four decimals. See §18.6's note.
    """
    node = nodes[root]
    if node.shape[0] != node.shape[1]:
        raise ValueError(
            f'per-keep values are only defined at the root, where a holding is a keep and the '
            f'block is square; this node is {node.shape}')
    span = flat.value[flat.voff[root]:flat.voff[root + 1]].reshape(node.shape)
    chance = flat.chance[flat.coff[root]:flat.coff[root + 1]].reshape(node.shape)
    rows = chance.sum(axis=1)
    cols = chance.sum(axis=0)
    out = np.zeros((node.shape[0], 2))
    # The divisor is **selected**, not floored. `np.maximum(rows, 1e-300)` reads as safe and is not:
    # `chance` is float32 here, 1e-300 underflows to zero in it, and an undealt keep divides 0 by 0.
    # The same line in `head.matching` produced NaNs for the same reason (§18.5 V3).
    out[:, 0] = np.where(rows > 0, (span * chance).sum(axis=1) / np.where(rows > 0, rows, 1.0), 0.0)
    out[:, 1] = np.where(cols > 0, (span * chance).sum(axis=0) / np.where(cols > 0, cols, 1.0), 0.0)
    return out


def crib_curve(flat, nodes, root: int, leaf_pairs: dict, win, phase, pone: int, dealer: int,
               strategy: dict, scores: int, orders: dict = None,
               accum: np.ndarray = None) -> np.ndarray:
    """
    `(scores, keeps, 2)` — a keep's `W` for every number of points the crib might turn out to be.

    **The crib is the one term a throw changes rather than a keep**, and a discard chooses both at
    once. `boundary` is linear in the crib's distribution, so solving against a point mass at each
    possible crib score gives a basis, and any throw is then a dot product against it:

        W(keep, throw)  =  sum over c of  crib[throw][c] * curve[c, keep, seat]

    That is one tree walk per crib *score* rather than one per candidate throw — a few dozen against
    1,820 throw classes — and it is built once per board and shared by every discard decision there.

    **The basis is shorter near the target, and by a lot.** The crib lands last and on the dealer, so
    once it alone carries them over, `boundary` is zero everywhere and how much further it went
    cannot matter — every crib of `TARGET - dealer` or more is the *same* vector. At `(120, 120)`
    that is two walks rather than twenty-four. Callers fold the crib mass past the basis onto its
    last column, which is exactly that vector.
    """
    from version_4.src.pegging import head_kernel

    scores = min(scores, TARGET - dealer + 1)
    out = np.zeros((scores, len(head.PLAIN[head.HELD]), 2))
    for score in range(scores):
        point_mass = np.zeros(phase.shape[1])
        point_mass[score] = 1.0
        # `heels=False`: the same boundary the solve and `evaluate` use. Folding heels in here
        # would price the crib basis against a board whose ordering is wrong, and the discard would
        # be ranked under a bias the reported value no longer carries.
        table = grid(win, phase, point_mass, pone, dealer, heels=False)
        if orders is None:
            revalue(flat, leaf_pairs, table)
        else:
            revalue_ordered(flat, nodes, leaf_pairs, orders, accum, table, pone, dealer)
            absorb(flat, nodes, accum, pone, dealer)
        head_kernel.load(flat, strategy)
        head_kernel.run(flat)
        out[score] = per_keep(flat, nodes, root)
    return out


def linear(shape, offset: float = 0.0, slope: float = 1.0) -> np.ndarray:
    """
    A `G` that is affine in the differential, which is what pins this solve to the EV one.

    With `G[a, b] = offset + slope * (a - b)` the leaf is the total point differential and nothing
    absorbs, so the whole apparatus — the go masks, the chance gathers, the pair reconstruction and
    the new leaf read — has to reproduce §18.5's answer exactly. It checks the plumbing and **not**
    the crossing behaviour, which has no analogue in the EV solve to be checked against.
    """
    a = np.arange(shape[0])[:, None]
    b = np.arange(shape[1])[None, :]
    return offset + slope * (a - b).astype(np.float64)


def order_leaves(nodes, layout, order, verbose: bool = False) -> dict:
    """`head.leaves` for the ordering companion: one dense block of packed nibbles per position."""
    blocks: dict = {}
    for node in nodes:
        row = node.leaf
        if row is None or row < 0 or row in blocks:
            continue
        lo, hi = layout.offsets[row], layout.offsets[row + 1]
        # the artifact's own width: four nibbles, and `int64` cost 1.8 GB a worker to say so
        dense = np.zeros(layout.values[row].shape(), dtype=np.uint16)
        dense[layout.mask(row)] = np.asarray(order[lo:hi], dtype=np.uint16)
        blocks[row] = dense[:node.shape[0], :node.shape[1]]
    if verbose:
        held = sum(block.nbytes for block in blocks.values())
        print(f'{len(blocks):,} order blocks, {held / 1e9:.2f} GB', flush=True)
    return blocks


def revalue_ordered(flat, nodes, leaf_pairs: dict, orders: dict, accum: np.ndarray,
                    table: np.ndarray, pone: int, dealer: int, target: int = TARGET) -> None:
    """
    `revalue`, with **who crossed first** taken from the tail rather than guessed.

    `revalue` has to resolve a leaf where both seats' totals cross, and a point pair cannot say which
    landed first, so it hands them to the pone. At `(120, 120)` that decides 71.9% of the mass. The
    ordering table answers it: `f(r)` is what the dealer held when the pone reached `r`, so the pone
    crossed first exactly when `f(needed) < what the dealer needed`.

    The head's own crossings are gone by here -- `absorb` cut those nodes -- so what is left is the
    tail's, and the remaining need is `wants` less what the head banked. Only one nibble a node is
    read, because that need is fixed for the node.
    """
    wants = (target - pone, target - dealer)
    for index, (a, b) in leaf_pairs.items():
        need_pone = wants[0] - int(accum[index, 0])
        need_dealer = wants[1] - int(accum[index, 1])
        lo, hi = flat.voff[index], flat.voff[index + 1]
        got = table[np.clip(np.rint(a).astype(np.int64), 0, table.shape[0] - 1),
                    np.clip(np.rint(b).astype(np.int64), 0, table.shape[1] - 1)]

        took_pone = np.rint(a) >= wants[0]
        took_dealer = np.rint(b) >= wants[1]
        packed = orders.get(nodes[index].leaf)
        if packed is None or not (1 <= need_pone <= tail.REACH):
            first = np.full(a.shape, tail.NEVER, np.int64)
        else:
            first = (packed >> (4 * (need_pone - 1))) & 0xF
        # the pone got there first when the dealer still had less than it needed at that moment
        pone_first = (first != tail.NEVER) & (first < need_dealer)

        # **Only where the two agree about which line was played.** The pair is an *expectation over
        # lines* and the order comes from *one* line, so on a cell where the tail ties they describe
        # different games — the pair might say the pone took three while the line it was ordered
        # from gave the pone none. A tie is exactly what leaves a fractional expectation, so the
        # cells to distrust are the ones whose pair is not whole: 4.39% of them, and measured, using
        # the order on those made `(117, 118)` worse than the convention it replaced.
        mixed = (np.abs(a - np.rint(a)) > 1e-6) | (np.abs(b - np.rint(b)) > 1e-6)
        pone_first = np.where(mixed, True, pone_first)

        got = np.where(took_pone & ~took_dealer, 1.0, got)
        got = np.where(took_dealer & ~took_pone, 0.0, got)
        got = np.where(took_pone & took_dealer, np.where(pone_first, 1.0, 0.0), got)
        flat.value[lo:hi] = got.ravel()
    flat.pts[:] = 0.0
    flat.award[:] = 0.0


def heels_share(phase) -> float:
    """How often the starter is a jack, from the sampled tables."""
    return float(phase[PHASE_HEELS][2:].sum())


def evaluate(flat, nodes, leaf_pairs: dict, orders: dict, accum: np.ndarray, leafy,
             win, phase, crib, pone: int, dealer: int, strategy: dict,
             target: int = TARGET) -> float:
    """
    The root value with **his heels awarded before the play**, which is where the rules put it.

    `grid` folds heels into the boundary, on the argument that it is independent of the play and so
    can be pulled back through it. That is exact for the *value* and wrong about the *order*: heels
    lands first, so a dealer it carries over has already won and the play never happens. Folding it
    afterwards instead lets the pone win those hands in the play, and near the target that is most
    of them -- at `(120, 120)` the dealer needs one point, so a jack ends it outright.

    It costs one extra value pass to get right, because heels shifts the dealer's score and nothing
    else: the hand *with* heels **is** the hand at `(pone, dealer + 2)`. One solved strategy is
    valued against both boards and mixed.

    Args:
        leafy: `flat.leafy` as it was before any absorption, restored between the two boards because
            which nodes are already decided depends on what the dealer still needs.
    """
    from version_4.src.pegging import head_kernel

    share = float(phase[PHASE_HEELS][2:].sum())

    def at(board: int) -> float:
        if board >= target:
            return 0.0                       # heels alone carried the dealer over, before any play
        flat.leafy[:] = leafy
        revalue_ordered(flat, nodes, leaf_pairs, orders, accum,
                        grid(win, phase, crib, pone, board, heels=False), pone, board, target)
        absorb(flat, nodes, accum, pone, board, target)
        head_kernel.load(flat, strategy)
        return head_kernel.run(flat)

    return (1.0 - share) * at(dealer) + share * at(dealer + 2)
