"""
The board-aware objective: a hand's outcome, at a board, as a win probability (DESIGN.md §5.1, §5.6).

§5.1 makes the leaf functional `f` the one parameter that separates the two models:

```
EV model            f(points_h, points_v)  =  points_h - points_v
board-aware model   f(points_h, points_v)  =  W(s_h + points_h, s_v + points_v, other(seat))
```

and says the second is **a table lookup, not a model** -- the sweep visits boards in descending
`s_h + s_v`, so every successor is already solved (§5.7). `Lattice` is that table and `winrate` is
that `f`. Nothing else in the solver learns which objective is running.

**A point pair is not sufficient and that is the whole difficulty** (§5.6). When both seats would
cross, the winner is whoever crossed *first*, which depends on the order §5.3 fixes -- the play, then
the pone's show, then the dealer's, then the crib. Two hands with identical totals can have different
winners. So `winrate` takes the **ladder** `jit/leaf.py` compiles, not just the totals, and resolves
the crossing through `crossed_first` rather than by comparing sums. version_4 stored totals only and
§5.6 calls retrofitting the order the single most expensive thing it got wrong.

**Only the seat flips.** `S` is written from the hero's side throughout (§4.2), so after a hand the
same person is still the hero at `s_h + points_h`; what alternates is which *role* they hold. The
coordinate swap belongs to §4.3's antisymmetry -- one position seen from two sides -- and confusing a
role change with a perspective change is what §4.3 records as the source of seven version_3 bugs.
`successor` does the first and `antisymmetry` checks the second, so the two never share a line.

**Values are the pone's throughout**, matching `head.py`'s orientation: the pone maximises and the
dealer minimises one number, under either objective. Under `W` that number is the pone's probability
of winning, and the dealer's is one minus it, so the solver's sign conventions carry over untouched.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from version_5.src.jit import leaf as kernel
from version_5.src.rules.seats import SEAT_SLOTS, Seat, slot_of
from version_5.src.rules.size import Size
from version_5.src.store import artifact


@dataclass(frozen=True, slots=True)
class Lattice:
    """
    `W` over every board: `values[hero, villain, seat]`, the hero's probability of winning.

    `seat` is the **role the hero holds this hand**, which is the only thing §5.6's successor moves.
    A board where either seat has already reached the target is not a board (§3.4) and those cells
    are never read -- they are held at the decided value so that a stray read is 0 or 1 rather than
    whatever the array was allocated with.
    """

    size: Size
    values: np.ndarray

    @classmethod
    def of(cls, size: Size, values=None) -> 'Lattice':
        """An empty lattice with the decided edges already filled."""
        got = np.zeros((size.target + 1, size.target + 1, len(SEAT_SLOTS)), dtype=np.float64)
        if values is not None:
            got[:] = values
        got[size.target, :, :] = 1.0
        got[:, size.target, :] = 0.0
        got[size.target, size.target, :] = 1.0
        return cls(size, got)

    @classmethod
    def affine(cls, size: Size, slope: float = 0.002, level: float = 0.5) -> 'Lattice':
        """
        `W = level + slope * (s_h - s_v)`, which is the lattice M13 is accepted against.

        **An affine `W` has to reproduce the EV solve**, because maximising `a + b * (h - v)` with
        `b > 0` is maximising the differential -- so any solver that answers differently under it is
        reading the objective rather than the game. It is a fixture and not a model: a real `W`
        curves, and §3.5 records that the curvature is where the linearity shortcuts die.
        """
        hero, villain = np.indices((size.target + 1, size.target + 1))
        flat = np.clip(level + slope * (hero - villain), 0.0, 1.0)
        return cls.of(size, flat[:, :, None])

    def at(self, hero: int, villain: int, seat: Seat) -> float:
        """The hero's win probability at this board, holding this role."""
        return float(self.values[hero, villain, slot_of(seat)])

    def antisymmetry(self, written=None) -> float:
        """
        The worst violation of §4.3: `W(h, v, seat) + W(v, h, other(seat))` should be exactly one.

        **Over live boards only.** A board where either seat has already reached the target is not a
        board (§3.4), and the corner where *both* have is not even a position -- it holds 1 from both
        sides and so sums to 2, which is a fact about an unreachable cell rather than a broken
        lattice. Scanning it was this method's first bug.

        **And over *written* cells only, which was its second.** A partial surface is mostly zeros,
        and a pair of unwritten cells reads `0 + 0 - 1` -- so a sweep two boards in reported a
        violation of exactly 1.0 and every later one would too. `written` is a `[hero, villain]`
        boolean of which positions have been solved; without it this asks about a filled lattice and
        a partial one legitimately fails.

        **What it can and cannot catch.** §4.3 reduces 29,282 states to 14,641 solves by having one
        solve write both a cell and its mirror, so on a surface built that way this pair is `V` and
        `1 - V` and the answer is zero however wrong the solve was. It is a real check only against a
        lattice whose planes were filled *independently* -- which version_4 did and version_5
        declines, for the 2x. Kept because a caller assembling a lattice some other way (a test
        fixture, an imported surface, a partial merge) still wants to ask.
        """
        n = self.size.target
        live = self.values[:n, :n, :]
        mirror = live.transpose(1, 0, 2)[:, :, ::-1]
        got = np.abs(live + mirror - 1.0)
        if written is not None:
            # `surface.written_cells` owns which positions fill which cells; the pair this compares
            # is `live[h, v, s]` against `live[v, h, 1 - s]`, and both are written by the same solve
            from version_5.src.model.surface import written_cells

            seen = written_cells(written)[:n, :n]
            got = np.where(seen, got, 0.0)
        return float(got.max(initial=0.0))


def successor(board, pone_points: int, dealer_points: int):
    """
    Where a hand leaves the board. `board` is `(pone score, dealer score)`; the deal alternates.

    Returned as `(pone total, dealer total)` with the seats unchanged, because the caller knows the
    pone becomes the dealer -- `winrate` is the one place that flip is written, so it can only be
    got wrong once (§4.3).
    """
    return board[0] + pone_points, board[1] + dealer_points


def winrate(lattice: Lattice, board):
    """
    §5.1's `f` for the board-aware model, as a callable the solver takes without knowing what it is.

    `board` is the live score `(pone, dealer)` before the hand. The returned function takes what the
    order-aware leaf produces -- the two totals and the ladder -- and answers the **pone's** win
    probability, matching `head.py`'s orientation.

    Three cases, and only the third is a lookup: the pone crossed first, the dealer crossed first, or
    nobody crossed and the hand hands on to a successor board with the roles swapped.
    """
    size = lattice.size
    need_pone = size.target - board[0]
    need_dealer = size.target - board[1]
    if need_pone < 1 or need_dealer < 1:
        raise ValueError(f'{board} is already a won game, so there is no hand to value (§3.4)')

    def value(pone_points: int, dealer_points: int, ladder) -> float:
        first = kernel.crossed_first(pone_points, dealer_points, ladder, need_pone, need_dealer)
        if first == kernel.PONE:
            return 1.0
        if first == kernel.DEALER:
            return 0.0
        # nobody crossed, so the hand simply moves the board and the deal alternates (§5.6): the
        # pone of this hand is the dealer of the next, and the hero is still the same person
        pone, dealer = successor(board, pone_points, dealer_points)
        return lattice.at(pone, dealer, Seat.DEALER)

    return value


def differential(pone_points: int, dealer_points: int, ladder=None) -> float:
    """
    §5.1's other `f`: the pone's point differential, which reads no board and no order.

    Here rather than in `head.py` so that the two objectives sit together and a caller picks one
    rather than defaulting into whichever the solver happened to hard-code. The `ladder` argument is
    accepted and ignored, which is what makes the two interchangeable at a call site.
    """
    return float(pone_points - dealer_points)


def compose(ladder, pone: int, dealer: int, tail, out):
    """
    Join two halves of a hand's award order into one ladder.

    The window covers the first plies and the continuation covers the rest, and §5.6's question --
    who reached the target first -- spans both. The join is exact and needs no sequence: below the
    first half's pone total the answer is the first half's ladder, and above it the pone's totals are
    offset by `pone` while the dealer's are offset by `dealer`.

    `out` is the caller's buffer, sized by `jit.leaf.ladder_for`.
    """
    out[:pone + 1] = ladder[:pone + 1]
    room = min(out.shape[0] - pone - 1, tail.shape[0] - 1)
    if room > 0:
        out[pone + 1:pone + 1 + room] = dealer + tail[1:1 + room]
    return out


def _cells_for(tail, size: Size, plies=None):
    """
    `(nodes, cell)` -- the window, and a memoised board-free cell for one leaf and two holdings.

    **Memoised on `boundary.Unit`'s key, not on the node.** Two leaves reached by different routes
    with the same series, count, turn, last *and* awards have the same cell, which at the standard
    size is 38,485 leaves over 25,314 distinct questions. The keeps are part of the key because the
    cell is the play's outcome for those two holdings.

    What is deliberately *not* in the key is what each seat laid. That does not change the play from
    here, so it does not change the cell -- but it does change what each seat shows, so the closing
    reads it from the node afterwards. Folding the show into the cell would split this cache by
    `laid` and lose the dedup, which is the same factorisation `boundary.py` makes one level down.

    **The memo holds one unit at a time and is dropped when the caller moves to the next.** Every
    leaf of a unit asks the same `(mine, theirs)` grid, so a unit's worth of cells is the whole of
    what can ever be reused; retaining more is retaining cells nothing asks for again. The bound is
    what makes this cache affordable at all -- unbounded it is one entry per leaf cell, which at the
    standard size is 306,954,193 of them at about 800 bytes (§6.8).

    It follows that the reuse is only collected if the caller **visits a unit's leaves together**.
    Node order does not, so `head.Head._value_leaves` walks the units instead.
    """
    from version_5.src.model import boundary as bnd
    from version_5.src.model import window
    from version_5.src.model.tail import cards_for

    nodes, root = window.build(size, *(() if plies is None else (plies,)))
    totals, ladders = window.awards(nodes, root, size)
    at = {node.key(): i for i, node in enumerate(nodes)}
    units: dict = {}
    seen: dict = {}
    held = None

    def unit_of(node):
        """The node's half of the key, kept per node rather than rebuilt for each of its cells."""
        got = at[node.key()]
        found = units.get(got)
        if found is None:
            found = (node.series, node.count, node.turn, node.last,
                     (int(totals[got, 0]), int(totals[got, 1])), ladders[got].tobytes())
            units[got] = found
        return found

    def cell(node, mine, theirs):
        nonlocal held
        got = at[node.key()]
        unit = unit_of(node)
        if unit != held:
            seen.clear()
            held = unit
        found = seen.get((mine, theirs))
        if found is None:
            pone, dealer = cards_for(mine, theirs, size)
            found = bnd.of_cell(pone, dealer, size, tail=tail, node=node,
                                carried=(int(totals[got, 0]), int(totals[got, 1])),
                                order=ladders[got])
            seen[(mine, theirs)] = found
        return found

    return nodes, cell, unit_of


def _keeps_of(node, mine, theirs):
    """
    Each seat's whole `kept` cards as a rank multiset: what it still holds plus what it laid.

    The show reads the whole keep and a leaf's axis is the remainder, so this join is the one place
    the two meet. `window.Node.laid` is public precisely because of it.

    **The join is also what makes undealability visible**, which the remainders alone do not. At
    four plies the two seats hold `kept` cards between them, so no rank can be over-subscribed; add
    back what they laid and it can -- both seats keeping four aces wants eight. A head enumerates
    the full cross product, so those cells exist and get valued. Both leaves answer "the hand did
    not happen" rather than a number, because the alternative is worse than useless: the tail plays
    the impossible deal out, scores six aces as six-of-a-kind, and returns totals large enough to
    cross the target. That breaks the affine check, which is how it was found.

    The real fix belongs to the caller's `Head.keeps`, which should put no mass on a pair no deal
    produces. The default is uniform, so until it does, these cells carry a defined value instead of
    a wrong one.
    """
    return (tuple(sorted(tuple(mine) + tuple(node.laid[0]))),
            tuple(sorted(tuple(theirs) + tuple(node.laid[1]))))


def leaf_for(lattice: Lattice, board, tail, size: Size, plies=None, shut=None, crib=None,
             spec: tuple = None, cells=None):
    """
    §5.1's board-aware `f`, as the `leaf_value` a `Head` takes -- **the same slot the EV one uses**.

    **Complete as of this version.** It was play-only for M13's groundwork, and the note that used
    to stand here said so. All six of §5.3's events now reach the lattice: the window's awards and
    the continuation's play through `boundary.of_cell`, and heels, both shows and the crib through
    `closing.Closing`. What each one is worth, and in what order, belongs to `closing.py`.

    Two things remain approximations rather than omissions, and both are named where they are made:
    the **suit half of the show** is off unless `shut` carries a `Suits` (the head's axis is a rank
    multiset, §6.3), and the **starter** is uniform over what neither seat kept, which ignores that
    the crib is chosen rather than dealt.

    `crib` is §5.4's basis as a distribution over crib points, and defaults to none -- a leaf does
    not know the throws, so the caller supplies them or accepts a hand with no crib.

    The window's awards are folded in before the lattice is read, which is why the head must be
    built with `carries=False`: a win probability cannot have two pegs added to it afterwards.
    `window.awards` supplies them, keyed by node, and checks that a node's key fixes them at all.

    `spec` is the continuation's training spec, and giving it sets **`leaf.digest`** -- what a cache
    of these values is keyed against (§6.7). Everything the values depend on is in it: the size, the
    window's depth, the board, that spec, and the lattice itself, since the whole point of a
    board-aware leaf is that it reads `W` from there. Omitting `spec` leaves the digest `None` and a
    caller holding this leaf simply computes, because a tail that cannot say what trained it cannot
    key an artifact -- §6.7's first failure is an artifact that loads against the wrong generator.
    """
    from version_5.src.model.closing import Closing, dealable

    shut = Closing(size) if shut is None else shut
    _, cell, unit_of = _cells_for(tail, size, plies)
    #: what an undealable cell is worth: the hand did not happen, so the board did not move
    idle = winrate(lattice, board)(0, 0, np.zeros(2, dtype=np.int64))

    def leaf(node, mine, theirs) -> float:
        pone_keep, dealer_keep = _keeps_of(node, mine, theirs)
        if not dealable(size, pone_keep, dealer_keep):
            return idle
        return shut.value(cell(node, mine, theirs), lattice, board, pone_keep, dealer_keep, crib)

    leaf.block = None if (crib is not None or shut.suits is not None) else _block_for(
        shut, cell, unit_of, lattice, board, size, idle, cells)
    leaf.digest = None if spec is None else artifact.digest_of(
        'model.board.leaf_for', size, plies, tuple(board), spec, crib,
        None if shut.suits is None else shut.suits.table, lattice.values)
    return leaf


def _block_for(shut, cell, unit_of, lattice: Lattice, board, size: Size, idle: float,
               cells=None):
    """
    `block(node) -> [pone holdings, dealer holdings]`, the whole leaf in one kernel entry.

    **The pack is held for one unit** (`window.leaf_units`), which is what makes it worth building:
    a unit's leaves differ only in what each seat laid, and the pack reads neither keep, so the
    second and later leaves of a unit reuse it outright. Holding more than one is holding blocks
    nothing asks for again -- the mistake §6.8 records the unbounded cell memo making.

    **`cells` reads that pack off the stored shards instead of building it** (`boundary.Cells`).
    A pack is the play's outcome and no board enters it, so building one per board is building
    the same object 14,641 times; `boundary.build` has already written them. The two paths are
    required to agree cell for cell.
    """
    from version_5.src.model import boundary as bnd
    from version_5.src.model.head import holdings_of

    held: list = [None, None]

    def block(node):
        pone = holdings_of(size, len(node.laid[0]))
        dealer = holdings_of(size, len(node.laid[1]))
        unit = unit_of(node)
        if held[0] != unit:
            held[0] = None
            held[1] = (cells.block(node) if cells is not None else bnd.packed_block(
                [cell(node, mine, theirs) for mine in pone for theirs in dealer],
                len(pone), len(dealer)))
            held[0] = unit
        pone_keeps = [tuple(sorted(tuple(mine) + tuple(node.laid[0]))) for mine in pone]
        dealer_keeps = [tuple(sorted(tuple(one) + tuple(node.laid[1]))) for one in dealer]
        return shut.block(held[1], lattice, board, pone_keeps, dealer_keeps, idle)

    return block


def points_for(tail, size: Size, plies=None, shut=None, crib=None):
    """
    §5.1's EV `f` over **the same events**, so the two objectives can be compared at all.

    This is what makes the affine check mean something. The head's EV leaf used to be
    `tail.boundary`, which values the play alone; an affine `W` of a complete hand cannot reproduce
    an EV of a play-only one, and the two agreeing would have meant the objective was being read
    rather than the game. So the differential is taken over the same starter enumeration, the same
    shows and the same crib, and only `closing.Closing`'s last step differs.

    Built with `carries=False` like its board-aware twin, for the same reason: the awards are inside
    the leaf, so adding them again on the way up would count them twice.
    """
    from version_5.src.model.closing import Closing, dealable

    shut = Closing(size) if shut is None else shut
    _, cell, _ = _cells_for(tail, size, plies)

    def leaf(node, mine, theirs) -> float:
        pone_keep, dealer_keep = _keeps_of(node, mine, theirs)
        if not dealable(size, pone_keep, dealer_keep):
            return 0.0          # the hand did not happen; `leaf_for` says the same in W's units
        return shut.differential(cell(node, mine, theirs), pone_keep, dealer_keep, crib)

    return leaf
