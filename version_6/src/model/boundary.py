"""
The head's leaf values, swept from the compiled kernels (DESIGN.md §4.1, §8's M9).

`model/window.py` says which public states the head solves over; `jit/sweep.py` says what the tail
is worth from one of them. This is the seam: it reads a window node, calls the kernel that matches
its shape, and hands back the matrix the head's value pass reads.

**Everything here is orientation and dispatch.** The kernels answer in the mover's frame --
`out[mover class][opponent class]` -- because that is the frame the play is in, and a seat's own
holding is what its strategy is indexed by. The head wants one frame for every node, so a leaf with
the dealer to act comes back transposed. Values stay the pone's differential throughout and never
change sign; only the axes move.

**Which shape is a property of the leaf.** Three cards remain at a ply-5 leaf (§4.1a), so the mover
holds one, two or three and `sweep.five_matrix` dispatches on that -- one decision in the middle
case, none in the others.

**Beliefs are passed in and never derived** (§4.2). `flat_weights` is a placeholder that weights
every class alike; a head that has run a reach pass supplies its own, and the only thing this
module asserts about them is their length.
"""
import functools

import numpy as np

from version_6.src.jit import line as packing
from version_6.src.jit import awards as tariff
from version_6.src.jit import indexing
from version_6.src.jit import play as kernel
from version_6.src.jit import sweep, tail
from version_6.src.jit.threads import capped
from version_6.src.model import head, window
from version_6.src.model import removal as removal_of
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import Size
from version_6.src.store import artifact

#: chunks a thread in a parallel resolve: leaves differ in cost, so more runs than threads
RESOLVE_CHUNKS = 8

GENERATOR = 'model.boundary'


def room_for(size: Size) -> tuple:
    """
    Scratch for both kernels and the tables they read, allocated once for a whole pass.

    Held together because a caller sweeping 38,485 leaves must not allocate per leaf, and keeping
    the two kernels' workspaces in one object is what makes that hard to get wrong.
    """
    return sweep.tables_of(size), sweep.scratch_five(size), tail.scratch_pair(size)


def flat_weights(size: Size) -> tuple:
    """
    One weight per class, uniform, indexed by how many cards the holding has.

    **A placeholder, and named so.** §2.3 measured a uniform prior losing 5.4 rating points to a
    reach-weighted one, so this is what the head replaces rather than what it ships.
    """
    return tuple(np.ones(indexing.count(size, indexing.PEGGING, held), dtype=np.float64)
                 for held in range(size.kept + 1))


def held_at(size: Size, node) -> tuple:
    """How many cards each seat still holds at this node, as `(pone, dealer)`."""
    return tuple(size.kept - len(node.laid[seat]) for seat in (0, 1))


def _public(size: Size, node):
    """The node's public state in the shape the kernels read it."""
    series = np.zeros(2 * size.kept, dtype=np.int64)
    series[:len(node.series)] = np.asarray(node.series, dtype=np.int64)
    state = np.zeros(kernel.STATE_SLOTS, dtype=np.int64)
    state[kernel.TOTAL] = node.count
    state[kernel.SERIES_N] = len(node.series)
    state[kernel.TURN] = node.turn
    state[kernel.LAST] = node.last
    #: **floors are not carried.** They narrow a belief and never a value, and the belief arrives
    #: as weights -- so a floor the head proved is already in those weights, not in this row
    return series, state


def values_at(size: Size, node, weights, room, out=None, objective=None,
              needs=None) -> np.ndarray:
    """
    One leaf's tail values, as `[pone class][dealer class]` and in utility.

    **A leaf is three cards** (§4.1a), and anything else is not a boundary this knows -- a matrix
    of the wrong shape would be read happily by whatever allocated it.

    The check is against `sweep.TAIL_CARDS` and **not** against `size.kept - 1`, which is what it
    used to say. Those agree only at `kept == 4`, so the old form waved through precisely the
    sizes it was written to refuse and `TINY` solved a different game in silence (§4.3n). A ply
    depth leaving some other width is a window this cannot tabulate, whatever the hand size is.

    The kernels answer in the mover's frame, which is the frame the play is in, so a leaf whose
    node is the dealer's comes back transposed. Values stay the pone's differential and only the
    axes move.
    """
    tables, five, below = room
    one, two, three = tables
    held = held_at(size, node)
    if sum(held) != sweep.TAIL_CARDS:
        raise ValueError(f'a leaf of {held} is {sum(held)} cards, not {sweep.TAIL_CARDS}')
    rules = tariff.rules_of(size)
    series, state = _public(size, node)
    mover, other = node.turn, 1 - node.turn

    frame = np.zeros((indexing.count(size, indexing.PEGGING, held[mover]),
                      indexing.count(size, indexing.PEGGING, held[other])), dtype=np.float64)
    table = affine_utility(size) if objective is None else objective
    want = needs_at(size) if needs is None else needs
    #: the prefix cut where the hand ended inside it, which is `paid` itself at any board the
    #: window cannot reach the target from
    cut = np.zeros(2, dtype=np.int64)
    packing.walked(int(node.line), 0, 0, want[0], want[1], *packing.walk_room(), cut)
    sweep.five_matrix(held[mover], one, two, three, series, state, rules, table,
                      cut[0], cut[1], want[0], want[1], weights[1], frame,
                      np.zeros_like(frame), *five, *below)
    got = frame if mover == 0 else frame.T
    return np.ascontiguousarray(got) if out is None else _into(out, got)


def _into(out, got):
    out[:, :] = got
    return out


def board_width(size: Size) -> int:
    """
    How wide a `W` table has to be to be indexed by any board the play can leave behind.

    **A seat finishes above the target, not at it.** `jit/hand.walk` applies the award that
    crosses and stops *after* it, which is §5.6's rule and the right one -- the points were
    earned. So a seat sitting at `target - 1` takes the whole of whatever it pegs next, and the
    largest single award is what the table has to have room for.

    The largest is a pegging award and not a show, because the shows are counted once a hand and
    the play awards per lay: four of a rank pays `PER_PAIR` per pair of them, and the longest run
    is bounded by the ranks and by how many cards are on the table. A fifteen or a thirty-one is
    a row of its own, so it cannot compound with either -- `walk` stops between rows.

    Derived rather than written down, because a literal here is right until the deck changes and
    silent when it does: the table is indexed and not bounds-checked, so a board past the end is
    an `IndexError` a long way from the rule that produced it.
    """
    pairs = tariff.PER_PAIR * (size.suits * (size.suits - 1)) // 2
    return size.target + max(pairs, min(size.ranks, 2 * size.kept)) + 1


@functools.lru_cache(maxsize=8)
def affine_utility(size: Size, width: int = None) -> np.ndarray:
    """
    The objective that makes a utility solve an EV solve: the pone's point differential.

    **The affine case is a table like any other**, which is how §4.3's rule is kept -- there is no
    faster path that only an affine objective can take, and so nothing to refuse a different one.
    A board-aware objective is a table of the same shape built by whoever knows the board, which
    is why `board_width` is public and is where that shape is decided.
    """
    got = np.subtract.outer(*(np.arange(board_width(size) if width is None else width),) * 2)
    got = got.astype(np.float64)
    got.flags.writeable = False
    return got


def needs_at(size: Size, board=(0, 0)) -> tuple:
    """
    What each seat still needs, in the window-relative points a `W` table is indexed by.

    **A window is built without a board** (§4.3b): `paid` counts what was scored inside it,
    from zero. So a board enters only as a shift of `W`'s indices, and the two seats are
    shifted by different amounts -- which makes the crossing threshold a pair and not a
    number. A single target is right at `(0, 0)` and at no other board.

    It travels with the objective, because an objective built for one board and a threshold
    taken from another would cut every line in the wrong place and raise nothing.
    """
    return (size.target - board[0], size.target - board[1])


def cells_at(size: Size, node) -> int:
    """How many values this leaf carries. What a store has to make room for."""
    rows, cols = held_at(size, node)
    return (indexing.count(size, indexing.PEGGING, rows)
            * indexing.count(size, indexing.PEGGING, cols))


def keyed_to(size: Size, weights, plies: int = window.PLIES) -> str:
    """
    What a stored **walking** boundary is keyed to: the enumeration, and the belief it assumed.

    Both, because either moving alone invalidates it in a way no filename records. The leaf values
    sit in window order, so a renumbered window reads every one of them as another leaf's answer
    (§6.7); and `values_at` solves the tail against a particular distribution, so a re-solved
    belief makes them a different model's numbers (§4.2).

    **This is not the key for `Tabulated`.** A split boundary stores award orders, which read
    no belief at all (§4.3c), so keying one to a distribution would refuse loads that are
    perfectly good and claim a dependency it does not have. `Tabulated.digest` is its key.

    Passed to `store/artifact.py` as `keyed_to`, which refuses a load rather than serving it.
    """
    return artifact.digest_of(GENERATOR, window.digest(size, plies),
                              *[np.asarray(one, dtype=np.float64) for one in weights])


class Tabulated:
    """
    The boundary split in two: a tabulate that is built once, and a resolve that runs per pass.

    **What separates them is what each one reads** (§4.3b). Below a two-against-one lay the tail
    is forced, so what it pays is an award *order* that no objective, belief or prefix can move
    -- stored as an index into the lines the window produces, built once, and good for every
    board. The resolve reads all three and walks nothing.

    **The order rather than its sum** (§4.3i), because a hand ends where somebody reaches the
    target and the rest of the play is never earned. Where a tail is cut depends on the board,
    so a tabulate that knows no board has to keep enough to be cut later -- and a sum is not.

    The shapes without a decision are tabulated as finished utilities instead, because a choice is
    settled below them and the objective has to be present when it is. They are the small half.

    Built from a `Layout` and holding no reference to it: every per-leaf fact a resolve needs is
    copied into a flat array here, so the window can be released before the first pass.

    **`removal` makes the window one deck** (`model/removal.py`, DESIGN.md §4.6b): `pair` is the
    card-removal weight of every cell a resolve writes, and `kw` / `k_at` the per-class belief the
    two-against-one kernel chooses by. Off, both are empty and the resolve is the two-deck one bit
    for bit. Like the belief, it enters at `resolve` and not at a store, so `digest` ignores it.
    """

    __slots__ = ('size', 'plies', 'holds', 'unit', 'turn', 'told', 'series', 'state', 'paid',
                 'rows_at', 'rows_n', 'rows_i', 'cols_at', 'cols_n', 'cols_i',
                 'bel_at', 'bel_n', 'bel_i', 'bel_off', 'base_at', 'count',
                 'store21', 'swap21', 'base12', 'flag12', 'store30', 'alts', 'room', 'scratch',
                 'speaks', 'paids', 'slots', 'lines', 'needs', 'line', 'base',
                 'rows_deal', 'cols_deal', 'reach_at',
                 'show12', 'show30', 'removal', 'pair', 'kw', 'k_at', 'starter', 'leaves')

    def __init__(self, layout, objective=None, needs=None, removal: bool = False,
                 starter=None):
        size = self.size = layout.size
        self.plies = layout.plies
        tables, five, below = room_for(size)
        one, two, three = tables
        rules = tariff.rules_of(size)
        table = affine_utility(size) if objective is None else objective
        wide = tuple(indexing.count(size, indexing.PEGGING, held)
                     for held in range(1, sweep.TAIL_CARDS + 1))

        leaves = window.leaves(layout.nodes)
        self.count = len(leaves)
        self.holds = np.zeros(self.count, dtype=np.int64)
        self.unit = np.zeros(self.count, dtype=np.int64)
        self.turn = np.zeros(self.count, dtype=np.int64)
        self.told = np.zeros(self.count, dtype=np.int64)
        self.series = np.zeros((self.count, 2 * size.kept), dtype=np.int64)
        self.state = np.zeros((self.count, kernel.STATE_SLOTS), dtype=np.int64)
        self.paid = np.zeros((self.count, 2), dtype=np.int64)
        self.line = np.zeros(self.count, dtype=np.int64)
        self.base_at = np.zeros(self.count, dtype=np.int64)

        #: a unit is the tail problem a leaf poses. The two-against-one tensor keys on the public
        #: line alone; the other two are utilities, so what was paid is part of what they are
        groups: dict = {}
        rows, cols, belief = [], [], []
        starts = {name: np.zeros(self.count, dtype=np.int64) for name in ('r', 'c', 'b')}
        counts = {name: np.zeros(self.count, dtype=np.int64) for name in ('r', 'c', 'b')}
        for at, index in enumerate(leaves):
            node = layout.nodes[index]
            held = held_at(size, node)
            #: **the check `values_at` could not make for this path** (§4.3n). The three stores
            #: below are keyed on the acting seat's count alone, which identifies the split only
            #: while the two sum to `TAIL_CARDS`; at any other width the dispatch reads a store
            #: built for a different problem and the solve converges on it without complaint
            if sum(held) != sweep.TAIL_CARDS:
                raise ValueError(
                    f'a leaf of {held} is {sum(held)} cards, not {sweep.TAIL_CARDS}: '
                    f'{size.kept}-card keeps at {layout.plies} plies leave a tail this '
                    f'boundary has no store for (DESIGN.md §4.1a, §4.3n)')
            mine = held[node.turn]
            self.holds[at] = mine
            self.turn[at] = node.turn
            self.series[at, :len(node.series)] = node.series
            self.state[at] = _public(size, node)[1]
            self.paid[at] = node.paid
            self.line[at] = node.line
            key = ((mine, node.series, node.count, node.turn, node.last)
                   if mine == 2 else
                   (mine, node.series, node.count, node.turn, node.last, node.line))
            self.unit[at] = groups.setdefault(key, len(groups))
            for name, seat, sink in (('r', PONE, rows), ('c', DEALER, cols)):
                live = np.flatnonzero(layout.keep[index][seat])
                starts[name][at] = len(sink)
                counts[name][at] = live.shape[0]
                sink.extend(int(one) for one in live)
            spoke = next((seat for seat in (PONE, DEALER)
                          if size.kept - len(node.laid[seat]) == 1), -1)
            self.told[at] = spoke
            starts['b'][at] = len(belief)
            if spoke >= 0:
                live = np.flatnonzero(layout.keep[index][spoke])
                counts['b'][at] = live.shape[0]
                belief.extend(int(one) for one in live)

        self.rows_at, self.rows_n = starts['r'], counts['r']
        self.cols_at, self.cols_n = starts['c'], counts['c']
        self.bel_at, self.bel_n = starts['b'], counts['b']
        self.rows_i = np.array(rows, dtype=np.int64)
        self.cols_i = np.array(cols, dtype=np.int64)
        self.bel_i = np.array(belief, dtype=np.int64)

        #: the same rows and columns said as the **deal** each one came from, and where each
        #: leaf's reach sits. §4.3j's spread is per deal, and a leaf knows only what is still
        #: held -- so the relation has to be carried from here, where the window is still open
        self.rows_deal = np.zeros(len(rows), dtype=np.int64)
        self.cols_deal = np.zeros(len(cols), dtype=np.int64)
        self.reach_at = np.zeros((self.count, 2), dtype=np.int64)
        for at, index in enumerate(leaves):
            node = layout.nodes[index]
            for seat, where, deal, span in ((PONE, self.rows_at, self.rows_deal, self.rows_n),
                                            (DEALER, self.cols_at, self.cols_deal, self.cols_n)):
                self.reach_at[at, seat] = layout.offset[index, seat]
                climb = head.ascent(size, tuple(node.laid[seat]))
                start, many = int(where[at]), int(span[at])
                taken = (self.rows_i if seat == PONE else self.cols_i)[start:start + many]
                #: into the root's own compacted space, which is what a spread is indexed by
                got = layout.place[layout.root][seat][climb[taken]]
                if many and int(got.min()) < 0:
                    raise ValueError('a leaf row came from a deal the root does not admit')
                deal[start:start + many] = got
        self.bel_off = np.array([int(layout.offset[index, self.told[at]]) if self.told[at] >= 0
                                 else 0 for at, index in enumerate(leaves)], dtype=np.int64)
        running = 0
        for at in range(self.count):
            self.base_at[at] = running
            running += int(self.rows_n[at]) * int(self.cols_n[at])

        first = {}
        for at in range(self.count):
            first.setdefault(int(self.unit[at]), at)
        n21 = sum(1 for at in first.values() if self.holds[at] == 2)
        n12 = sum(1 for at in first.values() if self.holds[at] == 1)
        n30 = sum(1 for at in first.values() if self.holds[at] == 3)
        self.store21 = np.zeros((max(n21, 1), size.ranks, size.ranks, wide[0]), dtype=np.uint16)
        self.swap21 = np.zeros((max(n12, 1), size.ranks, size.ranks, wide[0]), dtype=np.uint16)
        self.base12 = np.zeros((max(n12, 1), wide[0], wide[1]), dtype=np.float32)
        #: the same two shapes as §4.3j's board rather than as a value. They are tabulated
        #: utilities, so a `report` cannot reach them the way it reaches a line -- the second
        #: table has to be built here or the two-table promise holds for one shape in three
        self.show12 = np.zeros((max(n12, 1), wide[0], wide[1]), dtype=np.float32)
        self.flag12 = np.zeros((max(n12, 1), wide[0], wide[1]), dtype=np.bool_)
        self.store30 = np.zeros((max(n30, 1), wide[2], 1), dtype=np.float32)
        self.show30 = np.zeros((max(n30, 1), wide[2], 1), dtype=np.float32)
        self.alts = np.zeros((2, size.ranks, size.ranks, wide[0]), dtype=np.uint16)
        walk = sweep.scratch_walk(size)
        self.lines, longest = lines_of(size, self.plies)
        if longest > packing.MOST_AWARDS:
            raise ValueError(f'a tail earned {longest} awards, past the {packing.MOST_AWARDS} '
                             'a packed line holds; two tails would pack the same')
        sweep.tabulate_alt_lines(one, 2 * size.kept, rules, self.lines, self.alts, *walk)

        #: renumber each shape's units into its own store, remembering one leaf per unit so that
        #: `restate` can rebuild the objective-dependent half without the window
        seen = {2: {}, 1: {}, 3: {}}
        self.speaks = {1: np.zeros(max(n12, 1), dtype=np.int64),
                       3: np.zeros(max(n30, 1), dtype=np.int64)}
        for at in range(self.count):
            mine = int(self.holds[at])
            key = int(self.unit[at])
            if key in seen[mine]:
                self.unit[at] = seen[mine][key]
                continue
            slot = seen[mine][key] = len(seen[mine])
            self.unit[at] = slot
            if mine == 2:
                sweep.tabulate_lines(one, self.series[at], self.state[at], rules,
                                     self.lines, self.store21[slot], *walk)
                continue
            self.speaks[mine][slot] = at
            if mine == 1:
                swapped = self.state[at].copy()
                swapped[kernel.TURN] = 1 - self.state[at, kernel.TURN]
                sweep.tabulate_lines(one, self.series[at], swapped, rules,
                                     self.lines, self.swap21[slot], *walk)

        #: `find_line` returns -1 for a key the table has no line for, and a store is `uint16`,
        #: so a miss would wrap to 65,535 and read far off the end of a row of 1,126 -- a wrong
        #: number rather than a crash. The sweep covers the same cells, so this never fires; it
        #: is here because nothing downstream could tell a wrapped index from a real one
        for name in ('store21', 'swap21', 'alts'):
            worst = int(getattr(self, name).max())
            if worst >= len(self.lines):
                raise ValueError(f'{name} holds index {worst} against {len(self.lines)} lines; '
                                 'the line sweep missed a cell the tabulate writes')

        self.removal = bool(removal)
        self.leaves = leaves
        if starter is not None and not self.removal:
            raise ValueError('a starter conditions the one-deck weight, and this window is two '
                             'decks: build it with `removal=True`')
        if self.removal:
            self.condition(layout, starter)
        else:
            self.starter = None
            self.pair = np.zeros(0, dtype=np.float32)
            self.kw, self.k_at = np.zeros(0), np.full(self.count, -1, dtype=np.int64)

        self.restate(table, needs)
        self.scratch = (np.zeros((wide[1], wide[0])), np.zeros((wide[0], wide[1])),
                        np.zeros((wide[1], wide[0])), np.zeros((2, wide[0])),
                        np.zeros(wide[0]), np.zeros(2 * size.kept, dtype=np.int64),
                        np.zeros(kernel.STATE_SLOTS, dtype=np.int64))

    def condition(self, layout, starter=None):
        """
        Weight the one-deck window as a game in which both seats know the starter's rank, or as
        the blind one where `starter` is `None` (`model/removal.py`).

        **The line stores are not touched**, for `restate`'s reason: the play reads no starter, so
        what conditioning changes is which deals the window weights and nothing a line holds --
        which is why one window serves all thirteen per-cut solves. `layout` must be the one this
        was built from, because the weights are per node and this holds none.
        """
        if not self.removal:
            raise ValueError('only a one-deck window can be conditioned on the starter')
        size = self.size
        self.starter = None if starter is None else int(starter)
        self.pair = removal_of.leaf_pairs(size, layout.nodes, self.leaves,
                                          (self.rows_at, self.rows_n, self.rows_i),
                                          (self.cols_at, self.cols_n, self.cols_i),
                                          starter=self.starter)
        self.kw, self.k_at = removal_of.kernel_pairs(size, layout.nodes, self.leaves, self.told,
                                                     starter=self.starter)

    def restate(self, objective, needs=None):
        """
        Point the same tabulate at a different board.

        `needs` is that board, said the way the kernels read it (`needs_at`). It defaults to a
        standing start, which is the only board a single threshold would also have got right.

        **§4.3c's payoff, and the reason the tensor holds awards rather than value.** The line
        stores are not touched: an order is an order whatever an objective makes of it, so the
        expensive half survives a change of board. Only the two shapes whose tail settles a
        choice below the leaf are rebuilt, along with the objective's rows -- the small half,
        seconds against minutes.

        What M15's board loop runs between boards, rather than building a boundary per board.
        """
        size = self.size
        want = needs_at(size) if needs is None else needs
        tables, five, below = room_for(size)
        one, two, three = tables
        rules = tariff.rules_of(size)
        wide = tuple(indexing.count(size, indexing.PEGGING, held)
                     for held in range(1, sweep.TAIL_CARDS + 1))
        tmp_b = np.zeros((wide[0], wide[1]))
        tmp_s = np.zeros((wide[0], wide[1]))
        tmp_f = np.zeros((wide[0], wide[1]), dtype=np.bool_)
        tmp30 = np.zeros((wide[2], 1))
        top30 = np.zeros((wide[2], 1))
        spread = flat_weights(size)[1]

        #: **the base a leaf reads is its prefix cut at its own crossing**, so it moves with the
        #: board and is rebuilt here rather than in `__init__`. A node's `paid` is the whole
        #: prefix summed; where the hand ended inside it depends on how far each seat had to go,
        #: and who got there first -- which is what the order is kept for (§4.3i)
        self.needs = want
        self.base = np.zeros((self.count, 2), dtype=np.int64)
        cut, room = np.zeros(2, dtype=np.int64), packing.walk_room()
        for at in range(self.count):
            packing.walked(int(self.line[at]), 0, 0, want[0], want[1], *room, cut)
            self.base[at] = cut

        #: the two bases each leaf reads -- the one it carries, and the one after the go the
        #: public record already shows -- as rows of `resolved_lines`. Only these are worth a row
        self.paids, self.slots = [], np.zeros((self.count, 2), dtype=np.int64)
        places = {}
        for at in range(self.count):
            base = (int(self.base[at, 0]), int(self.base[at, 1]))
            over = base[0] >= want[0] or base[1] >= want[1]
            last = int(self.state[at, kernel.LAST])
            gone = base if over or last == tariff.NOBODY else (
                (base[0] + tariff.PER_GO, base[1]) if last == 0 else
                (base[0], base[1] + tariff.PER_GO))
            for which, here in enumerate((base, gone)):
                if here not in places:
                    places[here] = len(self.paids)
                    self.paids.append(here)
                self.slots[at, which] = places[here]

        for slot, at in enumerate(self.speaks[1]):
            series, state, base = self.series[at], self.state[at], self.base[at]
            sweep.tabulate_12(one, two, series, state, rules, objective, base[0], base[1],
                              want[0], want[1], tmp_b, tmp_s, tmp_f, five[9],
                              *five[:3], *below)
            self.base12[slot] = tmp_b
            self.show12[slot] = tmp_s
            self.flag12[slot] = tmp_f
        for slot, at in enumerate(self.speaks[3]):
            series, state, base = self.series[at], self.state[at], self.base[at]
            sweep.five_matrix(3, one, two, three, series, state, rules, objective,
                              base[0], base[1], want[0], want[1], spread, tmp30, top30,
                              *five, *below)
            self.store30[slot] = tmp30
            self.show30[slot] = top30
        self.room = (one, two, rules, objective,
                     sweep.resolved_lines(objective, self.paids, self.lines, want))


    def tabulated_to(self) -> str:
        """
        What the **line** stores are keyed to: the enumeration, and nothing else.

        They hold a forced tail's awards in order, so no belief, no objective and nothing already
        paid reaches them (§4.3c). The enumeration does, twice over: the stores are indexed by
        unit and the units are numbered off the window, and what they hold is an index into a
        line table swept from that same window. A renumbered window moves both.

        Separate from `digest` because that is the whole point of the split. A board loop reuses
        these across every objective it visits, and a key that moved with the objective would make
        `restate` impossible to tell apart from a rebuild.
        """
        return artifact.digest_of(GENERATOR, 'lines', window.digest(self.size, self.plies))

    def digest(self) -> str:
        """
        What the **whole** object is keyed to: the enumeration, and the objective.

        The two shapes whose tail settles a choice below the leaf are stored as utilities, so they
        move with `W` where the lines do not. A caller storing a `Tabulated` keys to this; one
        storing only the line half keys to `tabulated_to`.

        The belief is deliberately absent. It enters at `resolve` and never at a tabulate, so a
        boundary stored under this key is good for every belief the solve will ever hold -- which
        is the saving §4.3b is about, expressed as a key.
        """
        return artifact.digest_of(GENERATOR, self.tabulated_to(),
                                  np.ascontiguousarray(self.room[3], dtype=np.float64))

    def cells(self) -> int:
        """How many values a resolve writes, which is what the leaf array has to hold."""
        return int((self.rows_n * self.cols_n).sum())

    def stored(self) -> dict:
        """What the tabulate occupies, by store. §4.3b's table, measured rather than derived."""
        return {name: getattr(self, name).nbytes
                for name in ('store21', 'swap21', 'base12', 'flag12', 'store30', 'alts',
                             'lines', 'show12', 'show30')}

    def keyed_to_lines(self, table) -> np.ndarray:
        """A `W` keyed the way a resolve reads it, against this tabulate's lines and bases."""
        return sweep.resolved_lines(table, self.paids, self.lines, self.needs)

    def resolve(self, reach, leafv, report=None, scale=None):
        """
        Every leaf, against the belief this reach carries, scattered into `leafv`.

        `report` is the functional written out where it differs from the one the mover decides
        by; `None` is the ordinary solve, where they are the same. A caller measuring *how often*
        something happens passes an indicator here rather than as the objective -- as the
        objective it would change the strategy, which measures a different game.

        It arrives **already keyed** by base and line, through `keyed_to_lines` or through
        `sweep.boarded_lines`, because not every functional of a line is a `W` at the board it
        ends on: §4.3j reports the board itself, which no 2-D table over scores could express.

        **`scale` is where a one-deck solve weights its leaves** -- each cell by `pair * scale`,
        `scale` being `1 / Z` for the solve's prior. It is the caller's to pass because a value
        wants it and a report does not: §4.3j's spread reads a board out of each cell, which no
        weight may touch. The per-class belief applies either way, since it is what the mover
        chooses by and so what line is played.
        """
        one, two, rules, table, keyed = self.room
        if report is not None and report.shape != keyed.shape:
            raise ValueError(f'a report keyed {report.shape} against lines keyed {keyed.shape}')
        #: **across threads where there are any** (`sweep.resolve_sweep_parallel`, bit for bit the
        #: serial loop): the resolve is most of a solve step, and the solve runs on one core while
        #: the sweep's workers sit idle
        #: the one-deck weight is applied as each leaf is written rather than in a second pass over
        #: the whole array, the same product in the same order (`resolve_sweep`'s `weight`)
        weight = self.pair if self.removal and scale is not None else np.zeros(0)
        with capped() as threads:
            run, first = ((sweep.resolve_sweep_parallel, RESOLVE_CHUNKS * threads)
                          if threads > 1 else (sweep.resolve_sweep, 0))
            self._resolve(run, first, reach, leafv, report, keyed, one, two, rules, weight,
                          0.0 if scale is None else float(scale))

    def _resolve(self, run, first, reach, leafv, report, keyed, one, two, rules, weight, scale):
        run(
            first, self.count, self.holds, self.unit, self.turn, self.told,
            self.series, self.state, self.slots,
            self.rows_at, self.rows_n, self.rows_i,
            self.cols_at, self.cols_n, self.cols_i,
            self.bel_at, self.bel_n, self.bel_i, self.bel_off, reach, self.base_at,
            self.store21, self.swap21,
            self.base12, self.base12 if report is None else self.show12, self.flag12,
            self.store30, self.store30 if report is None else self.show30, self.alts,
            one, two, rules, keyed, keyed if report is None else report,
            leafv, *self.scratch, self.kw, self.k_at, weight, scale)


def units_of(size: Size, plies: int = window.PLIES):
    """
    Every tensor the tabulate builds, as `(series, state)` arrays -- **as it builds them**.

    A unit is a public line, a count, whose turn it is and who laid last, which is what makes
    672,421 leaves into 195,361 problems. Two shapes produce one: a leaf whose mover holds two
    against one, and a leaf whose mover holds *one* against two, whose stranded rows hand the
    choice to the opponent and so pose the same problem **with the seats swapped**. The swap is
    applied here rather than left to the caller, because the line table has to cover exactly the
    cells the tabulate writes and a family missed is an index with nothing behind it.

    Returned as arrays because both the line sweep and the tabulate walk them compiled.
    """
    nodes, _ = window.build(size, plies)
    seen = {}
    for index in window.leaves(nodes):
        node = nodes[index]
        mine = held_at(size, node)[node.turn]
        if mine not in (1, 2):
            continue
        seen.setdefault((node.series, node.count, node.turn, node.last, mine), index)
    series = np.zeros((len(seen), 2 * size.kept), dtype=np.int64)
    state = np.zeros((len(seen), kernel.STATE_SLOTS), dtype=np.int64)
    for at, (key, index) in enumerate(seen.items()):
        series[at], state[at] = _public(size, nodes[index])
        if key[-1] == 1:
            state[at, kernel.TURN] = 1 - state[at, kernel.TURN]
    return series, state


def lines_of(size: Size, plies: int = window.PLIES, units=None):
    """
    The distinct award sequences every forced tail in the window produces, sorted.

    The table a tabulated index points into. Built by walking every unit by every cell of its
    tensor once, which is the same walk the tabulate then makes -- so it is a second pass over
    the problem rather than a cheaper summary of it, and is keyed to the enumeration and stored.

    The reset tensors a go opens are swept with the units, because the resolve reads them through
    the same table and an index has to mean the same thing in both.

    Returns `(lines, how many awards the longest one earned)`. The caller checks that count
    against `packing.MOST_AWARDS`: past the cap a line's extra awards are dropped, which would pack
    two different tails the same.

    `units` restricts the sweep to those `(series, state)` arrays. **Only for a caller that will
    tabulate exactly those** -- a table over fewer units is a subset, so the same line sits at a
    different index, and a boundary built against one and resolved against another would read
    every cell as some other line's answer. It is here so a test can skip the full sweep.
    """
    one, _, _ = sweep.tables_of(size)
    rules = tariff.rules_of(size)
    series, state = units_of(size, plies) if units is None else units
    blank = np.zeros((2, 2 * size.kept), dtype=np.int64)
    fresh = np.zeros((2, kernel.STATE_SLOTS), dtype=np.int64)
    for lead in range(2):
        fresh[lead, kernel.TURN] = lead
        fresh[lead, kernel.LAST] = tariff.NOBODY
    walk = sweep.scratch_walk(size)
    slots = packing.slots()
    worst = np.zeros(1, dtype=np.int64)
    sweep.sweep_lines(series, state, one, rules, slots, worst, *walk)
    sweep.sweep_lines(blank, fresh, one, rules, slots, worst, *walk)
    return packing.lines_from(slots), int(worst[0])


def sweep_leaves(size: Size, weights=None, plies: int = window.PLIES, room=None):
    """
    Every leaf's matrix, in the window's own order, as `(leaf index, matrix)`.

    A generator rather than an array: the whole boundary is 784,676,347 values, and what it is
    stored as -- dense, compacted to §4.4a's supports, or consumed and dropped -- is the caller's
    decision and not this module's.
    """
    nodes, _ = window.build(size, plies)
    weights = flat_weights(size) if weights is None else weights
    room = room_for(size) if room is None else room
    for index in window.leaves(nodes):
        yield index, values_at(size, nodes[index], weights, room)
