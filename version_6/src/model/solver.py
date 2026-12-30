"""
CFR over the window (DESIGN.md §4.1a, §8's M9).

`model/window.py` holds the public states, `model/head.py` which holdings survive at each, and
`jit/sweep.py` what the tail is worth below them. This is the solve: reach forward, values back,
regrets matched, strategies averaged.

**Vectors, not histories.** A node carries one number per admissible holding per seat rather than a
branch per holding, so a pass is arithmetic over flat arrays and the private axis never appears in
the tree. That is what §4.4a's compaction is for, and this is its first consumer.

**The go is a forced transition, not an action.** A seat holding no legal card does not choose to
pass -- it has nothing to choose from -- so no regret is kept for it. Its reach flows down
`pass_to` or `reset_to` according to whether the *opponent* can answer, which the acting seat
cannot see; the two branches are disjoint in the opponent's reach, so on the way back they simply
add. version_5's reach code is quoted in §4.4a and this follows it.

**Values are the pone's differential throughout**, so the pone maximises and the dealer minimises
one number, and only `regrets` reads the sign.
"""
import numpy as np

from version_6.src.jit.threads import capped
from version_6.src.jit import line as packing
from version_6.src.jit import cfr, indexing, sweep
from version_6.src.model import boundary, head, removal, window
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import Size



class Layout:
    """
    Where every node's vectors live in the flat arrays, compacted to §4.4a's supports.

    Built once per `(size, plies)` and shared by every pass. The offsets are the deliverable:
    anything stored against them is wrong against a re-enumerated window, which is what
    `window.digest` exists to refuse.
    """

    __slots__ = ('size', 'plies', 'nodes', 'root', 'order', 'keep', 'place',
                 'offset', 'width', 'total', 'act_at', 'act_n', 'act_total', 'span', '_carried')

    def __init__(self, size: Size, plies: int = window.PLIES):
        self.size = size
        self.plies = plies
        self.nodes, self.root = window.build(size, plies)
        self.order = window.order_of(self.nodes, self.root)
        self.keep = head.supports(size, plies)

        count = len(self.nodes)
        self.offset = np.zeros((count, 2), dtype=np.int64)
        self.width = np.zeros((count, 2), dtype=np.int64)
        self.place = []
        running = 0
        for index in range(count):
            spots = []
            for seat in (PONE, DEALER):
                mask = self.keep[index][seat]
                live = int(mask.sum())
                self.offset[index, seat] = running
                self.width[index, seat] = live
                running += live
                where = np.full(mask.shape[0], -1, dtype=np.int64)
                where[mask] = np.arange(live)
                spots.append(where)
            self.place.append(spots)
        self.total = running

        #: regret and strategy sit per `(node, acting class, action)`, dense over the node's own
        #: action list -- a class that cannot lay one of them is masked rather than given a slot
        self.act_at = np.zeros(count, dtype=np.int64)
        self.act_n = np.zeros(count, dtype=np.int64)
        running = 0
        for index, node in enumerate(self.nodes):
            if node.leaf or not node.acts:
                continue
            live = int(self.width[index, node.turn])
            self.act_at[index] = running
            self.act_n[index] = len(node.acts)
            running += live * len(node.acts)
        self.act_total = running

        #: the slices, built once. A pass asks for them hundreds of thousands of times and
        #: rebuilding a `slice` each time was a tenth of an iteration
        self.span = [tuple(slice(int(self.offset[i, seat]),
                                 int(self.offset[i, seat]) + int(self.width[i, seat]))
                           for seat in (PONE, DEALER)) for i in range(count)]
        self._carried = {}

    def rows(self, index: int, seat: int) -> slice:
        """Where this node's vector for `seat` sits in a flat axis array."""
        return self.span[index][seat]

    def block(self, index: int) -> slice:
        """Where this node's regrets sit, as `(acting classes, actions)` flattened."""
        start = int(self.act_at[index])
        node = self.nodes[index]
        return slice(start, start + int(self.width[index, node.turn]) * int(self.act_n[index]))

    def carry(self, index: int, edge: int, seat: int):
        """
        Where this node's compact rows for `seat` land at `edge`, when that seat did not lay.

        `None` where the two supports agree, which is the common case and lets a caller add the
        vectors straight across. Otherwise `(rows, to)`: which of this node's rows survive, and
        where they land.

        **A row can fail to survive, and that is the floor doing its job.** A go proves the seat
        that declined holds no small card, so classes admissible before it are forbidden after --
        their reach is already zero, and carrying them would be carrying nothing to nowhere.
        """
        key = (index, edge, seat)
        if key in self._carried:
            return self._carried[key]
        here, there = self.keep[index][seat], self.keep[edge][seat]
        if here.shape == there.shape and np.array_equal(here, there):
            got = None
        else:
            target = self.place[edge][seat][np.flatnonzero(here)]
            live = target >= 0
            got = np.flatnonzero(live), target[live]
        self._carried[key] = got
        return got

    def shape_at(self, index: int) -> tuple:
        node = self.nodes[index]
        return int(self.width[index, node.turn]), int(self.act_n[index])

    def __repr__(self) -> str:
        return (f'<Layout {len(self.nodes):,} nodes, {self.total:,} axis entries, '
                f'{self.act_total:,} regrets>')


def steps_of(layout: Layout) -> dict:
    """
    Per node, how each admissible acting class moves when it lays each of the node's actions.

    `-1` where the class cannot lay that rank, which is also how a class with no action at all
    shows up -- it has `-1` everywhere and its reach leaves by the go edges instead.
    """
    got = {}
    for index, node in enumerate(layout.nodes):
        if node.leaf or not node.acts:
            continue
        seat = node.turn
        laid = len(node.laid[seat])
        mask = layout.keep[index][seat]
        here = np.flatnonzero(mask)
        rows = np.full((here.shape[0], len(node.acts)), -1, dtype=np.int64)
        for slot, rank in enumerate(node.acts):
            child = node.kids[slot]
            if child == window.BEYOND:
                continue
            moved = head.descend(layout.size, laid, rank)[here]
            below = layout.place[child][seat]
            rows[:, slot] = np.where(moved >= 0, below[np.maximum(moved, 0)], -1)
        got[index] = rows
    return got


class Solve:
    """
    One CFR solve over a window: the arrays, and the pass that advances them.

    `leaves` maps a leaf's index to its value matrix, `[pone class][dealer class]` over the
    *compacted* axes, as `model/boundary.py` hands them over. Nothing here computes one.
    """

    __slots__ = ('layout', 'steps', 'leaves', 'prior', 'reach', 'value', 'regret', 'sums',
                 'played')

    def __init__(self, layout: Layout, leaves: dict, prior=None):
        self.layout = layout
        self.steps = steps_of(layout)
        self.leaves = leaves
        #: what each seat holds before anybody plays. Uniform over the admissible classes unless a
        #: caller says otherwise, and **normalised**, so a value is an expectation rather than a
        #: sum over however many classes the size happens to have
        self.prior = prior if prior is not None else tuple(
            np.full(int(layout.width[layout.root, seat]),
                    1.0 / max(int(layout.width[layout.root, seat]), 1))
            for seat in (PONE, DEALER))
        self.reach = np.zeros((2, layout.total), dtype=np.float64)
        self.value = np.zeros((2, layout.total), dtype=np.float64)
        self.regret = np.zeros(layout.act_total, dtype=np.float64)
        self.sums = np.zeros(layout.act_total, dtype=np.float64)
        self.played = 0

    def strategy_at(self, index: int, average: bool = False) -> np.ndarray:
        """
        Regret matching at one node: `(acting class, action)`, each row summing to one.

        A class with no positive regret plays its legal actions uniformly, and a class with no
        legal action at all gets a row of zeros -- it is not choosing, it is stuck, and its reach
        leaves by the go edges instead.

        `cfr.TINY` is where "no positive regret" is drawn, and it is a floor rather than a
        tolerance: dividing by a total of 1e-18 turns rounding noise into a confident pure
        strategy.
        """
        lay = self.layout
        rows, cols = lay.shape_at(index)
        if rows == 0 or cols == 0:
            return np.zeros((rows, cols))
        source = self.sums if average else self.regret
        got = source[lay.block(index)].reshape(rows, cols)
        if not average:
            got = np.maximum(got, 0.0)
        legal = self.steps[index] >= 0
        got = np.where(legal, got, 0.0)
        mass = got.sum(axis=1, keepdims=True)
        spread = np.where(legal, 1.0, 0.0)
        spread /= np.maximum(spread.sum(axis=1, keepdims=True), 1.0)
        return np.where(mass > cfr.TINY, got / np.maximum(mass, 1e-300), spread)

    def _forward(self, strategies: dict) -> None:
        """Reach, root to leaves. The opponent's reach is the belief every node downstream reads."""
        lay = self.layout
        self.reach[:] = 0.0
        for seat in (PONE, DEALER):
            self.reach[seat, lay.rows(lay.root, seat)] = self.prior[seat]
        for index in lay.order:
            node = lay.nodes[index]
            if node.leaf:
                continue
            mine, theirs = node.turn, 1 - node.turn
            here_mine = self.reach[mine, lay.rows(index, mine)]
            here_theirs = self.reach[theirs, lay.rows(index, theirs)]

            if index in self.steps:
                moved = self.steps[index]
                sigma = strategies[index]
                for slot, child in enumerate(node.kids):
                    if child == window.BEYOND:
                        continue
                    goes = moved[:, slot]
                    live = goes >= 0
                    if not live.any():
                        continue
                    add = np.zeros(int(lay.width[child, mine]))
                    np.add.at(add, goes[live], (here_mine * sigma[:, slot])[live])
                    self.reach[mine, lay.rows(child, mine)] += add
                    self._spill(theirs, index, child, here_theirs)

            stuck = self._stuck(index)
            if stuck is not None and stuck.any():
                answers = self._answers(index)
                for edge, mask in ((node.pass_to, answers), (node.reset_to, ~answers)):
                    if edge == window.BEYOND:
                        continue
                    self._spill(mine, index, edge, here_mine * stuck)
                    self._spill(theirs, index, edge, here_theirs * mask)

    def _spill(self, seat: int, index: int, edge: int, mass) -> None:
        """Add a seat's reach into an edge it crosses without laying."""
        lay = self.layout
        where = lay.carry(index, edge, seat)
        if where is None:
            self.reach[seat, lay.rows(edge, seat)] += mass
            return
        rows, to = where
        if rows.size:
            np.add.at(self.reach[seat], int(lay.offset[edge, seat]) + to, mass[rows])

    def _stuck(self, index: int):
        """Which admissible acting classes hold no legal card here."""
        lay = self.layout
        node = lay.nodes[index]
        if node.pass_to == window.BEYOND and node.reset_to == window.BEYOND:
            return None
        seat = node.turn
        mask = lay.keep[index][seat]
        return ~head.can_act(lay.size, len(node.laid[seat]), node.count)[mask]

    def _answers(self, index: int) -> np.ndarray:
        """Which admissible opponent classes could answer at this count."""
        lay = self.layout
        node = lay.nodes[index]
        other = 1 - node.turn
        mask = lay.keep[index][other]
        return head.can_act(lay.size, len(node.laid[other]), node.count)[mask]

    def _gather(self, seat: int, index: int, edge: int) -> np.ndarray:
        """A seat's values at `edge`, pulled back to this node's positions. The inverse of a spill."""
        lay = self.layout
        where = lay.carry(index, edge, seat)
        below = self.value[seat, lay.rows(edge, seat)]
        if where is None:
            return below
        rows, to = where
        out = np.zeros(int(lay.width[index, seat]))
        if rows.size:
            out[rows] = below[to]
        return out

    def _backward(self, strategies: dict) -> None:
        """
        Values, leaves to root, with regrets taken where a seat chose.

        A seat that did not act keeps its holdings, so its value is the plain sum over the edges --
        the acting seat's probabilities are already inside each child's own reach. The actor
        weights its children by its strategy and follows its holdings down.
        """
        lay = self.layout
        self.value[:] = 0.0
        for index in reversed(lay.order):
            node = lay.nodes[index]
            if node.leaf:
                got = self.leaves.get(index)
                if got is None:
                    continue
                self.value[PONE, lay.rows(index, PONE)] = got @ self.reach[
                    DEALER, lay.rows(index, DEALER)]
                self.value[DEALER, lay.rows(index, DEALER)] = self.reach[
                    PONE, lay.rows(index, PONE)] @ got
                continue

            mine, theirs = node.turn, 1 - node.turn
            rows, cols = lay.shape_at(index)
            mine_value = np.zeros(int(lay.width[index, mine]))
            theirs_value = np.zeros(int(lay.width[index, theirs]))

            if index in self.steps:
                moved, sigma = self.steps[index], strategies[index]
                each = np.zeros((rows, cols))
                for slot, child in enumerate(node.kids):
                    if child == window.BEYOND:
                        continue
                    goes = moved[:, slot]
                    live = goes >= 0
                    #: **skipped exactly as the forward pass skips it.** An action no admissible
                    #: class can lay was never fed, so gathering from it would hand the opponent
                    #: value down a line nobody took -- and only the opponent, which is how the
                    #: two seats came to disagree
                    if not live.any():
                        continue
                    below = self.value[mine, lay.rows(child, mine)]
                    each[live, slot] = below[goes[live]]
                    theirs_value += self._gather(theirs, index, child)
                mine_value += (each * sigma).sum(axis=1)
                self._regrets(index, each, mine_value, sigma, live_at=moved >= 0)

            #: **masked coming back exactly as going down.** Only a stuck class left by a go
            #: edge, and the opponent's two branches are disjoint -- answering went one way and
            #: not answering the other -- so adding both unmasked counts each of them twice
            stuck = self._stuck(index)
            if stuck is not None and stuck.any():
                answers = self._answers(index)
                for edge, mask in ((node.pass_to, answers), (node.reset_to, ~answers)):
                    if edge == window.BEYOND:
                        continue
                    mine_value += self._gather(mine, index, edge) * stuck
                    theirs_value += self._gather(theirs, index, edge) * mask

            self.value[mine, lay.rows(index, mine)] = mine_value
            self.value[theirs, lay.rows(index, theirs)] = theirs_value

    def _regrets(self, index: int, each, mine_value, sigma, live_at) -> None:
        """
        What each action would have been worth against what the strategy took.

        **Sign is the only place the seats differ.** Values are the pone's differential, so the
        dealer's regret is on its negation -- both seats then maximise their own.
        """
        lay = self.layout
        node = lay.nodes[index]
        sign = 1.0 if node.turn == PONE else -1.0
        rows, cols = lay.shape_at(index)
        gap = np.where(live_at, sign * (each - mine_value[:, None]), 0.0)
        self.regret[lay.block(index)] += gap.reshape(-1)
        here = self.reach[node.turn, lay.rows(index, node.turn)]
        self.sums[lay.block(index)] += (here[:, None] * sigma).reshape(-1)

    def root_value(self, seat: int = PONE) -> float:
        """
        The game value under the current strategies, as the pone's differential.

        **Weighted by the seat's own reach.** A counterfactual value excludes the reach of the seat
        reading it, so the expectation puts it back; summing the vector instead returns the value
        multiplied by however many classes the size happens to have, which is only harmless while
        the prior is all ones.
        """
        lay = self.layout
        rows = lay.rows(lay.root, seat)
        return float(self.reach[seat, rows] @ self.value[seat, rows])

    def iterate(self) -> float:
        """One CFR pass. Returns the root value, as the pone's differential."""
        strategies = {index: self.strategy_at(index) for index in self.steps}
        self._forward(strategies)
        self._backward(strategies)
        self.played += 1
        return self.root_value()

    def average_at(self, index: int) -> np.ndarray:
        """The average strategy at one node, which is what converges."""
        return self.strategy_at(index, average=True)


def one_card_seat(layout: Layout, index: int) -> int:
    """
    Which seat holds exactly one card at a ply-5 leaf -- the seat the other is guessing at.

    Three cards remain, so one seat holds one or the shapes are `(3, 0)` and nobody guesses. The
    belief a ply-5 kernel takes is this seat's reach, whichever side of the table it is on.
    """
    node = layout.nodes[index]
    for seat in (PONE, DEALER):
        if layout.size.kept - len(node.laid[seat]) == 1:
            return seat
    return -1


def leaf_values(layout: Layout, reach, room, scratch=None) -> dict:
    """
    Every leaf's matrix, in the solver's compacted frame, under the belief the reach carries.

    **The belief is the reach, not a prior.** That is the whole point of solving the window: a
    leaf's tail is evaluated against what the play actually brings to it, which §2.3 measured at
    5.4 rating points against a deck prior. `model/belief.py` is bypassed here only because the
    kernels take a weight vector directly and a `Belief`'s dict would have to be rebuilt per leaf
    per iteration.

    Expanded on the way in and compacted on the way out: the kernels index the ladder's whole class
    space and the solver indexes only what survives.
    """
    size = layout.size
    weights = list(scratch if scratch is not None else flat_weights_for(size))
    got = {}
    for index, node in enumerate(layout.nodes):
        if not node.leaf:
            continue
        told = one_card_seat(layout, index)
        if told >= 0:
            spread = np.zeros(indexing.count(size, indexing.PEGGING, 1))
            spread[layout.keep[index][told]] = reach[told, layout.rows(index, told)]
            weights[1] = spread
        full = boundary.values_at(size, node, tuple(weights), room)
        got[index] = np.ascontiguousarray(
            full[np.ix_(layout.keep[index][PONE], layout.keep[index][DEALER])]).astype(float)
    return got


def flat_weights_for(size: Size):
    """The placeholder weights a shape without a decision still has to be handed."""
    return boundary.flat_weights(size)


class Flat:
    """
    The window as flat arrays, for a kernel that cannot follow a Python object.

    Every structure the passes walk -- the order, each node's edges, where its vectors sit, which
    holdings a go strands, and where a class lands when it crosses an edge -- becomes an array
    here, built once. The numpy `Solve` stays the readable statement of what the passes *do*; this
    is the same walk with the interpreter taken out, and `tests/model/test_compiled.py` holds the
    two to the same numbers.

    **Carries are an index, not a lookup.** 89% of the places a seat crosses an edge without
    laying leave its positions alone, so an edge stores `-1` for that and an index into a shared
    table otherwise.
    """

    __slots__ = ('layout', 'order', 'turn', 'leafy', 'off', 'wid', 'kid_at', 'kid_n', 'kid_to',
                 'kid_slot', 'kid_carry', 'acts_n', 'reg_at', 'steps', 'pass_to', 'reset_to',
                 'pass_carry', 'reset_carry', 'goflag', 'carry_at', 'carry_n', 'carry_row',
                 'carry_to', 'leaf_at', 'root', 'total', 'act_total', 'root_class')

    def __init__(self, layout: Layout):
        lay = self.layout = layout
        count = len(lay.nodes)
        self.root, self.total, self.act_total = lay.root, lay.total, lay.act_total
        self.order = np.asarray(lay.order, dtype=np.int64)
        self.turn = np.array([node.turn for node in lay.nodes], dtype=np.int64)
        self.leafy = np.array([node.leaf for node in lay.nodes], dtype=np.bool_)
        self.off = np.ascontiguousarray(lay.offset)
        self.wid = np.ascontiguousarray(lay.width)
        self.acts_n = np.ascontiguousarray(lay.act_n)
        self.reg_at = np.ascontiguousarray(lay.act_at)
        self.pass_to = np.array([node.pass_to for node in lay.nodes], dtype=np.int64)
        self.reset_to = np.array([node.reset_to for node in lay.nodes], dtype=np.int64)

        rows, cols, starts, lengths = [], [], [], []

        def remember(index, edge, seat):
            got = lay.carry(index, edge, seat)
            if got is None:
                return -1
            where = len(starts)
            starts.append(len(rows))
            lengths.append(int(got[0].shape[0]))
            rows.extend(int(one) for one in got[0])
            cols.extend(int(one) for one in got[1])
            return where

        steps = steps_of(lay)
        self.steps = np.full(lay.act_total, -1, dtype=np.int64)
        kid_at = np.zeros(count, dtype=np.int64)
        kid_n = np.zeros(count, dtype=np.int64)
        kid_to, kid_slot, kid_carry = [], [], []
        self.pass_carry = np.full((count, 2), -1, dtype=np.int64)
        self.reset_carry = np.full((count, 2), -1, dtype=np.int64)
        self.goflag = np.zeros(lay.total, dtype=np.bool_)

        for index, node in enumerate(lay.nodes):
            kid_at[index] = len(kid_to)
            if node.leaf:
                continue
            if index in steps:
                block = steps[index]
                self.steps[lay.block(index)] = block.reshape(-1)
                for slot, child in enumerate(node.kids):
                    if child == window.BEYOND:
                        continue
                    kid_to.append(child)
                    kid_slot.append(slot)
                    kid_carry.append(remember(index, child, 1 - node.turn))
            kid_n[index] = len(kid_to) - kid_at[index]
            if node.pass_to == window.BEYOND and node.reset_to == window.BEYOND:
                continue
            mine, theirs = node.turn, 1 - node.turn
            stuck = ~head.can_act(lay.size, len(node.laid[mine]), node.count)[lay.keep[index][mine]]
            answers = head.can_act(
                lay.size, len(node.laid[theirs]), node.count)[lay.keep[index][theirs]]
            self.goflag[lay.rows(index, mine)] = stuck
            self.goflag[lay.rows(index, theirs)] = answers
            for edge, store in ((node.pass_to, self.pass_carry),
                                (node.reset_to, self.reset_carry)):
                if edge != window.BEYOND:
                    store[index, mine] = remember(index, edge, mine)
                    store[index, theirs] = remember(index, edge, theirs)

        self.kid_at, self.kid_n = kid_at, kid_n
        self.kid_to = np.array(kid_to, dtype=np.int64)
        self.kid_slot = np.array(kid_slot, dtype=np.int64)
        self.kid_carry = np.array(kid_carry, dtype=np.int64)
        self.carry_at = np.array(starts, dtype=np.int64)
        self.carry_n = np.array(lengths, dtype=np.int64)
        self.carry_row = np.array(rows, dtype=np.int64)
        self.carry_to = np.array(cols, dtype=np.int64)
        self.leaf_at = np.zeros(count, dtype=np.int64)
        #: which class each root row *is*. §4.4a compacts every axis to what is admissible, so a
        #: row index is not a class index -- at three suits six of `CRAMPED`'s 126 four-card
        #: multisets cannot be dealt at all. Kept here because a consumer of `pair_values` indexes
        #: by class and `release` takes the `Layout` that knew the difference
        self.root_class = tuple(np.flatnonzero(lay.keep[lay.root][seat]) for seat in (PONE, DEALER))

    def place_leaves(self, leaves: dict, dtype=np.float32) -> np.ndarray:
        """
        Leaf matrices laid end to end, row major, with `leaf_at` saying where each begins.

        **float32, and reads nothing but the flat arrays** so that `release` can run before it.

        Under an affine objective a leaf value is a small integer differential, which float32
        holds exactly; under any other it is a utility whose seventh digit sits far below the
        tolerance `epsilon` is measured to. This is the largest single array in the solve
        (§4.1c), so the halving buys more than the digits do.
        """
        running = 0
        for index in range(self.leafy.shape[0]):
            self.leaf_at[index] = running
            if self.leafy[index]:
                running += int(self.wid[index, 0]) * int(self.wid[index, 1])
        out = np.zeros(running, dtype=dtype)
        for index, got in leaves.items():
            start = int(self.leaf_at[index])
            out[start:start + got.size] = np.asarray(got, dtype=dtype).reshape(-1)
        return out

    def release(self):
        """
        Drop the window these arrays were built from, and the cache holding it alive.

        752,070 `Node` objects and the `Layout`'s per-node maps are about 2.0 GiB (§4.1c), and a
        compiled pass reads none of them -- every structure it walks is already an array here.
        The reference alone is not what keeps them, so `window.build`'s cache is cleared too; a
        caller wanting the window back rebuilds it.

        Irreversible for this object: `Solve` and the tests read `layout`, so nothing calls this
        on their behalf and a released `Flat` serves `Compiled` only.
        """
        self.layout = None
        window.build.cache_clear()

    def __repr__(self) -> str:
        return (f'<Flat {len(self.order):,} nodes, {self.kid_to.shape[0]:,} lay edges, '
                f'{self.carry_at.shape[0]:,} carry maps>')


def _reduced(deal, board, mass):
    """One chunk's cells summed onto the `(deal, board)` pairs they land on."""
    key = deal * (packing.BOARD * packing.BOARD) + board
    order = np.argsort(key, kind='stable')
    key, mass = key[order], mass[order]
    edge = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
    return key[edge], np.add.reduceat(mass, edge)


#: a packed board is `pone * BOARD + dealer`, so this is the widest one there is
SPREAD_BOARD = np.uint16


def _as_spread(parts, deals: int, dtype=np.float32):
    """
    The chunks merged into one CSR over deals, as `(at, board, weight)`.

    **Stored narrow, summed wide** (§4.3j). A board is `pone * BOARD + dealer` and so fits a
    `uint16` exactly, and the mass is a probability the discard reads through a belief that is
    itself approximate -- so the entry is six bytes rather than sixteen, which is 0.30 GiB at
    `STANDARD` against 0.80 and matters against a 9.3 GiB peak. The reduction runs in float64
    and only the result is narrowed, so the saving is storage and not accumulated error; `at`
    stays `int64` because it indexes the entries rather than being one.

    **The board is unsigned, and that is a trap worth naming.** `board // BOARD - board % BOARD`
    wraps instead of going negative, so a caller taking a differential has to widen first. The
    readers in `model/discard.py` go through `int()` per entry and are safe by construction.
    """
    if packing.BOARD * packing.BOARD > np.iinfo(SPREAD_BOARD).max + 1:
        raise ValueError(f'a {packing.BOARD}-wide board no longer packs into '
                         f'{np.dtype(SPREAD_BOARD).name}')
    if not parts:
        return (np.zeros(deals + 1, dtype=np.int64), np.zeros(0, dtype=SPREAD_BOARD),
                np.zeros(0, dtype=dtype))
    key = np.concatenate([one[0] for one in parts])
    mass = np.concatenate([one[1] for one in parts])
    order = np.argsort(key, kind='stable')
    key, mass = key[order], mass[order]
    edge = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
    key, mass = key[edge], np.add.reduceat(mass, edge)
    at = np.zeros(deals + 1, dtype=np.int64)
    which = key // (packing.BOARD * packing.BOARD)
    np.add.at(at, which + 1, 1)
    return (np.cumsum(at),
            (key % (packing.BOARD * packing.BOARD)).astype(SPREAD_BOARD),
            mass.astype(dtype))


class Compiled:
    """
    The same solve as `Solve`, run through `jit/cfr.py`.

    Holds the flat arrays and the scratch a pass needs, so an iteration allocates nothing. The
    numpy `Solve` remains the statement of what the passes do and what this is checked against --
    the arrangement `jit/tail.py` has with `model/ply6.py`, for the same reason.
    """

    __slots__ = ('flat', 'leafv', 'prior', 'reach', 'value', 'regret', 'sums', 'sigma',
                 'buf_m', 'buf_t', 'each', 'played', 'tabulate', 'belief', 'joint', 'scale')

    def __init__(self, flat: Flat, leaves: dict, prior=None, dtype=np.float32, tabulate=None):
        #: reads only the flat arrays, so a caller may `release` the window before building this
        self.flat = flat
        #: a `boundary.Tabulated` makes the leaf values follow the belief (§4.2b). Without one
        #: they are whatever `leaves` placed and stay there, which §4.1b measures at 85x more
        #: exploitable than it looks -- so a solve that means anything passes one
        self.tabulate = tabulate
        self.belief = None
        self.leafv = flat.place_leaves(leaves, dtype)
        wide = flat.wid
        self.prior = prior if prior is not None else tuple(
            np.full(int(wide[flat.root, seat]), 1.0 / max(int(wide[flat.root, seat]), 1))
            for seat in (PONE, DEALER))
        self.reach = np.zeros((2, flat.total), dtype=np.float64)
        self.value = np.zeros((2, flat.total), dtype=np.float64)
        self.regret = np.zeros(flat.act_total, dtype=np.float64)
        self.sums = np.zeros(flat.act_total, dtype=np.float64)
        self.sigma = np.zeros(flat.act_total, dtype=np.float64)
        #: **one deck where the tabulate says so** (`model/removal.py`). The leaves are weighted
        #: by the pair weight over `Z`, the prior's total under it, so a value stays an
        #: expectation -- and `Z` is the prior's, which is why the solve and not the tabulate
        #: holds it. `joint` is the root's weights, which `pair_values` divides back out
        self.joint, self.scale = None, None
        if tabulate is not None and getattr(tabulate, 'removal', False):
            self.joint = removal.root_pairs(tabulate.size, flat.root_class,
                                            getattr(tabulate, 'starter', None))
            self.scale = 1.0 / float(self.prior[PONE] @ self.joint @ self.prior[DEALER])
        widest = int(wide.max())
        self.buf_m = np.zeros(widest, dtype=np.float64)
        self.buf_t = np.zeros(widest, dtype=np.float64)
        self.each = np.zeros(widest * max(int(flat.acts_n.max()), 1), dtype=np.float64)
        self.played = 0

    def _structure(self):
        f = self.flat
        return (f.order, f.leafy, f.turn, f.off, f.wid, f.acts_n, f.reg_at, f.steps, self.sigma,
                f.kid_at, f.kid_n, f.kid_to, f.kid_slot, f.kid_carry,
                f.pass_to, f.reset_to, f.pass_carry, f.reset_carry, f.goflag,
                f.carry_at, f.carry_n, f.carry_row, f.carry_to)

    def iterate(self) -> float:
        """One CFR pass. Returns the root value, as the pone's differential."""
        f = self.flat
        if self.belief is not None:
            self.tabulate.resolve(self.belief, self.leafv, scale=self.scale)
        with capped():
            cfr.match(f.order, f.leafy, f.turn, f.wid, f.acts_n, f.reg_at, f.steps,
                      self.regret, self.sigma)
        cfr.forward(*self._structure(), self.reach, self.prior[PONE], self.prior[DEALER],
                    f.root, self.buf_m, self.buf_t)
        with capped():
            cfr.backward(*self._structure(), f.leaf_at, self.leafv, self.reach, self.value,
                         self.regret, self.sums, self.buf_m, self.buf_t, self.each, True)
        self.played += 1
        self._observe()
        return self.root_value()

    def _observe(self):
        """
        Fold this pass's reach into the belief: the running mean of the reaches (§4.2b).

        **Here, and not at the top of the next pass**, because `forward` has just written `reach`
        and nothing else has touched it. Reading it later would sample whatever ran in between --
        `exploitability` overwrites it -- and §4.1b records that such a perturbation does not wash
        out, because the belief and the strategy cycle rather than converging.

        `avg += (reach - avg) / t` is the whole schedule. It was measured against a damping rate
        at three settings, a prior seed at five, and a geometric refresh bound, and beat all of
        them while being the only one with nothing to tune.
        """
        if self.tabulate is None:
            return
        if self.belief is None:
            self.belief = self.reach.copy()
        else:
            cfr.observe(self.belief, self.reach, float(self.played))

    def root_value(self, seat: int = PONE) -> float:
        """Weighted by the seat's own reach, which a counterfactual value leaves out."""
        f = self.flat
        start = int(f.off[f.root, seat])
        width = int(f.wid[f.root, seat])
        return float(self.reach[seat, start:start + width]
                     @ self.value[seat, start:start + width])

    def pair_values(self, sigma=None, dtype=np.float32):
        """
        `V[pone class][dealer class]` at the root, under a frozen strategy.

        What the discard stage needs and what `iterate` cannot give it. A CFR pass contracts the
        opponent's axis against its reach, so the value it reports is already averaged over one
        belief; a discard weights the opponent's holdings by a distribution that depends on the
        hero's own cards, which is a different average and cannot be recovered from the first.

        `sigma` defaults to the **average** strategy, since that is the one that converges and the
        one `epsilon` is measured against -- the current strategy is a single iterate and means
        nothing on its own.

        Costs one pass and a block per node. That is the whole window's cell space rather than
        the leaves' alone, so it is the larger array in the solve while it runs; a caller that
        wants only the root should drop the rest once this returns.

        **Per pair, so one deck's weight comes back out.** A one-deck solve's leaves carry
        `c(p, d) / Z`, and `c` is a function of the two whole keeps -- the same at every leaf a
        pair reaches -- so each cell here is the pair's value times its own weight. The discard
        wants the value given the pair, and weights the pairs itself by a belief that knows the
        hero's six; a pair the deck cannot deal has no value and reads zero.
        """
        f = self.flat
        count = f.order.shape[0]
        at = np.zeros(count, dtype=np.int64)
        running = 0
        for index in range(count):
            at[index] = running
            running += int(f.wid[index, 0]) * int(f.wid[index, 1])
        cells = np.zeros(running, dtype=dtype)
        if sigma is None:
            with capped():
                cfr.match(f.order, f.leafy, f.turn, f.wid, f.acts_n, f.reg_at, f.steps,
                          self.sums, self.sigma)
            sigma = self.sigma
        widest = int(f.wid.max())
        cfr.pair_values(f.order, f.leafy, f.turn, f.off, f.wid, f.acts_n, f.reg_at, f.steps,
                        sigma, f.kid_at, f.kid_n, f.kid_to, f.kid_slot, f.kid_carry,
                        f.pass_to, f.reset_to, f.pass_carry, f.reset_carry, f.goflag,
                        f.carry_at, f.carry_n, f.carry_row, f.carry_to,
                        at, cells, f.leaf_at, self.leafv,
                        np.zeros(widest, dtype=np.int64), np.zeros(widest, dtype=np.int64))
        rows = int(f.wid[f.root, 0])
        cols = int(f.wid[f.root, 1])
        start = int(at[f.root])
        got = np.array(cells[start:start + rows * cols], dtype=np.float64).reshape(rows, cols)
        if self.joint is not None:
            weight = self.joint * self.scale
            got = np.where(weight > 0.0, got / np.where(weight > 0.0, weight, 1.0), 0.0)
        return got.astype(dtype, copy=False)

    def pair_spread(self, needs=None, sigma=None, chunk: int = 1 << 16,
                    dtype=np.float32):
        """
        Per `(pone deal, dealer deal)`, the boards the play leaves behind and how often (§4.3j).

        **What the discard needs, and what `pair_values` cannot give it.** A curved `W` has to see
        `paid + pegging + shows + crib` as one total, so the pegging term cannot arrive as a value
        -- it has to arrive as the distribution of what the play *paid*. After the play §5.3's
        remaining events are deterministic given the keeps and the starter, so all the play can
        still say is the board it ends on, and that is what this reports.

        **Read off the game that was played, not a game played to maximise a board.**
        `boarded_lines` goes in as the resolve's `report` and the objective is left alone, which
        is the separation §4.3a built the second table for. Passed as the objective instead, it
        would make the mover play to reach a board and measure a different game.

        Keyed by what was **dealt** rather than by what is still held, through `head.ascent`,
        because a discard asks about four cards and a leaf knows only what is left.

        Returns `(at, board, weight)` as CSR over `rows * cols` deals, `board` packed as
        `packing.BOARD` into a `uint16` and the mass narrowed to `dtype` -- `_as_spread` says
        what that costs and what it does not. `dtype` of `float64` asks for the reduction's own
        precision, which is what a test comparing this against `pair_values` term for term wants.
        `board` is **unsigned**, so a caller differencing the two halves widens them first.

        Sparse because the play is concentrated: **fifteen** boards a deal at
        `STANDARD` against the 2,709 the window can reach at all, which is the whole of why
        this is affordable. `chunk` bounds the gather's scratch, at a row per leaf cell in it,
        but it is not what bounds the call: the **merge** is, and a smaller chunk gives it
        more pieces to concatenate. Measured at 1 << 13 the peak is 11.1 GiB and at 1 << 16
        it is 6.9 to 9.3 GiB, so the default is the larger one.
        """
        tab = self.tabulate
        if tab is None:
            raise ValueError("a spread reads the tabulate's lines; this solve has none")
        f = self.flat
        want = tab.needs if needs is None else needs
        if sigma is None:
            with capped():
                cfr.match(f.order, f.leafy, f.turn, f.wid, f.acts_n, f.reg_at, f.steps,
                          self.sums, self.sigma)
            sigma = self.sigma

        #: into its own reach rather than the solve's. A caller asking for a spread partway
        #: through a solve would otherwise hand the next iteration another pass's numbers, which
        #: is the trap `exploitability` had; `sigma` is swapped back for the same reason
        walked = np.zeros_like(self.reach)
        keep = self.sigma
        self.sigma = sigma
        try:
            cfr.forward(*self._structure(), walked, self.prior[PONE], self.prior[DEALER],
                        f.root, self.buf_m, self.buf_t)
        finally:
            self.sigma = keep
        #: `float32` holds a packed board exactly -- the widest is far inside 2^24 -- and this
        #: is one number per leaf cell, which is 1.3 GiB of the peak at `STANDARD`
        boards = np.zeros(tab.cells(), dtype=np.float32)
        tab.resolve(walked, boards, report=sweep.boarded_lines(tab.paids, tab.lines, want))

        rows = int(f.wid[f.root, PONE])
        cols = int(f.wid[f.root, DEALER])
        #: a reach carries the prior and a spread is conditional on the deal, so it divides out
        share = [np.where(self.prior[seat] > 0.0, self.prior[seat], 1.0).astype(np.float64)
                 for seat in (PONE, DEALER)]

        span = (tab.rows_n * tab.cols_n).astype(np.int64)
        parts = []
        for first in range(0, tab.count, chunk):
            stop = min(first + chunk, tab.count)
            room = int(span[first:stop].sum())
            if room == 0:
                continue
            deal = np.zeros(room, dtype=np.int64)
            board = np.zeros(room, dtype=np.int64)
            mass = np.zeros(room, dtype=np.float64)
            n = cfr.gather_spread(first, stop, tab.rows_at, tab.rows_n, tab.rows_deal,
                                  tab.cols_at, tab.cols_n, tab.cols_deal,
                                  tab.reach_at, tab.base_at, walked, share[PONE],
                                  share[DEALER], boards, cols, deal, board, mass)
            if n:
                parts.append(_reduced(deal[:n], board[:n], mass[:n]))
        return _as_spread(parts, rows * cols, dtype)

    def pair_axes(self) -> tuple:
        """Which `PEGGING` class each row and column of `pair_values` is, as `(rows, cols)`."""
        return self.flat.root_class

    def _settle(self, source) -> float:
        """Put `source`'s strategy into `sigma`, run both passes without learning, return the value."""
        f = self.flat
        with capped():
            cfr.match(f.order, f.leafy, f.turn, f.wid, f.acts_n, f.reg_at, f.steps,
                      source, self.sigma)
        cfr.forward(*self._structure(), self.reach, self.prior[PONE], self.prior[DEALER],
                    f.root, self.buf_m, self.buf_t)
        with capped():
            cfr.backward(*self._structure(), f.leaf_at, self.leafv, self.reach, self.value,
                         self.regret, self.sums, self.buf_m, self.buf_t, self.each, False)
        return self.root_value()

    def value_with(self, sigma) -> float:
        """
        What a given strategy profile is worth, without learning from it.

        Takes the profile directly rather than deriving one from regrets, so a caller can ask what
        some *other* strategy would score -- which is how a best response is checked to be one.
        """
        f = self.flat
        self.sigma[:] = sigma
        cfr.forward(*self._structure(), self.reach, self.prior[PONE], self.prior[DEALER],
                    f.root, self.buf_m, self.buf_t)
        with capped():
            cfr.backward(*self._structure(), f.leaf_at, self.leafv, self.reach, self.value,
                         self.regret, self.sums, self.buf_m, self.buf_t, self.each, False)
        return self.root_value()

    def exploitability(self) -> tuple:
        """
        `epsilon` per seat, against the **average** strategy (§4.1b).

        One seat is frozen and the other best-responds; the gap is what the frozen seat leaves on
        the table. Values are the pone's differential, so the pone's gap is how much more it could
        take and the dealer's is how much less it could concede.

        Returns `(pone, dealer, value)`. Both gaps are non-negative at any profile -- a best
        response cannot do worse than the strategy it replaces -- and their sum is the duality gap
        this solve is converging on.

        **It reads the solve without changing it**: the passes run with `learn` off, so neither
        regret nor strategy sum moves, and `sigma` is left holding the average rather than the
        current strategy.
        """
        f = self.flat
        settled = self._settle(self.sums)
        if self.tabulate is not None:
            #: **the self-consistent form** (§4.1b). A leaf's value depends on the belief, so a
            #: profile graded against the leaf values it was trained on is graded in a game it has
            #: already solved -- measured at 85x flattering. `_settle` has just put the average
            #: strategy's reach in place, so re-solving the boundary against it asks the question
            #: that means exploitability: how much is left against the game this profile implies.
            self.tabulate.resolve(self.reach, self.leafv, scale=self.scale)
            settled = self._settle(self.sums)
        out = []
        for seat in (PONE, DEALER):
            cfr.best_response(seat, f.order, f.leafy, f.turn, f.off, f.wid, f.acts_n, f.reg_at,
                              f.steps, f.kid_at, f.kid_n, f.kid_to, f.kid_slot, f.kid_carry,
                              f.pass_to, f.reset_to, f.pass_carry, f.reset_carry, f.goflag,
                              f.carry_at, f.carry_n, f.carry_row, f.carry_to,
                              f.leaf_at, self.leafv, self.reach, self.value, self.buf_m)
            start = int(f.off[f.root, seat])
            width = int(f.wid[f.root, seat])
            best = float(self.prior[seat] @ self.value[seat, start:start + width])
            out.append(best - settled if seat == PONE else settled - best)
        if self.belief is not None:
            #: put the solve's own leaf values back. `reach`, `sigma` and `value` are rebuilt by
            #: the next `iterate`, and the belief itself was never touched -- `_observe` folds it
            #: in where `forward` writes `reach`, not here
            self.tabulate.resolve(self.belief, self.leafv, scale=self.scale)
        return out[0], out[1], settled
