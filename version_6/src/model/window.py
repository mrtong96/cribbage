"""
The public tree the head solves over (DESIGN.md §4.1, §5.5 of version_5).

Plies one to four, as the states **both seats can see**: what has been laid, by whom, the running
count, whose turn it is, and whether a go has been said. The private axis is carried as a *shape*
rather than as branches -- a node holds a matrix of (pone holding, dealer holding) and the tree is
over the public part alone.

**It is a DAG and not a tree.** Two different orders of the same lays reach one state, so a node can
have several parents, and `order_of` is what lets a pass run forwards for reach and backwards for
values without visiting a node twice.

**The go is an edge, not an action** (§5.5). A holding with no legal card takes `pass_to` where the
opponent can still answer and `reset_to` where neither can -- and which applies depends on the
*opponent's* holding, which is private. So both edges exist here and a mask picks between them.

**Nodes are not split by §4.4a's floors.** Two histories that differ only in what a go proved reach
one node, and the support there is the **union** over the paths that reach it. Splitting would give
tighter supports and a larger DAG; §4.4a records that trade as not taken.
"""
import functools

import numpy as np

from version_6.src.jit import line as packing
from version_6.src.jit import awards as tariff
from version_6.src.jit import indexing
from version_6.src.jit import play as kernel
from version_6.src.rules.size import Size
from version_6.src.store import artifact

#: how deep the window goes before the tail takes over. **Five** (§4.1a): at four the tail is a
#: signalling game needing mixed strategies, and at five at most one seat ever chooses
PLIES = 5

#: an edge that leaves the window
BEYOND = -1


class Node:
    """One public state, with the private axis carried as a shape rather than as branches."""

    __slots__ = ('series', 'count', 'turn', 'last', 'laid', 'said_go', 'fresh', 'paid', 'line',
                 'depth', 'shape', 'acts', 'kids', 'pass_to', 'reset_to', 'leaf')

    def __init__(self, series, count, turn, last, laid, said_go, fresh, line, depth, shape):
        self.series = series
        self.count = count
        self.turn = turn
        #: who laid the most recent card. **Public and load-bearing**: the go, the limit and the
        #: last card are all awarded to this seat, so two routes agreeing on everything else and
        #: disagreeing on this pay a different player
        self.last = last
        self.laid = laid
        self.said_go = said_go
        #: a pass just happened with nothing laid since. Not `said_go`, which survives a lay
        self.fresh = fresh
        #: the awards the public record has paid on the way here, **in order** and packed the way
        #: a tail's are (§4.3i). The order and not the sum, because a hand ends where a seat
        #: reaches the target and who got there *first* decides it -- which two totals cannot
        #: say. **In the key**, for the same reason the sum was: a node pooling paths that
        #: scored differently cannot be handed a utility at all
        self.line = line
        #: the same, summed, which is what every board far from the target reads. It costs
        #: nothing at the standard
        #: size -- no node there is reached two ways with different totals -- and 101 nodes at
        #: `CRAMPED`, where resets are frequent enough that two pre-reset lines do converge
        self.paid = tuple(int(one) for one in packing.summed(line))
        self.depth = depth
        #: `(pone holdings, dealer holdings)` -- the matrix this node carries
        self.shape = shape
        self.acts: list = []
        self.kids: list = []
        self.pass_to = BEYOND
        self.reset_to = BEYOND
        self.leaf = False

    def key(self):
        return (self.series, self.count, self.turn, self.last, self.laid,
                self.said_go, self.fresh, self.line)

    def __repr__(self) -> str:
        return (f'<Node depth {self.depth} count {self.count} turn {self.turn} '
                f'laid {self.laid} shape {self.shape}>')


def holdings(size: Size, laid: int) -> int:
    """How many distinct holdings a seat that has laid `laid` cards can have."""
    return indexing.pegging_count(size, size.kept - laid)


@functools.lru_cache(maxsize=4096)
def pays(size: Size, series: tuple, rank: int) -> tuple:
    """
    What laying `rank` onto `series` pays, **in order**, from the public record alone.

    A fifteen, a pair and a run come from `jit/play.award_for`; **the limit comes from
    `jit/play.limit_points`**, and both are the rule rather than a restatement of it. The go and
    the last card follow from the holdings rather than the lays, so they are paid on the edges
    that carry them instead of here.

    **The limit was missed, and that is why it is spelled out.** `award_for` scores what the card
    makes -- a fifteen, a pair, a run -- and reaching the limit exactly is not something the card
    makes, it is something the count does, so `jit/play.lay` pays it from `_close_if_over`
    afterwards and `award_for` never mentions it. This read `award_for` alone while its own
    docstring claimed otherwise, so every node whose lay closed the count at the limit carried two
    points fewer than the hand did. Invisible at `MINI`, whose four cards cannot reach 31 at all;
    worth two points a crossing at `CRAMPED` and at `STANDARD` (§4.3m).

    The limit goes **last**, after whatever the card scored, which is the order `jit/play.lay`
    writes them in. Every award from one lay goes to the seat that laid it, so their order among
    themselves cannot move a crossing -- but the order is kept anyway, because the one place it
    would show is the one place nobody would look.

    A list and not a total, because one lay can pay twice -- a fifteen and a pair -- and a hand
    near the target can end between the two.
    """
    rules = tariff.rules_of(size)
    row = np.zeros(2 * size.kept, dtype=np.int64)
    row[:len(series)] = series
    row[len(series)] = rank
    total = sum(size.value(one) for one in series) + size.value(rank)
    out = np.zeros((tariff.MAX_AWARDS, 3), dtype=np.int64)
    n = kernel.award_for(row, len(series) + 1, total, rank, rules, out)
    got = [int(out[i, tariff.POINTS]) for i in range(n) if out[i, tariff.POINTS] > 0]
    closed = int(kernel.limit_points(total, rules))
    if closed > 0:
        got.append(closed)
    return tuple(got)


@functools.lru_cache(maxsize=8)
def build(size: Size, plies: int = PLIES):
    """
    Every public state of the first `plies` lays, and the root. Memoized on the key.

    Returned as `(nodes, root)` in a **fixed order**, because anything stored against a node's
    position is silently wrong against a renumbered tree -- it answers every lookup with another
    position's answer.
    """
    nodes: list = []
    seen: dict = {}
    biggest = size.biggest

    def visit(series, count, turn, last, laid, said_go, fresh, line):
        key = (series, count, turn, last, laid, said_go, fresh, line)
        if key in seen:
            return seen[key]
        depth = len(laid[0]) + len(laid[1])
        node = Node(series, count, turn, last, laid, said_go, fresh, line, depth,
                    (holdings(size, len(laid[0])), holdings(size, len(laid[1]))))
        index = len(nodes)
        nodes.append(node)
        seen[key] = index
        if depth >= plies:
            node.leaf = True
            return index

        mine_left = size.kept - len(laid[turn])
        theirs_left = size.kept - len(laid[1 - turn])

        for rank in (range(size.ranks) if mine_left > 0 else ()):
            total = count + size.value(rank)
            if total > size.limit:
                continue
            nxt = list(laid)
            nxt[turn] = nxt[turn] + (rank,)
            node.acts.append(rank)
            took = packing.extend(line, turn, pays(size, series, rank))
            if total == size.limit:
                #: the limit closes the series and the other seat leads a fresh one
                node.kids.append(visit((), 0, 1 - turn, tariff.NOBODY, tuple(nxt), 0, 0, took))
            else:
                node.kids.append(visit(series + (rank,), total, 1 - turn, turn,
                                       tuple(nxt), said_go, 0, took))

        #: **`biggest`, not the court rank.** A seat is stuck only when no card it *holds* fits, so
        #: the threshold is the largest value the deck contains. They agree at the standard size and
        #: differ wherever the deck has fewer ranks than the court, where using the court would
        #: enumerate go nodes no holding can reach.
        if mine_left == 0 or count > size.limit - biggest:
            if theirs_left > 0 and not fresh:
                node.pass_to = visit(series, count, 1 - turn, last, laid, 1, 1, line)
            lead = 0 if last == tariff.NOBODY else 1 - last
            if size.kept - len(laid[lead]) == 0:
                lead = 1 - lead
            if size.kept - len(laid[lead]) > 0:
                #: the go pays whoever laid last, and a reset is where it is paid
                went = line if last == tariff.NOBODY else packing.extend(
                    line, last, (tariff.PER_GO,))
                node.reset_to = visit((), 0, lead, tariff.NOBODY, laid, 0, 0, went)
        return index

    root = visit((), 0, 0, tariff.NOBODY, ((), ()), 0, 0, 0)
    return nodes, root


#: how many go edges can sit between one lay and the next: a pass that hands the turn across, and
#: the reset that closes the series when neither seat can answer it. **Measured at one** at every
#: node of `MINI`, `CRAMPED` and `NARROW` -- a pass leaves `last`, `laid` and the line untouched,
#: which is everything a reset is keyed on, so the two orders of reaching it are one node. The
#: budget is what the edges permit rather than what they produce, and it is what makes a walk that
#: does not arrive a failure instead of a wrong answer
GO_EDGES = 2


def _answers(node: Node, slot: int, onto: int) -> bool:
    """Whether this node is `slot` to act onto a count of `onto`, which is what a lay needs."""
    return node.turn == slot and node.count == onto


def _settle(nodes, at: int, slot: int, onto: int) -> int:
    """
    Follow the go edges from `at` until `slot` is to act onto `onto`, or the window ends.

    **A go is not a lay, so no record can show one.** What a record does show is the count each lay
    went onto, and that is enough to tell the two ways a stuck seat is followed apart: a count the
    node already has means the series carried on and the turn merely passed, and a count of zero
    where the node's is not means a go closed the series and reset it. Both are read off the
    record and neither is re-derived.

    Raising is for a record the tree cannot follow, which is a different thing from the window
    ending -- a leaf's edges are already `BEYOND` and walking off one says so rather than failing.
    """
    taken = 0
    while at != BEYOND and not _answers(nodes[at], slot, onto):
        node = nodes[at]
        if taken == GO_EDGES:
            raise ValueError(f'no go from node {at} reaches seat {slot} laying onto {onto}: '
                             f'it has seat {node.turn} to act onto {node.count}')
        at = node.reset_to if onto == 0 and node.count != 0 else node.pass_to
        taken += 1
    return at


def locate(nodes, root: int, public, slot: int, onto: int) -> int:
    """
    Which node a play has reached, by **replaying its public record** through `build`'s own edges.

    `public` is `rules.play.Play.public` -- `(seat slot, rank, the count it was laid onto)` per
    lay, in order -- and `(slot, onto)` is the seat now asked to act with the count it would lay
    onto. Answers with a node index, or `BEYOND` once the play has left the window.

    **Replayed and not keyed.** A node's key carries `said_go` and `fresh`, which are facts about
    what the rules did rather than about what was laid, so building a key from a record would mean
    restating the go rule beside `build`'s copy of it (§6.5). Following the edges asks the same
    code the same question. version_4 keyed its served head on the lays **sorted** rather than in
    play order, lost 7.3% of its in-window decisions to it, and nothing about the games looked
    wrong -- which is the shape of defect §6.1 exists for.

    **The seat asked for is an argument, because a record stops one go short of the present.** A
    seat that cannot answer the count has passed since the last lay and the record cannot say so.
    version_5 settled that in its bot, performing a second time the walk its `locate` already
    performed internally; here the walk is `_settle` and "which node does this seat act at" is one
    question asked once. It is 7.9% of the decisions in a played hand at `STANDARD`, of which
    three fifths settle onto a node and the rest have left the window.

    A leaf comes back as itself. That is where the play is, and that the head holds no action
    there (§4.1a) is read off `acts` rather than inferred from a sentinel.
    """
    at = root
    for seat, rank, laid_onto in public:
        at = _settle(nodes, at, seat, laid_onto)
        if at == BEYOND:
            return BEYOND
        node = nodes[at]
        if node.leaf or rank not in node.acts:
            return BEYOND
        at = node.kids[node.acts.index(rank)]
    return _settle(nodes, at, slot, onto)


def edges(node: Node):
    """Every child of a node, however reached. One place that knows what an edge is."""
    for child in node.kids:
        if child != BEYOND:
            yield child
    for edge in (node.pass_to, node.reset_to):
        if edge != BEYOND:
            yield edge


def order_of(nodes, root: int) -> list:
    """
    A **parents-first topological order**, with acyclicity asserted rather than assumed.

    The order is the deliverable: a pass over it runs forward for reach and backward for values,
    with no recursion. The tree is a DAG, so a recursive descent visits a node reached by two
    parents twice and updates it between the visits -- which is a correctness fix before it is a
    speed one.
    """
    WHITE, GREY, BLACK = 0, 1, 2
    colour = [WHITE] * len(nodes)
    out: list = []
    stack = [(root, False)]
    while stack:
        index, leaving = stack.pop()
        if leaving:
            colour[index] = BLACK
            out.append(index)
            continue
        if colour[index] == BLACK:
            continue
        if colour[index] == GREY:
            raise ValueError(f'the window has a cycle through node {index}')
        colour[index] = GREY
        stack.append((index, True))
        for child in edges(nodes[index]):
            if colour[child] == WHITE:
                stack.append((child, False))
            elif colour[child] == GREY:
                raise ValueError(f'the window has a cycle through node {child}')
    out.reverse()
    return out


def leaves(nodes) -> tuple:
    """Every node the tail takes over from, in a fixed order."""
    return tuple(i for i, node in enumerate(nodes) if node.leaf)


def cells(nodes) -> int:
    """How many `(pone holding, dealer holding)` pairs the whole window carries."""
    return sum(node.shape[0] * node.shape[1] for node in nodes)


@functools.lru_cache(maxsize=8)
def digest(size: Size, plies: int = PLIES) -> str:
    """
    A stable digest of this enumeration, for a table that indexes it **by position** to be keyed to.

    §6.7 opens on the failure this prevents: a table keyed on positions is silently wrong against a
    renumbered enumeration, because it answers every lookup with another position's answer. A
    filename cannot say which enumeration it was built against; this can.

    Covers every field of every node's key, in order, so adding a node, dropping one, or reordering
    the walk all move the digest.
    """
    nodes, root = build(size, plies)
    width = 2 * size.kept
    rows = np.full((len(nodes), width + 9), -1, dtype=np.int64)
    for at, node in enumerate(nodes):
        rows[at, :len(node.series)] = node.series
        rows[at, width:width + 5] = (node.count, node.turn, node.last, node.said_go, node.fresh)
        rows[at, width + 5] = len(node.laid[0])
        rows[at, width + 6] = len(node.laid[1])
        rows[at, width + 7] = node.line
        rows[at, width + 8] = node.depth
    return artifact.digest_of('window', size, plies, root, rows)
