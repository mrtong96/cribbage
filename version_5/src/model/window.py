"""
The public states plies 1-4 can reach, and the order a pass walks them in (DESIGN.md §5.5, §6.6).

§5.5 solves the window exactly by CFR over a public tree. This module is the tree and nothing else:
it knows the rules of the play and the shape of a holding, and it knows nothing about values,
strategies or solvers.

**A public state, not an information set.** What is public after `k` lays is the series, the count,
whose turn it is, what each seat has laid and whether a go is outstanding. What is *private* is each
seat's holding, and that is the axis a node carries as a matrix rather than as a branch.

**The go is a mask, not a public branch** (§5.5). Whether a seat can act depends on the cards it
holds, so at one node some holdings lay and some pass -- that cannot be an edge in a public tree. It
is a `legal` mask over holdings, and a `pass_to` edge taken by the holdings the mask excludes. Two
plies never meet this: after one lay the count is at most `court`, so every holding answers. Four
plies reach thirty, where a seat holding no ace is stuck -- which is why cutting at four is a
different problem from cutting at two.

**Nodes are routes, not positions.** Two paths that reach the same count by laying different cards
leave their seats holding different cards, so they are different nodes even where they share a
shape. That is what makes `laid` part of a node's identity.

**`fresh` exists to keep the tree acyclic.** A pass flips the turn without laying a card, so two
passes in a row would return the public state to itself and the "tree" would have a cycle. It cannot
happen in the game -- the second seat passed only because the first could answer -- and the flag is
what tells the enumeration that, rather than leaving the walk to discover it by not terminating.

**The linearization is the deliverable, not an optimization** (§6.6). `order_of` returns a
parents-first topological order and *asserts* acyclicity, and §6.6 records why that is a correctness
fix first: under regret matching a recursive descent visits a node reached by two parents twice and
updates its regret between the visits, so the second visit reads a strategy the same iteration
already moved.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from functools import lru_cache
from math import comb

import numpy as np

from version_5.src.jit import play as kernel
from version_5.src.rules.size import Size

#: how many lays the window covers (§5.5's cost boundary, not a modelling claim)
PLIES = 4

#: a node with no child on an action -- the action leaves the window
BEYOND = -1


@dataclass(slots=True)
class Node:
    """One public state, with the private axis carried as a shape rather than as branches."""

    series: tuple[int, ...]
    count: int
    turn: int
    #: who laid the most recent card. **Public and load-bearing**: `jit.play` awards the go, the
    #: limit and the last card to `state[LAST]`, so two routes that agree on everything else and
    #: disagree on this pay a different seat
    last: int
    laid: tuple[tuple[int, ...], tuple[int, ...]]
    said_go: int
    #: a pass just happened with nothing laid since. Not `said_go`, which survives a lay
    fresh: int
    depth: int
    #: `(pone holdings, dealer holdings)` -- the matrix this node carries
    shape: tuple[int, int]
    #: ranks that fit under the limit here. Public: it depends on the count, not on any holding
    acts: list[int] = field(default_factory=list)
    kids: list[int] = field(default_factory=list)
    #: where a holding that cannot act goes when the *opponent* can still answer: the turn passes
    #: back and the series continues
    pass_to: int = BEYOND
    #: where it goes when **neither** seat can answer: the go is awarded to `last` and the series
    #: resets. A separate edge because it scores and `pass_to` does not
    reset_to: int = BEYOND
    #: set once the node is past the window: it is valued by the tail, not solved
    leaf: bool = False

    def key(self):
        return (self.series, self.count, self.turn, self.last, self.laid, self.said_go, self.fresh)


def holdings(size: Size, laid: int) -> int:
    """How many distinct holdings a seat that has laid `laid` cards can have."""
    return comb(size.ranks + (size.kept - laid) - 1, size.kept - laid)


def build(size: Size, plies: int = PLIES):
    """
    Enumerate the window, returning `(nodes, root)`.

    Breadth is bounded by the count, not by the rank count alone: a rank that would carry the total
    past the limit is not an action here, so the tree narrows as the count climbs. That is the same
    bound `jit.play.fits` applies, read through `Size` rather than through a rules array, because
    this runs once and is not walked.
    """
    nodes: list[Node] = []
    seen: dict = {}
    biggest = size.value(size.ranks - 1)

    def visit(series, count, turn, last, laid, said_go, fresh) -> int:
        node = Node(series, count, turn, last, laid, said_go, fresh, len(laid[0]) + len(laid[1]),
                    (holdings(size, len(laid[0])), holdings(size, len(laid[1]))))
        got = seen.get(node.key())
        if got is not None:
            return got

        index = len(nodes)
        seen[node.key()] = index
        nodes.append(node)

        if node.depth >= plies:
            node.leaf = True
            return index

        # A seat holds `kept` cards and no more. Without this guard the go edges let one seat lay
        # again and again -- the enumeration walks past an empty hand and asks for a holding of
        # negative size. It cannot fire at the standard size, where the window is four plies and a
        # seat holds four, which is exactly why it went unnoticed until a smaller keep was tried.
        mine_left = size.kept - len(laid[turn])
        theirs_left = size.kept - len(laid[1 - turn])

        for rank in range(size.ranks) if mine_left > 0 else ():
            total = count + size.value(rank)
            if total > size.limit:
                continue
            nxt = list(laid)
            nxt[turn] = nxt[turn] + (rank,)
            node.acts.append(rank)
            if total == size.limit:
                # the limit pays two to the layer and closes the series; the other seat leads, and
                # nobody has laid into the fresh series yet (`jit.play._reset`)
                node.kids.append(visit((), 0, 1 - turn, kernel.NOBODY, tuple(nxt), 0, 0))
            else:
                node.kids.append(visit(series + (rank,), total, 1 - turn, turn,
                                       tuple(nxt), said_go, 0))

        # Two ways a seat that cannot act continues, and they are different states because one of
        # them scores. `jit.play._close_if_over` decides between them on the *opponent's* holding,
        # which is private -- so both edges exist here and the mask picks.
        #
        # `biggest` is the largest card value, not `size.court`: a seat is stuck only when no card
        # it holds fits, so the threshold is the value of the largest card the deck contains. They
        # are the same at the standard size and differ wherever the deck has fewer ranks than the
        # court -- using `court` there would enumerate go nodes no holding can ever reach.
        # A seat with no cards left cannot act either, and that is not the same as being stuck: it
        # needs no count for it to happen.
        if mine_left == 0 or count > size.limit - biggest:
            if theirs_left > 0 and not fresh:
                # the opponent can still answer: the turn passes back, nothing is awarded
                node.pass_to = visit(series, count, 1 - turn, last, laid, 1, 1)
            # neither can answer: the go goes to whoever laid last, and the series resets to the
            # seat that did not lay it -- or to the other, if that seat has run out
            lead = 0 if last == kernel.NOBODY else 1 - last
            if size.kept - len(laid[lead]) == 0:
                lead = 1 - lead
            if size.kept - len(laid[lead]) > 0:
                node.reset_to = visit((), 0, lead, kernel.NOBODY, laid, 0, 0)

        return index

    root = visit((), 0, 0, kernel.NOBODY, ((), ()), 0, 0)
    return nodes, root


@lru_cache(maxsize=None)
def identity(size: Size, plies: int = PLIES) -> str:
    """
    A digest of this window's **enumeration**, not merely its shape.

    Anything stored against node positions -- a solved play, above all -- is silently wrong if the
    tree is renumbered: it answers every lookup with another position's move, and §6.7 opens on
    exactly that failure. `plies` alone would not catch it, because a change to `build`'s own
    ordering leaves the depth untouched, so this hashes the keys in the order `build` produces them.

    Cached, because it is a constant of the size and the depth and a caller asks once a board.
    """
    nodes, root = build(size, plies)
    return hashlib.sha256(
        repr((root, [node.key() for node in nodes])).encode()).hexdigest()[:32]


def edges(node: Node):
    """Every child of a node, however reached. One place that knows what an edge is."""
    for child in node.kids:
        if child != BEYOND:
            yield child
    for edge in (node.pass_to, node.reset_to):
        if edge != BEYOND:
            yield edge


def order_of(nodes, root: int) -> list[int]:
    """
    A **parents-first topological order**, with acyclicity asserted rather than assumed (§6.6).

    The order is the deliverable. A pass over it runs forward for strategies and reach and backward
    for values and regrets, with no recursion and no container in the inner loop -- and §6.6 records
    that this is a *correctness* fix before it is a speed one: the tree is a DAG, so a recursive
    descent visits a node reached by two parents twice and updates its regret between the visits,
    leaving the second visit reading a strategy the same iteration already moved.

    Depth-first with an explicit colour, so a cycle is found and named rather than overflowing a
    stack: white unvisited, grey on the current path, black finished.
    """
    white, grey, black = 0, 1, 2
    colour = [white] * len(nodes)
    out: list[int] = []
    stack = [(root, False)]

    while stack:
        index, closing = stack.pop()
        if closing:
            colour[index] = black
            out.append(index)
            continue
        if colour[index] == black:
            continue
        if colour[index] == grey:
            raise ValueError(
                f'the window is cyclic at node {index} ({nodes[index].key()}), which means a '
                f'public state can reach itself -- check `fresh`, which exists to prevent exactly '
                f'a pass following a pass')
        colour[index] = grey
        stack.append((index, True))
        for child in edges(nodes[index]):
            if colour[child] != black:
                stack.append((child, False))

    out.reverse()
    return out


def check_order(nodes, order: list[int]) -> None:
    """
    Verify the order is what a flat pass needs: every parent before every child, and complete.

    Stated as a check rather than trusted because the whole of §6.6's argument rests on it. A pass
    over a *nearly* topological order produces values that are almost right, every iteration, with
    nothing raising.
    """
    at = {node: i for i, node in enumerate(order)}
    if len(at) != len(nodes):
        missing = set(range(len(nodes))) - set(at)
        raise ValueError(f'{len(missing)} nodes are not in the order, starting at {min(missing)}')
    for index, node in enumerate(nodes):
        for child in edges(node):
            if at[index] >= at[child]:
                raise ValueError(
                    f'node {index} sits at {at[index]} and its child {child} at {at[child]}: '
                    f'a backward pass would read the child before it was written')


def summary(nodes) -> str:
    """A line per depth, for a reader sizing the problem before solving it."""
    by_depth: dict[int, int] = {}
    cells = 0
    for node in nodes:
        by_depth[node.depth] = by_depth.get(node.depth, 0) + 1
        cells += node.shape[0] * node.shape[1]
    parts = ', '.join(f'depth {d} {n:,}' for d, n in sorted(by_depth.items()))
    return f'{len(nodes):,} nodes ({parts}); {cells:,} matrix cells'


def locate(nodes, root: int, public) -> int:
    """
    Which node a play has reached, by **replaying its public record** through these edges (§6.1).

    `public` is `rules.play.Play.public`: `(seat slot, rank, the count it was laid onto)` per lay, in
    order. Returns the node index, or `BEYOND` once the play has left the window.

    **Replayed rather than keyed.** A node's key carries `said_go` and `fresh`, which are facts about
    what the *rules* did rather than about what was laid, so computing a key from the record would
    mean restating the go rule beside `build`'s copy of it -- §6.5's failure, in the one place §6.1
    says version_4 actually fell over: its served head keyed on something the served form could not
    reconstruct. Following the edges `build` already made asks the same code the same question.

    The count laid onto is what distinguishes the two ways a stuck seat continues. If it matches the
    node's own count the series carried on and the turn merely passed; if it is zero where the node's
    is not, a go closed the series and reset it. Both are read off the record, neither is re-derived.
    """
    at = root
    for slot, rank, onto in public:
        for _ in range(2):                      # at most one pass precedes any single lay
            if at == BEYOND or (nodes[at].turn == slot and nodes[at].count == onto):
                break
            node = nodes[at]
            at = node.reset_to if onto == 0 and node.count != 0 else node.pass_to
        if at == BEYOND:
            return BEYOND
        node = nodes[at]
        if node.turn != slot or node.count != onto:
            raise ValueError(
                f'the record reaches a lay of rank {rank} onto {onto} by seat {slot}, which node '
                f'{at} cannot answer: it has seat {node.turn} to act onto {node.count}')
        if node.leaf or rank not in node.acts:
            return BEYOND
        at = node.kids[node.acts.index(rank)]
    return at


def award_of(size: Size, series: tuple[int, ...], rank: int) -> int:
    """
    What laying `rank` onto `series` scores, through the kernel that plays it (§6.5).

    Public: a fifteen, a pair and a run all read the series and the card, never a holding. The limit
    is folded in here for the same reason `jit.play` folds it into one branch -- it pays two
    *instead of* the go's one, and separating them is how a caller over-awards.
    """
    total = sum(size.value(r) for r in series) + size.value(rank)
    extended = np.array(list(series) + [rank], dtype=np.int64)
    points = kernel.PER_FIFTEEN if total == size.fifteen else 0
    points += int(kernel.pair_points(extended, len(extended) - 1, rank))
    points += int(kernel.run_points(extended, len(extended)))
    if total == size.limit:
        points += kernel.PER_LIMIT
    return points


def awards(nodes, root: int, size: Size):
    """
    What each node has already scored on the way to it, in order: `(totals, ladders)`.

    `totals[i]` is `(pone, dealer)` points and `ladders[i][a]` is the dealer's total at the moment
    the pone first reached `a` -- the same representation `jit/leaf.py` compiles, for the part of the
    hand the window covers. A board-aware leaf composes its own ladder onto this one.

    **Well defined only because a node's key determines its award history**, which is not obvious and
    is therefore checked rather than assumed: two routes to one node lay the same ranks into the same
    series at the same counts, so they score the same. Verified at every node, because the whole of
    §5.1's objective parameter rests on it -- an objective that is not linear in points cannot have
    the awards added to its value on the way up, so the *leaf* has to know them, and it can only know
    them if the node fixes them.

    Raises if a node is ever reached two ways with different totals. That would mean the board-aware
    leaf is ill-defined at this size and the window needs award-augmented keys, which is a far larger
    object than this one.
    """
    width = 2 + kernel.PER_LIMIT * 2 * size.kept
    totals = np.zeros((len(nodes), 2), dtype=np.int64)
    ladders = np.zeros((len(nodes), width), dtype=np.int64)
    seen = [False] * len(nodes)
    stack = [(root, 0, 0, np.zeros(width, dtype=np.int64))]

    while stack:
        at, pone, dealer, ladder = stack.pop()
        if seen[at]:
            if (int(totals[at, 0]), int(totals[at, 1])) != (pone, dealer):
                raise ValueError(
                    f'node {at} is reached with {(pone, dealer)} and with {tuple(totals[at])}, so '
                    f'its award history is not fixed by its key -- a board-aware leaf cannot be '
                    f'defined here (§5.6)')
            continue
        seen[at] = True
        totals[at] = (pone, dealer)
        ladders[at] = ladder
        node = nodes[at]
        if node.leaf:
            continue

        def carry(points, to_pone):
            """One award appended, as new totals and a new ladder."""
            got = ladder.copy()
            if to_pone:
                for a in range(pone + 1, min(pone + points, width - 1) + 1):
                    got[a] = dealer
                return pone + points, dealer, got
            return pone, dealer + points, got

        for slot, rank in enumerate(node.acts):
            stack.append((node.kids[slot], *carry(award_of(size, node.series, rank),
                                                  node.turn == 0)))
        for edge in (node.pass_to, node.reset_to):
            if edge == BEYOND:
                continue
            # a go is awarded at the *edge*, to whoever laid last, so it belongs to the child's
            # history exactly as a lay's points do
            paid = 0 if edge == node.pass_to or node.last < 0 else kernel.PER_GO
            stack.append((edge, *carry(paid, node.last == 0)))
    return totals, ladders


def leaf_units(nodes, root: int, size: Size) -> list[tuple[tuple, list[int]]]:
    """
    Leaves grouped by what makes their cells identical: `[(key, [leaf index, ...]), ...]`.

    A leaf's cell is the play's outcome from here, so it is fixed by the four resume fields and by
    what has already been awarded -- not by what each seat laid, which changes only the show. Two
    leaves sharing that key ask the same questions of the continuation, and at the standard size
    38,485 leaves carry 25,314 distinct keys.

    **The order is by first leaf index**, which `build` fixes, because callers name a range of these
    groups and must enumerate them identically to mean the same range. Takes the caller's own
    `nodes` for the same reason `awards` does: the indices returned are into that list, and
    rebuilding one here would make them indices into a different object that happens to match.

    `boundary.Unit` is this grouping with the shapes attached, and `head.Head._value_leaves` walks
    it so that a unit's leaves are valued together -- the cell memo in `board._cells_for` holds one
    unit, so visiting them apart collects none of the reuse.
    """
    totals, ladders = awards(nodes, root, size)

    seen: dict = {}
    for at, node in enumerate(nodes):
        if not node.leaf:
            continue
        key = (node.series, node.count, node.turn, node.last,
               (int(totals[at, 0]), int(totals[at, 1])),
               tuple(int(x) for x in ladders[at]))
        seen.setdefault(key, []).append(at)
    return sorted(seen.items(), key=lambda pair: pair[1][0])
