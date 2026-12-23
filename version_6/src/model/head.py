"""
The head's tables over the window's private axis (DESIGN.md §4.4a, §5.5 of version_5).

A window node carries a matrix of `(pone holding, dealer holding)`, and these are the maps that move
along its edges: which holdings can act at a count, and where a holding goes when a rank is laid.

**Holdings are the `PEGGING` rung**, the rank multiset, which is exact for a play that reads no
suit. A table is shared by every node with the same `(laid, count)`, which is what makes a pass over
42,545 nodes affordable -- there are tens of tables, not tens of thousands.

**A class this deck cannot deal is dead everywhere.** `indexing.holdings` reports those, and at a
reduced size there are many: four cards of one rank is a class of the index space and not a holding
when the deck has two suits. They are carried in the axis, so `supports` drops them like any other
inadmissible class rather than leaving them to be reached.

`supports` is §4.4a's measurement: the admissibility mask propagated forward through the DAG and
**unioned** where a node is reached twice, which is the support `reach` and `value` would be sized
to. The union is what makes this free -- no node splits -- and is also why the saving is smaller
than a per-path support would give.
"""
import functools

import numpy as np

from version_6.src.jit import awards as tariff
from version_6.src.jit import indexing
from version_6.src.jit import play as kernel
from version_6.src.model import window
from version_6.src.rules import cards
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import Size



@functools.lru_cache(maxsize=64)
def ranks_of(size: Size, laid: int) -> tuple:
    """
    Every `PEGGING` class of a seat that has laid `laid` cards, as its rank multiset.

    Read off `indexing.holdings` rather than enumerated again, so the order here *is* the rung's
    order by construction. `None` marks a class this deck cannot deal.
    """
    held = size.kept - laid
    return tuple(None if holding is None else cards.ranks_in(holding, size)
                 for holding in indexing.holdings(size, indexing.PEGGING, held))


def _frozen(got) -> np.ndarray:
    """A cached array made read-only: a shared array a caller wrote into is a silent corruption."""
    got.flags.writeable = False
    return got


@functools.lru_cache(maxsize=64)
def dealable(size: Size, laid: int) -> np.ndarray:
    """
    Which classes this deck can actually deal. **The support before any history narrows it.**

    Separate from the floors because it is a property of the deck rather than of the play: nothing
    a seat does makes four of a rank dealable from two suits.
    """
    return _frozen(np.array([holding is not None for holding in ranks_of(size, laid)], dtype=bool))


@functools.lru_cache(maxsize=256)
def can_act(size: Size, laid: int, count: int) -> np.ndarray:
    """
    Whether each holding has a card that fits under the limit. **The go mask.**

    `jit/play.fits` decides, because §6.5 asks that the limit be stated once -- the mask the head
    branches on and the test the kernel applies to a lay have to agree or the head plans a go the
    kernel will not take.
    """
    rules = tariff.rules_of(size)
    return _frozen(np.array([holding is not None
                             and any(kernel.fits(count, rank, rules) for rank in holding)
                             for holding in ranks_of(size, laid)], dtype=bool))


@functools.lru_cache(maxsize=512)
def descend(size: Size, laid: int, rank: int) -> np.ndarray:
    """
    `holding -> the holding left after laying `rank``, or `-1` where it holds none.

    The `-1` is what a legality mask reads: a holding that cannot play a rank has no edge for it,
    and giving it one would let a strategy put weight on a card the seat does not hold.

    Re-indexed through `indexing.index_of` rather than by subtracting from the index arithmetic,
    which keeps this correct for free when a rung's layout changes.
    """
    held = size.kept - laid
    out = np.full(indexing.count(size, indexing.PEGGING, held), -1, dtype=np.int64)
    for at, cards in enumerate(indexing.holdings(size, indexing.PEGGING, held)):
        if cards is None:
            continue
        #: **one card of the rank leaves, not every card of it.** A seat holding a pair still holds
        #: one after laying it, and dropping both would make the pair unreachable at the next ply
        gone = next((i for i, card in enumerate(cards) if card // size.suits == rank), -1)
        if gone >= 0:
            rest = cards[:gone] + cards[gone + 1:]
            out[at] = indexing.index_of(size, indexing.PEGGING, rest)
    return _frozen(out)


@functools.lru_cache(maxsize=None)
def ascent(size: Size, ranks: tuple) -> np.ndarray:
    """
    `the holding left after laying `ranks` -> the holding it was dealt`, per `PEGGING` class.

    `descend` run backwards, and built by running it forwards rather than by inverting the index
    arithmetic: a seat only ever loses cards, so a holding plus the ranks it has laid names
    exactly one deal, and composing the descents is the one definition that cannot drift from
    them. `-1` where no deal reaches the holding with those lays.

    What §4.3j's spread is keyed by. A leaf's classes are over the cards still held, and a
    discard asks about the cards that were dealt, so somewhere the two have to be related -- and
    the relation is a function, which is what makes the spread a per-deal object at all.
    """
    small = indexing.count(size, indexing.PEGGING, size.kept - len(ranks))
    out = np.full(small, -1, dtype=np.int64)
    for root in range(indexing.count(size, indexing.PEGGING, size.kept)):
        here = root
        for at, rank in enumerate(ranks):
            here = descend(size, at, rank)[here]
            if here < 0:
                break
        if here >= 0:
            if out[here] >= 0:
                raise ValueError(f'classes {out[here]} and {root} both lay {ranks} into {here}')
            out[here] = root
    return _frozen(out)


def supports(size: Size, plies: int = window.PLIES) -> list:
    """
    §4.4a's admissibility mask, propagated forward through the window and unioned at merges.

    Follows the edges a reach pass follows, and for the same reason: a lay moves the acting seat's
    holdings through `descend` and leaves the opponent's alone; a go edge masks the acting seat to
    those that are stuck and the opponent to those that can or cannot answer.

    Booleans rather than mass, and **union rather than sum** where a node is reached twice, because
    a holding that one path admits is a holding the node has to be able to hold.
    """
    nodes, root = window.build(size, plies)
    order = window.order_of(nodes, root)
    out = [[np.zeros(node.shape[0], dtype=bool), np.zeros(node.shape[1], dtype=bool)]
           for node in nodes]
    for seat in (PONE, DEALER):
        out[root][seat] |= dealable(size, 0)

    for index in order:
        node = nodes[index]
        here = out[index]
        mine, theirs = node.turn, 1 - node.turn
        laid_mine, laid_theirs = len(node.laid[mine]), len(node.laid[theirs])

        for slot, child in enumerate(node.kids):
            if child == window.BEYOND:
                continue
            step = descend(size, laid_mine, node.acts[slot])
            moved = (step >= 0) & here[mine]
            out[child][mine][step[moved]] = True
            out[child][theirs] |= here[theirs]

        stuck = ~can_act(size, laid_mine, node.count)
        if stuck.any():
            other = can_act(size, laid_theirs, node.count)
            for edge, mask in ((node.pass_to, other), (node.reset_to, ~other)):
                if edge == window.BEYOND:
                    continue
                out[edge][mine] |= here[mine] & stuck
                out[edge][theirs] |= here[theirs] & mask
    return out


def saving(size: Size, plies: int = window.PLIES) -> dict:
    """
    What §4.4a's compaction is worth over the whole window, by cells and by axis entries.

    Cells are what the boundary allocates, so the cell row is the one a memory decision reads.
    """
    nodes, _ = window.build(size, plies)
    got = supports(size, plies)
    totals = {'cells': [0, 0], 'axis': [0, 0]}
    by_depth: dict = {}
    for index, node in enumerate(nodes):
        rows, cols = node.shape
        alive = int(got[index][PONE].sum()), int(got[index][DEALER].sum())
        totals['cells'][0] += alive[0] * alive[1]
        totals['cells'][1] += rows * cols
        totals['axis'][0] += alive[0] + alive[1]
        totals['axis'][1] += rows + cols
        seen = by_depth.setdefault(node.depth, [0, 0, 0])
        seen[0] += alive[0] * alive[1]
        seen[1] += rows * cols
        seen[2] += 1
    return {'cells': tuple(totals['cells']), 'axis': tuple(totals['axis']), 'by_depth': by_depth}
