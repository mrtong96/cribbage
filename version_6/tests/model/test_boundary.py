"""
The seam between the window and the compiled sweep (M9, DESIGN.md §4.1).

**The claim is the frame.** The kernels answer in the mover's frame and the head reads one frame
everywhere, so a leaf whose node is the dealer's comes back transposed. Getting that backwards is
invisible in a shape check whenever the matrix is square, so it is checked against `model/ply5.py`
with the pone holding the row class and the dealer the column.

**A leaf node's `turn` is the nominal one, not necessarily who moves.** The window alternates the
turn on every lay and models a pass as an edge, and a leaf has no edges because the tail takes over
there. So a `(2, 2)` leaf always carries `turn == 0` while the dealer may still be the first to
actually play -- whenever the pone's holding cannot reach the count. That is not an orientation
question but the kernel's stranded-row path, and it has its own case below.
"""
import random

import numpy as np
import pytest

from version_6.src.jit import indexing, sweep
from version_6.src.model import belief, boundary, decision, ply5, ply6, solver, window
from version_6.src.rules import cards
from version_6.src.rules.play import Play
from version_6.src.rules.seats import Seat
from version_6.src.rules.size import STANDARD as S, Size

ONE, TWO, THREE = sweep.tables_of(S)
BY_HELD = {1: ONE, 2: TWO, 3: THREE}
SEATS = (Seat.PONE, Seat.DEALER)


@pytest.fixture(scope='module')
def built():
    nodes, _ = window.build(S, 5)
    return nodes, window.leaves(nodes), boundary.room_for(S), boundary.flat_weights(S)


def held_for(ranks, base, step):
    """Cards of these ranks, taking suits from one end exactly as `jit/sweep._deal` does."""
    out, seen = [], {}
    for rank in ranks:
        k = seen.get(int(rank), 0)
        seen[int(rank)] = k + 1
        out.append(int(rank) * S.suits + base + step * k)
    return tuple(out)


def class_of(ranks) -> int:
    """The `PEGGING` class of a rank multiset, found in the ladder's own order."""
    table = BY_HELD[len(ranks)]
    return next(i for i, row in enumerate(table.tolist()) if sorted(row) == sorted(ranks))


def under_weights(weights):
    """The two policies `model/ply5.py` needs, driven by the weights handed in."""
    byhold = {0: np.ones(1)}
    for held, row in enumerate(weights):
        byhold[held] = row
    source = lambda st: belief.over_classes(        # noqa: E731 - one expression, read in place
        st, st.opponent_cards, weights=byhold[st.opponent_cards], name=('fixed', st.opponent_cards))
    six = decision.Policy(ply6.below, source)
    return decision.Policy(ply5.below_for(six), source), six


def python_cell(node, pone_class, dealer_class, weights):
    """
    The hand's pegging differential with the **pone** holding `pone_class` and the **dealer**
    `dealer_class` -- the tail the model walks, plus what the node says was already paid.

    `values_at` answers in utility over the whole hand's pegging (§4.3a), so a comparison that
    forgot the prefix would be off by a constant per node and would look like a solver bug.
    """
    held = boundary.held_at(S, node)
    pone = held_for(BY_HELD[held[0]][pone_class], 0, 1)
    dealer = held_for(BY_HELD[held[1]][dealer_class], S.suits - 1, -1)
    five, six = under_weights(weights)
    live = Play.resume(pone, dealer, S, laid=node.series, turn=SEATS[node.turn],
                       last=None if node.last < 0 else SEATS[node.last])
    tail = ply5.value_under_policy(
        live, ply5.Context(kept=(pone, dealer), starter=None), six, five)
    return tail + node.paid[0] - node.paid[1]


def test_the_window_presents_exactly_three_leaf_shapes(built):
    """Three cards remain, so one seat always holds at most one and never chooses (§4.1a)."""
    nodes, leaves, _, _ = built
    assert {nodes[i].shape for i in leaves} == {(91, 13), (13, 91), (1, 455)}
    for i in leaves:
        held = boundary.held_at(S, nodes[i])
        assert sum(held) == sweep.TAIL_CARDS and min(held) <= 1


def test_a_leaf_node_carries_the_nominal_turn_and_not_who_moves(built):
    """
    The window alternates the turn on every lay and models a pass as an *edge*; a leaf has no
    edges, because the tail takes over there. So a node's `turn` is the nominal one, and a seat
    that cannot reach the count passes instead -- which `test_the_dealer_moving_first` shows.

    Pinned because the orientation depends on `turn` and nothing else.
    """
    nodes, leaves, _, _ = built
    for i in leaves:
        held = boundary.held_at(S, nodes[i])
        assert nodes[i].shape == (
            indexing.count(S, indexing.PEGGING, held[0]),
            indexing.count(S, indexing.PEGGING, held[1]))


def test_the_dealer_moving_first_where_the_node_says_the_pone(built):
    """
    Pone `TC 7C KC QC` against dealer `JD AD AH AS`: ten, jack, seven, ace leaves the count at 28,
    where the pone holds two tens and can do nothing. It passes, the dealer plays an ace to 29, and
    the pone still cannot move -- so the **dealer** opens the tail at a leaf whose node reads
    `turn == 0`.

    The case the frame does not cover and the kernel's stranded-row path does, so it is checked as
    a value and not as a shape.
    """
    nodes, leaves, room, weights = built
    live = Play(cards.hand('TC 7C KC QC', S), cards.hand('JD AD AH AS', S), S)
    for name in ('TC', 'JD', '7C', 'AD', 'AH'):
        live.settle()
        live.lay(cards.parse(name, S))
    live.settle()
    assert live.total == 29 and not live.legal(Seat.PONE) and live.turn is Seat.DEALER

    index = next(i for i in leaves if nodes[i].series == live.laid
                 and nodes[i].count == live.total and nodes[i].shape == (91, 13))
    node = nodes[index]
    assert node.turn == 0, 'the node still reads the pone, and the dealer moves anyway'

    got = boundary.values_at(S, node, weights, room)
    pone, dealer = class_of([11, 12]), class_of([0])
    assert float(got[pone, dealer]) == pytest.approx(python_cell(node, pone, dealer, weights))


def test_a_leaf_matrix_is_shaped_like_the_node_that_carries_it(built):
    """What the head allocates by, so a mismatch would be read happily by whatever allocated it."""
    nodes, leaves, room, weights = built
    rng = random.Random(0)
    for index in rng.sample(list(leaves), 6) + [leaves[0]]:
        got = boundary.values_at(S, nodes[index], weights, room)
        assert got.shape == nodes[index].shape
        assert boundary.cells_at(S, nodes[index]) == got.size


@pytest.mark.parametrize('holds', [2, 1])
def test_the_matrix_is_in_the_head_s_frame(built, holds):
    """
    `[pone class][dealer class]`, checked against the model that knows which seat holds what.

    Both shapes, because the transpose runs on exactly one of them: the kernel answers in the
    mover's frame, so a leaf whose node is the dealer's is not already in the head's.
    """
    nodes, leaves, room, weights = built
    pool = [i for i in leaves
            if S.kept - len(nodes[i].laid[nodes[i].turn]) == holds and nodes[i].shape[1] > 1]
    rng = random.Random(7 if holds == 2 else 8)
    for index in rng.sample(pool, 2):
        node = nodes[index]
        got = boundary.values_at(S, node, weights, room)
        for _ in range(4):
            p, d = rng.randrange(node.shape[0]), rng.randrange(node.shape[1])
            assert int(got[p, d]) == int(python_cell(node, p, d, weights)), \
                f'node {index} count {node.count} cell ({p},{d})'


def test_a_one_card_belief_is_indexed_by_rank_and_by_class_alike():
    """
    `five_matrix` takes one distribution, `w_one`, and its rows read it by class while the lay loop
    reaches it by rank. The two agree only because a one-card class *is* its rank, which holds at
    every size but is an identity of the `PEGGING` rung rather than an arithmetic fact.
    """
    assert [int(ONE[i, 0]) for i in range(ONE.shape[0])] == list(range(S.ranks))
    assert indexing.count(S, indexing.PEGGING, 1) == S.ranks


def test_the_placeholder_weights_are_uniform_and_sized_by_holding():
    """Named a placeholder because §2.3 measured what a uniform prior costs: 5.4 rating points."""
    got = boundary.flat_weights(S)
    assert len(got) == S.kept + 1
    for held, row in enumerate(got):
        assert row.shape == (indexing.count(S, indexing.PEGGING, held),)
        assert np.array_equal(row, np.ones_like(row))


def test_a_node_that_is_not_a_three_card_boundary_is_refused(built):
    """
    A matrix of the wrong shape would be read happily, so this raises instead of guessing.

    **Against `sweep.TAIL_CARDS` and not against `kept - 1`**, which is what it used to say.
    Those agree only at `kept == 4`, so the old form admitted every other hand size -- exactly
    the ones it was written to refuse.
    """
    nodes, _, room, weights = built
    root = next(n for n in nodes if n.depth == 0)
    with pytest.raises(ValueError, match='not 3'):
        boundary.values_at(S, root, weights, room)


@pytest.mark.parametrize('kept, plies', [(3, 4), (2, 3), (2, 4)])
def test_the_compiled_boundary_refuses_a_tail_it_has_no_store_for(kept, plies):
    """
    **The same rule on the path that ships**, which had no check at all (§4.3n).

    `Tabulated` keys three stores on the acting seat's count alone, and that identifies the
    split only while the two seats sum to `TAIL_CARDS` -- `(2,1)`, `(1,2)` and `(3,0)`. A
    two-card tail is `(1,1)` and a one-card tail is `(1,0)`; both report `holds == 1` and were
    read out of the store built for `(1,2)`, whose opponent axis is sized for two-card classes.

    Nothing raised and nothing went out of bounds: the solve converged, reported a duality gap
    near zero, and was wrong. At `TINY` it returned +28.9 where the enumeration says -3.

    The **window** builds at these sizes and is not what is at fault; it is the boundary that
    has no store for the tail they leave.
    """
    size = Size(ranks=5, suits=4, dealt=kept + 2, kept=kept, jack=None)
    layout = solver.Layout(size, plies)
    assert layout.nodes, 'the window itself is fine; the boundary is what cannot take it'
    with pytest.raises(ValueError, match='has no store for'):
        boundary.Tabulated(layout)


def test_the_sweep_covers_every_leaf_in_the_window_s_order(built):
    """The order is the deliverable: anything stored by position is wrong against a renumbering."""
    nodes, leaves, room, weights = built
    seen = []
    for index, got in boundary.sweep_leaves(S, weights, room=room):
        seen.append(index)
        assert got.shape == nodes[index].shape
        if len(seen) == 40:
            break
    assert seen == list(leaves[:40])


def test_the_boundary_is_the_size_it_is_measured_at(built):
    """
    784,676,347 values at the five-ply seam, against 306,954,193 at the retired four-ply one.

    2.6x raw, and §4.1a measures it at 1.03x once dedupe and §4.4a's compaction have run -- which
    is why moving a ply deeper was free on the leaf values.
    """
    nodes, leaves, _, _ = built
    assert sum(boundary.cells_at(S, nodes[i]) for i in leaves) == 784_676_347
