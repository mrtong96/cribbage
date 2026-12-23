"""
The public window, and its linearization (DESIGN.md §5.5, §6.6).

Half of M10's acceptance is that **the DAG is linearized and the pass is not recursive**. The order
is the deliverable, so it is what gets asserted: parents-first, complete, and acyclic -- and §6.6
records why that is a correctness fix before it is a speed one. Under regret matching, a recursive
descent visits a node reached by two parents twice and updates its regret between the visits, so the
second visit reads a strategy the same iteration already moved.

The other thing checked here is that the window **describes the game the kernel plays**. A tree that
is internally consistent and wrong about the rules produces a solve for a game nobody plays, and
nothing downstream reports it -- so real hands are walked through `jit.play` and every public state
they reach is required to exist as a node.
"""
import numpy as np
import pytest

from version_5.src.jit import dealing, play as kernel
from version_5.src.model import window
from version_5.src.rules.size import MINI, NARROW, STANDARD, Size


def built(size):
    nodes, root = window.build(size)
    return nodes, root, window.order_of(nodes, root)


# --- M10's acceptance: the order ------------------------------------------------------------------

@pytest.mark.parametrize('size', [MINI, NARROW, STANDARD], ids=['mini', 'narrow', 'standard'])
def test_the_order_is_parents_first_and_complete(size):
    """
    What a flat pass needs. `check_order` raises rather than returning a verdict, because a pass
    over a *nearly* topological order produces values that are almost right every iteration with
    nothing raising.
    """
    nodes, root, order = built(size)
    window.check_order(nodes, order)
    assert len(order) == len(nodes)
    assert order[0] == root, 'the root has no parent, so it comes first'


@pytest.mark.parametrize('size', [MINI, NARROW, STANDARD], ids=['mini', 'narrow', 'standard'])
def test_every_edge_runs_forward_in_the_order(size):
    nodes, _, order = built(size)
    at = {node: i for i, node in enumerate(order)}
    for index, node in enumerate(nodes):
        for child in window.edges(node):
            assert at[index] < at[child], f'node {index} is not before its child {child}'


def test_a_cycle_is_named_rather_than_overflowing_the_stack():
    """
    `fresh` is what keeps the tree acyclic, so removing it must be caught. Stated as a test because
    the failure without it is a hang, and a hang in a sweep worker is what §6.8 records version_4
    losing two runs to.
    """
    nodes, root, _ = built(NARROW)
    looped = nodes[root]
    looped.pass_to = root                       # a node that reaches itself
    with pytest.raises(ValueError, match='cyclic'):
        window.order_of(nodes, root)


def test_an_incomplete_order_is_refused():
    nodes, root, order = built(MINI)
    with pytest.raises(ValueError, match='not in the order'):
        window.check_order(nodes, order[:-1])


# --- the window describes the game the kernel plays -----------------------------------------------

@pytest.mark.parametrize('size', [STANDARD, NARROW], ids=['standard', 'narrow'])
def test_every_position_a_real_hand_reaches_is_a_node(size):
    """
    The check that makes the tree trustworthy. Hands are played through `jit.play` with a *random*
    legal card each time -- the first legal card walks one narrow slice and would pass this while
    leaving most of the tree unexercised.
    """
    nodes, _, _ = built(size)
    index = {(n.series, n.count, n.turn, n.last, n.laid) for n in nodes}

    dealing.seed(4)
    deck = dealing.fresh(size)
    cards = np.zeros((2, size.dealt), dtype=np.int64)
    rules = kernel.rules_of(size)
    awards = np.zeros((kernel.MAX_AWARDS, 3), dtype=np.int64)
    out = np.zeros(size.kept, dtype=np.int64)

    seen, counts = set(), set()
    for _ in range(3_000):
        dealing.deal(deck, size.dealt, cards)
        hands = np.full((2, size.kept), kernel.EMPTY, dtype=np.int64)
        for seat in range(2):
            hands[seat, :] = np.sort(cards[seat, :size.kept])
        series = np.zeros(2 * size.kept, dtype=np.int64)
        state = np.zeros(kernel.STATE_SLOTS, dtype=np.int64)
        kernel.restart(series, state)

        laid = [(), ()]
        while not kernel.spent(hands) and len(laid[0]) + len(laid[1]) < window.PLIES:
            seat = int(state[kernel.TURN])
            n = kernel.playable_ranks(hands[seat], state[kernel.TOTAL], rules, out)
            if n == 0:
                break
            spot = (tuple(int(r) for r in series[:int(state[kernel.SERIES_N])]),
                    int(state[kernel.TOTAL]), seat, int(state[kernel.LAST]), (laid[0], laid[1]))
            assert spot in index, f'the kernel reached a position the window does not have: {spot}'
            seen.add(spot)
            counts.add(spot[1])

            rank = int(out[np.random.randint(0, n)])
            at = next(i for i in range(hands.shape[1])
                      if hands[seat, i] != kernel.EMPTY and hands[seat, i] // size.suits == rank)
            laid[seat] = laid[seat] + (rank,)
            kernel.lay(hands, series, state, at, rules, awards)

    assert len(seen) > 500, 'too few distinct positions to be a test'
    assert max(counts) > size.limit - size.court, 'the walk never reached a count that can go'


# --- the go, which is a mask and two edges --------------------------------------------------------

def test_the_go_needs_a_count_the_small_sizes_cannot_reach():
    """
    Worth stating because it limits what the mini sizes can check: with five ranks the largest card
    is worth five, so four lays reach at most twenty and no seat is ever stuck. §7.2's usual small
    game cannot exercise the go at all, which is why `NARROW` exists.
    """
    nodes, _, _ = built(MINI)
    assert all(n.pass_to == window.BEYOND and n.reset_to == window.BEYOND for n in nodes)
    biggest = MINI.value(MINI.ranks - 1)
    assert biggest == 5, 'five ranks, so the largest card is worth five and not the court ten'
    assert window.PLIES * biggest <= MINI.limit - biggest, 'four lays cannot strand a holding'

    wider, _, _ = built(NARROW)
    assert any(n.reset_to != window.BEYOND for n in wider)


def test_passing_and_going_are_different_edges():
    """
    One scores and the other does not, and which applies depends on the *opponent's* holding --
    which is private, so the public tree carries both and the mask picks (§5.5).
    """
    nodes, _, _ = built(NARROW)
    both = [n for n in nodes if n.pass_to != window.BEYOND and n.reset_to != window.BEYOND]
    assert both, 'some node must offer both continuations'
    for node in both:
        assert node.pass_to != node.reset_to
        # passing keeps the series and the count; going clears both
        assert nodes[node.pass_to].series == node.series
        assert nodes[node.pass_to].count == node.count
        assert nodes[node.reset_to].series == ()
        assert nodes[node.reset_to].count == 0


def test_a_pass_never_follows_a_pass():
    """`fresh` is the flag that says so, and without it the public tree cycles."""
    nodes, _, _ = built(NARROW)
    for node in nodes:
        if node.pass_to != window.BEYOND:
            assert not node.fresh, 'a node that just saw a pass must not offer another'


def test_the_limit_closes_the_series_and_the_other_seat_leads():
    """§3.2: reaching the limit pays two and resets, and the seat that did not lay it leads."""
    nodes, _, _ = built(NARROW)
    for node in nodes:
        for rank, child in zip(node.acts, node.kids):
            if node.count + NARROW.value(rank) == NARROW.limit:
                assert nodes[child].series == () and nodes[child].count == 0
                assert nodes[child].turn == 1 - node.turn


# --- shape -----------------------------------------------------------------------------------------

def test_a_nodes_shape_follows_from_what_each_seat_has_laid():
    nodes, _, _ = built(MINI)
    for node in nodes:
        assert node.shape == (window.holdings(MINI, len(node.laid[0])),
                              window.holdings(MINI, len(node.laid[1])))


def test_the_window_stops_at_four_lays():
    """§5.5's cost boundary. Past it the tail values the position; it is not solved (§5.5)."""
    for size in (MINI, NARROW):
        nodes, _, _ = built(size)
        for node in nodes:
            assert node.depth <= window.PLIES
            assert node.leaf == (node.depth >= window.PLIES)
            if node.leaf:
                assert not node.acts and not node.kids


def test_the_standard_window_is_the_size_version_4_measured():
    """
    An independent check on the enumeration: version_4's head tree is 42,545 nodes over 516,546,303
    matrix cells, and this was built from §5.5 and the kernel rather than from those figures.
    Reproducing them exactly is evidence the two describe the same tree.
    """
    nodes, _, _ = built(STANDARD)
    assert len(nodes) == 42_545
    assert sum(n.shape[0] * n.shape[1] for n in nodes) == 516_546_303
