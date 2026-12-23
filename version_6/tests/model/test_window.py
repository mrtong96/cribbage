"""
The public DAG the head solves over (M9, DESIGN.md §4.1).

Three claims, in order of how quietly each one fails:

  * **the counts match version_5's**, which is the only end-to-end check that the window being
    enumerated is the same window;
  * **it is a DAG and the order is parents-first**, because a pass that runs in a wrong order gives
    a plausible wrong number rather than an error;
  * **the go edges exist where a seat can be stranded and nowhere else**, checked at `CRAMPED`
    where they are dense and at `MINI` where there are none.

`MINI` appears here as the negative case on purpose. It cannot reach a go, so every assertion about
the pass and the reset has to be made somewhere else -- which is exactly the hole a check written
only against `MINI` would leave.
"""
import pytest

import numpy as np

from version_6.src.jit import line as packing
from version_6.src.jit import awards as tariff
from version_6.src.jit import sweep
from version_6.src.jit import indexing
from version_6.src.model import boundary
from version_6.src.model import window
from version_6.src.rules import deck
from version_6.src.rules.hand import Hand
from version_6.src.rules.seats import SEAT_SLOTS, slot_of
from version_6.src.rules.size import CRAMPED, MINI, NARROW, STANDARD as S
from version_6.src.state.solver import SolverState


def records_of(nodes, root) -> dict:
    """
    Every node, with a public record that reaches it and how many gos follow that record.

    The record is what `rules.play.Play.public` would hold -- `(seat slot, rank, the count it was
    laid onto)` per lay -- so a node reached by a go carries its parent's record and a depth of
    one, which is precisely the gap `locate` closes from the seat it is asked about.

    Relaxed over `order_of` rather than searched, which parents-first order makes exact: every
    parent is final before the child is read, so the depth kept is the shortest chain of gos to
    the node and not whichever path happened to be walked first.
    """
    out = {root: ((), 0)}
    for index in window.order_of(nodes, root):
        record, depth = out[index]
        node = nodes[index]
        for rank, child in zip(node.acts, node.kids):
            if child != window.BEYOND:
                out[child] = (record + ((node.turn, rank, node.count),), 0)
        for edge in (node.pass_to, node.reset_to):
            if edge != window.BEYOND and out.get(edge, ((), depth + 2))[1] > depth + 1:
                out[edge] = (record, depth + 1)
    return out


@pytest.mark.parametrize('size', (MINI, CRAMPED, NARROW))
def test_the_record_and_the_seat_asked_for_find_every_node_of_the_window(size):
    """
    **The serving seam, and it is exact**: every node, found by replaying its own public record.

    What makes this the whole claim rather than most of it is `NARROW`, whose window *is* the
    standard size's -- the public tree reads no suit -- so the one the project ships is covered by
    a test that takes seconds.

    A node is found by its own index and not merely by something that looks like it. The two can
    differ: `build` keys on `said_go` and `fresh`, which no record carries, so two nodes agreeing
    on everything public would be indistinguishable here. None are, at any of the three sizes.
    """
    nodes, root = window.build(size)
    found = records_of(nodes, root)
    assert len(found) == len(nodes), 'every node is reachable, so every node has a record'
    for index, (record, _) in found.items():
        node = nodes[index]
        assert window.locate(nodes, root, record, node.turn, node.count) == index


@pytest.mark.parametrize('size,groups,nodes_in_them', ((MINI, 0, 0), (CRAMPED, 3_995, 9_880),
                                                       (NARROW, 26_544, 72_480)))
def test_the_sorted_record_is_lossy_where_the_ordered_one_is_not(size, groups, nodes_in_them):
    """
    **version_4's defect, as a property of the tree rather than a story about a bug.**

    Its served head keyed on the lays *sorted* rather than in play order and lost 7.3% of its
    in-window decisions, with nothing about the games looking wrong. The reason it loses anything
    is here: at `NARROW` -- which is the standard size's window -- 72,480 of 752,070 nodes share a
    sorted record with some other node, so 9.6% of the tree is states a sorted key cannot tell
    apart. Order is not a detail of the record; it is a tenth of its information.

    `MINI` collides nowhere, which is why it is the size this must not be checked at alone.
    """
    nodes, root = window.build(size)
    found = records_of(nodes, root)
    pooled: dict = {}
    for index, (record, _) in found.items():
        pooled.setdefault(tuple(sorted(record)), []).append(index)
    collided = [one for one in pooled.values() if len(one) > 1]
    assert len(collided) == groups
    assert sum(len(one) for one in collided) == nodes_in_them


def test_a_go_is_settled_by_the_seat_asked_for_and_not_by_the_record():
    """
    One record, three answers, and the record is the same in all three.

    A go is not a lay, so it leaves no trace in `public` -- which is why `locate` takes the seat
    now acting and the count it would lay onto. version_5 had this walk twice, once inside
    `locate` and once again in the bot that called it, for exactly the case below.
    """
    nodes, root = window.build(CRAMPED)
    found = records_of(nodes, root)
    stuck = next(index for index, (_, depth) in sorted(found.items())
                 if depth == 0 and nodes[index].pass_to != window.BEYOND
                 and nodes[index].reset_to != window.BEYOND)
    record = found[stuck][0]
    node = nodes[stuck]
    passed, reset = nodes[node.pass_to], nodes[node.reset_to]

    assert window.locate(nodes, root, record, node.turn, node.count) == stuck, \
        'the seat the record left to act is still to act'
    assert window.locate(nodes, root, record, passed.turn, passed.count) == node.pass_to, \
        'the same count by the other seat is a pass'
    assert reset.count == 0 and node.count != 0
    assert window.locate(nodes, root, record, reset.turn, 0) == node.reset_to, \
        'and a count back at zero is the go that closed the series'


def test_a_play_past_the_window_says_so_rather_than_guessing():
    """
    `BEYOND` is an answer the head owes, since the tail takes over at ply five (§4.1a).

    Two ways past it, and the leaf itself is **not** one of them: a leaf is where the play is, so
    it comes back as itself and a caller reads off `acts` that there is nothing to serve there.
    """
    nodes, root = window.build(CRAMPED)
    found = records_of(nodes, root)
    leaf = next(index for index in window.leaves(nodes) if found[index][1] == 0)
    record = found[leaf][0]
    assert window.locate(nodes, root, record, nodes[leaf].turn, nodes[leaf].count) == leaf

    past = record + ((nodes[leaf].turn, 0, nodes[leaf].count),)
    assert window.locate(nodes, root, past, 0, 0) == window.BEYOND, 'a sixth lay is the tail'

    #: a node with room for some of the deck and not all of it, so there is a rank to ask about
    shallow = next(index for index, (_, depth) in sorted(found.items())
                   if depth == 0 and not nodes[index].leaf
                   and 0 < len(nodes[index].acts) < CRAMPED.ranks)
    node = nodes[shallow]
    missing = next(rank for rank in range(CRAMPED.ranks) if rank not in node.acts)
    unreachable = found[shallow][0] + ((node.turn, missing, node.count),)
    assert window.locate(nodes, root, unreachable, 0, 0) == window.BEYOND, \
        'and a lay the public state does not permit never had a node to be at'


@pytest.mark.parametrize('size,deepest', ((MINI, 0), (CRAMPED, 1), (NARROW, 1)))
def test_the_settle_is_one_go_deep_and_the_budget_above_it_is_headroom(size, deepest):
    """
    **Measured, because `GO_EDGES` is otherwise a number somebody chose.**

    No node of any size sits more than one go behind the record that reaches it: a pass and the
    reset that can follow it converge on one node, since a pass leaves `last`, `laid` and the line
    untouched and those are everything the reset is keyed on. The budget is two because the edges
    *permit* the chain, and `MINI` is zero because it cannot reach a go at all.
    """
    nodes, root = window.build(size)
    assert max(depth for _, depth in records_of(nodes, root).values()) == deepest
    assert deepest < window.GO_EDGES, 'the guard has room above what the tree produces'


@pytest.mark.parametrize('size', (CRAMPED, NARROW))
def test_a_hand_played_by_the_rules_is_found_lay_by_lay(size):
    """
    **The seam against live play**, which is the only check that asks the rules rather than the
    tree about its own records.

    Every lay of a hand is a decision, so there are eight, and where each one is found follows
    from the window's depth rather than from anything played: the first five are nodes with
    actions, the sixth is the leaf the tail takes over from (§4.1a), and the last two are past it.
    The sixth is past it too wherever a go followed the fifth lay, because a leaf's edges are
    already `BEYOND` -- which is the one of these four facts that reads as surprising and is the
    reason the sixth is allowed either answer.

    Played by laying the first legal card, deliberately: a policy here would make the coverage a
    property of the policy, and what is being checked belongs to the window.
    """
    nodes, root = window.build(size)
    deck.seed(11)
    for _ in range(40):
        cards, starter = deck.deal(size)
        hand = Hand(cards, size, board=(0, 0))
        for seat in SEAT_SLOTS:
            hand.discard(seat, hand.asked_to_discard(seat)[:size.thrown])
        hand.turn_starter(starter)
        kept = tuple(hand.kept(seat) for seat in SEAT_SLOTS)

        for at in range(2 * size.kept):
            seat = hand.play.turn
            state = SolverState.of(hand.play, kept, ((), ()), starter, (0, 0)).project(seat)
            found = window.locate(nodes, root, state.public, slot_of(seat), state.total)
            if at < window.PLIES:
                assert found != window.BEYOND and nodes[found].acts, \
                    f'lay {at} is inside the window and has to be servable'
                assert nodes[found].turn == slot_of(seat) and nodes[found].count == state.total
            elif at == window.PLIES:
                assert found == window.BEYOND or nodes[found].leaf
            else:
                assert found == window.BEYOND, f'lay {at} is past a window of {window.PLIES}'
            hand.lay(state.legal()[0])


def test_a_walk_that_does_not_arrive_fails_rather_than_wandering():
    """
    A check that cannot fail is not a check, and `build` never produces this one.

    Every node of `CRAMPED`, asked about both seats at every count the deck can reach, settles or
    leaves the window -- the guard fires nowhere in the enumerated tree. So it is shown against a
    chain written here: three nodes passing to each other, which is one more go than any window
    has. Without it such a walk is an answer from the wrong node or a loop, and both are quiet.
    """
    def chain(long: int):
        made = [window.Node((), 5, 0, tariff.NOBODY, ((), ()), 0, 0, 0, 0, (1, 1))
                for _ in range(long)]
        for at in range(long - 1):
            made[at].pass_to = at + 1
        return made

    with pytest.raises(ValueError, match='no go from node 2 reaches seat 1'):
        window.locate(chain(3), 0, (), 1, 5)
    assert window.locate(chain(2), 0, (), 1, 5) == window.BEYOND, \
        'where the chain ends inside the budget, leaving the window is the answer'


def test_the_window_has_the_node_count_version_5_measured():
    """
    42,545 at four plies and 752,070 at five. **The whole-system check on the enumeration.**

    An off-by-one in what closes a series, or a key that forgets a field, moves this number, and
    nothing else in the suite would notice.
    """
    nodes, _ = window.build(S, 4)
    assert len(nodes) == 42_545
    assert len(window.build(S, 5)[0]) == 752_070


def test_the_window_depends_on_the_ranks_and_not_on_the_suits():
    """`NARROW` differs from `STANDARD` only in its suits, and the public tree never reads one."""
    assert len(window.build(NARROW)[0]) == len(window.build(S)[0])
    assert window.cells(window.build(NARROW)[0]) == window.cells(window.build(S)[0])


@pytest.mark.parametrize('size', (MINI, CRAMPED, NARROW, S))
def test_the_order_is_parents_first_and_covers_every_reachable_node(size):
    """
    What a forward reach pass and a backward value pass both require.

    Asserted rather than assumed: the window is a DAG because two orders of the same lays meet, and
    a descent that visits a merged node twice reads it half-updated.
    """
    nodes, root = window.build(size)
    order = window.order_of(nodes, root)
    assert order[0] == root
    assert len(order) == len(nodes), 'every node is reachable from the root'
    place = {index: where for where, index in enumerate(order)}
    for index in order:
        for child in window.edges(nodes[index]):
            assert place[child] > place[index], f'node {child} is ordered before its parent {index}'


@pytest.mark.parametrize('size', (MINI, CRAMPED, NARROW))
def test_a_node_carries_a_matrix_of_the_holdings_each_seat_can_still_have(size):
    """The private axis is a shape, so it has to be the count of classes at that many cards laid."""
    nodes, _ = window.build(size)
    for node in nodes:
        for seat in (0, 1):
            held = size.kept - len(node.laid[seat])
            assert node.shape[seat] == indexing.count(size, indexing.PEGGING, held)


def test_the_go_is_dense_where_a_seat_can_be_stranded_and_absent_where_it_cannot():
    """
    **`MINI` has none.** Its largest card is worth five against a limit of thirty-one, so four lays
    reach twenty and no seat is ever stuck -- any claim about the go proved there proves nothing.
    """
    def with_a_go(size):
        nodes, _ = window.build(size, 4)
        return sum(1 for node in nodes
                   if node.pass_to != window.BEYOND or node.reset_to != window.BEYOND)

    assert with_a_go(MINI) == 0
    assert with_a_go(CRAMPED) == 370
    assert with_a_go(NARROW) == 1_680


@pytest.mark.parametrize('size', (CRAMPED, NARROW))
def test_a_go_edge_exists_exactly_where_no_card_of_the_deck_would_fit(size):
    """
    The threshold is `biggest` and not `court`. They agree at the standard size and part at a
    reduced one, which is where a check written against the court would pass and mean nothing.
    """
    nodes, _ = window.build(size)
    for node in nodes:
        if node.leaf:
            continue
        stuck = node.count > size.limit - size.biggest or len(node.laid[node.turn]) == size.kept
        has_edge = node.pass_to != window.BEYOND or node.reset_to != window.BEYOND
        if not stuck:
            assert not has_edge, f'{node} has a go edge with room for every card in the deck'
        else:
            spent = len(node.laid[0]) == len(node.laid[1]) == size.kept
            assert has_edge or spent, f'{node} strands a seat with nowhere to go'


def test_a_pass_hands_the_turn_over_and_a_reset_opens_a_fresh_series():
    """The two edges differ in what they do to the public state, and both leave `count` consistent."""
    nodes, _ = window.build(CRAMPED)
    passes = resets = 0
    for node in nodes:
        if node.pass_to != window.BEYOND:
            other = nodes[node.pass_to]
            assert other.turn == 1 - node.turn and other.count == node.count
            assert other.said_go and other.fresh and other.laid == node.laid
            passes += 1
        if node.reset_to != window.BEYOND:
            fresh = nodes[node.reset_to]
            assert fresh.count == 0 and fresh.series == () and fresh.last == tariff.NOBODY
            assert not fresh.said_go and fresh.laid == node.laid
            assert len(fresh.laid[fresh.turn]) < CRAMPED.kept, 'a reset may not lead an empty seat'
            resets += 1
    assert passes and resets, 'CRAMPED reaches both edges'


def test_a_leaf_is_exactly_a_node_at_the_window_s_depth():
    """What the tail takes over from, and the boundary the head hands values across."""
    nodes, _ = window.build(CRAMPED)
    for index, node in enumerate(nodes):
        assert node.leaf == (node.depth >= window.PLIES)
        if node.leaf:
            assert not node.kids and node.pass_to == window.BEYOND
    assert len(window.leaves(nodes)) == sum(1 for node in nodes if node.leaf)


def test_every_edge_pays_what_it_says_it_pays():
    """
    **The running score is in the key, so a non-affine objective can be formed at a leaf.**

    `W(already scored + what follows)` does not separate, so a node pooling paths that had scored
    differently could not be handed a utility at all. The invariant that makes it sound is local:
    a child's total is its parent's plus what that edge pays -- a lay through `pays`, a reset
    through the go it awards, a pass through nothing.
    """
    nodes, root = window.build(CRAMPED, 4)
    assert nodes[root].paid == (0, 0)
    checked = 0
    for node in nodes:
        for slot, rank in enumerate(node.acts):
            child = node.kids[slot]
            if child == window.BEYOND:
                continue
            want = list(node.paid)
            want[node.turn] += sum(window.pays(CRAMPED, node.series, rank))
            assert nodes[child].paid == tuple(want)
            assert nodes[child].line == packing.extend(
                node.line, node.turn, window.pays(CRAMPED, node.series, rank)), \
                'and the order it paid them in, which the total cannot carry'
            checked += 1
        if node.pass_to != window.BEYOND:
            assert nodes[node.pass_to].paid == node.paid, 'a pass pays nobody'
        if node.reset_to != window.BEYOND:
            want = list(node.paid)
            if node.last != tariff.NOBODY:
                want[node.last] += tariff.PER_GO
            assert nodes[node.reset_to].paid == tuple(want), 'the go pays whoever laid last'
    assert checked > 1_000
    assert max(sum(node.paid) for node in nodes) > 0, 'and something is scored inside the window'


def test_pinning_the_score_costs_nothing_at_the_standard_size():
    """
    The reason it is affordable: at `STANDARD` no node is reached two ways having scored
    differently, so the key gains a field and the window gains no nodes.

    `CRAMPED` is where it bites -- its low limit resets the count often enough that two pre-reset
    lines converge -- and 101 leaves split there. That is the measurement that stopped this being
    assumed rather than enforced.

    **Keying on the order rather than the total costs 20 more** (§4.3i), all at `CRAMPED`,
    where two paths pay the same two points to the two seats in opposite orders. At `STANDARD`
    it costs nothing at all, so carrying what decides a crossing is free where it has to run.
    """
    assert len(window.build(S, 4)[0]) == 42_545
    assert len(window.build(S, 5)[0]) == 752_070
    assert len(window.build(CRAMPED, 5)[0]) == 29_021


def test_what_a_lay_pays_comes_from_the_kernel():
    """
    `pays` is `jit/play.award_for` read through the public record, not a second scoring rule.

    It answers with the awards **in order** rather than their total, because one lay can pay
    twice and a hand near the target can end between the two (§4.3i).
    """
    assert window.pays(S, (), 4) == (), 'a five onto nothing scores nothing'
    assert window.pays(S, (4,), 9) == (2,), 'a five and a ten make fifteen'
    assert window.pays(S, (6,), 6) == (2,), 'a pair'
    assert window.pays(S, (0, 1), 2) == (3,), 'ace, two, three is a run'
    assert sum(window.pays(S, (6, 6), 6)) == 6, 'and a pair royal is one award of six'


def test_a_prefix_that_crosses_is_cut_where_it_crossed():
    """
    **The window's own prefix is an order too** (§4.3i).

    A leaf reads its board as `paid`, which is the prefix *summed* -- and a sum cannot say who
    reached the target first, nor where the hand stopped inside the prefix. Both matter once the
    board is near the target: 11.3% of `STANDARD`'s leaves have both seats scoring, the widest
    being (26, 14), so at 110-110 there are leaves where a summed prefix has both seats over and
    `W[pone, dealer]` has no honest answer.

    Held two ways. The cut equals the sum wherever the prefix cannot reach the target, which is
    every board the EV model runs at and is why the switch changed no number. And where it can,
    the cut stops at the first award that crosses, with the *other* seat's later awards dropped
    -- which is the whole of what the order was kept for.
    """
    nodes, _ = window.build(S, 5)
    leaves = list(window.leaves(nodes))
    cut = np.zeros(2, dtype=np.int64)
    room = packing.walk_room()

    far = boundary.needs_at(S)
    for index in leaves[::997]:
        packing.walked(nodes[index].line, 0, 0, far[0], far[1], *room, cut)
        assert tuple(cut) == nodes[index].paid, 'a prefix 87 short of the target is never cut'

    #: the leaves where a summed prefix would put *both* seats out at once, which is exactly the
    #: case two totals cannot resolve
    near = boundary.needs_at(S, (110, 110))
    both = [i for i in leaves if min(nodes[i].paid) >= near[0]]
    assert both, 'the window reaches a board where both seats would be over'
    for index in both:
        node = nodes[index]
        packing.walked(node.line, 0, 0, near[0], near[1], *room, cut)
        over = [seat for seat in (0, 1) if cut[seat] >= near[seat]]
        assert len(over) == 1, f'exactly one seat is out, not {len(over)}'
        assert tuple(cut) != node.paid, 'and the sum would have said otherwise'

        #: the seat that is out is the one whose award got there first, read off the order
        running, first = [0, 0], None
        for seat, points in packing.awards_in(node.line):
            running[seat] += points
            if running[seat] >= near[seat]:
                first = seat
                break
        assert over[0] == first, 'the winner is whoever crossed first'


def test_mirroring_a_prefix_swaps_the_seats_and_keeps_the_order():
    """
    Who scored is a seat; *when* they scored is not theirs to swap.

    `test_equilibrium` mirrors a node to check the matrix negates, and a line that reversed its
    order under a mirror would quietly make the wrong seat the one that crossed first.
    """
    nodes, _ = window.build(CRAMPED, 5)
    node = max(nodes, key=lambda n: len(packing.awards_in(n.line)))
    awards = packing.awards_in(node.line)
    assert len(awards) >= 3, 'a prefix long enough for order to be visible'

    line = 0
    for seat, points in awards:
        line = packing.extend(line, 1 - seat, (points,))
    assert packing.summed(line) == (node.paid[1], node.paid[0])
    assert [p for _, p in packing.awards_in(line)] == [p for _, p in awards], 'order is kept'
    assert [s for s, _ in packing.awards_in(line)] == [1 - s for s, _ in awards], 'seats swap'


@pytest.mark.parametrize('size', (MINI, CRAMPED, S))
def test_the_prefix_fits_the_key_it_is_packed_into(size):
    """
    **How much room is left in a node's line**, measured rather than assumed (§4.3i, §4.3m).

    The prefix is packed a byte an award into one `int64`, and `packing.extend` raises past
    `MOST_AWARDS` -- loudly, at build time, which is the right failure. What it cannot do is warn
    that the margin has gone. §4.3m's dropped limit award was worth one more award on every lay
    that closes the count, and at `CRAMPED` that took the widest prefix from six to **seven**,
    which is the cap exactly.

    So the width is asserted with its headroom named. A size that needs an eighth award is not a
    bug in this test, it is the point at which `LINE_BITS` has to be revisited -- an `int64` holds
    eight bytes and the eighth is the last one.
    """
    nodes, _ = window.build(size, 5)
    widest = max(len(packing.awards_in(node.line)) for node in nodes)
    assert widest <= packing.MOST_AWARDS, \
        f'a prefix of {widest} awards does not fit {packing.MOST_AWARDS}'
    assert widest == {MINI: 5, CRAMPED: 7, S: 5}[size], \
        f'the widest prefix moved to {widest}; if that was meant, the headroom moved with it'
