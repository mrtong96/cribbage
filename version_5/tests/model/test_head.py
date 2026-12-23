"""
The CFR head (DESIGN.md §5.5, §4.4, §6.6).

M10's acceptance is two things, and both are here: **`epsilon_pegging` falls**, and **the DAG is
linearized and the pass is not recursive**.

The second is asserted structurally rather than by watching a stack: the solve runs over an order
`window.check_order` has verified parents-first, and §6.6's reason for caring is a correctness one --
a recursive descent over a DAG visits a node reached by two parents twice and updates its regret
between the visits, so the second visit reads a strategy the same iteration already moved.

The test that would be easiest to get wrong is the best response, so it gets the most attention. A
responder that maximises **per cell** rather than per information set is reading the opponent's
cards; it converges to a different and much larger number, and nothing about it looks wrong.
"""
import numpy as np
import pytest

from version_5.src.jit import play as play_kernel
from version_5.src.model import head as head_mod, window
from version_5.src.model.head import (DEALER, PONE, Exploitability, Footprint, Head, _peak_live,
                                      award_of, can_act, descend, footprint,
                                      holdings_of)
from version_5.src.rules.size import STANDARD, Size
from version_5.src.store import artifact

#: Small enough to solve in a test: four ranks and two cards kept gives 341 nodes at 10x10.
TOY = Size(ranks=4, suits=4, dealt=4, kept=2, target=61, jack=None)

#: Three ranks, so the whole tree is tiny and a property can be checked exhaustively.
ATOM = Size(ranks=3, suits=4, dealt=4, kept=2, target=61, jack=None)

#: A short limit, so four lays can strand a holding and the go fires. That is what makes the window
#: a **DAG** rather than a tree: without gos every node has exactly one parent, and §6.6's whole
#: argument about a node reached twice has nothing to bite on. The usual small sizes cannot reach a
#: go at all, so this is the only place the property is testable cheaply.
GO = Size(ranks=4, suits=4, dealt=4, kept=2, target=61, limit=8, fifteen=5, jack=None)


def flat(node, mine, theirs):
    """Value the window alone: the leaf contributes nothing, so the solve is about the play."""
    return 0.0


def solved(size=TOY, iterations=300, leaf=flat):
    head = Head(size, leaf)
    head.solve(iterations)
    return head


# --- M10's first acceptance: epsilon falls ---------------------------------------------------

def test_exploitability_falls_with_iterations():
    """
    The milestone's stated property. Checked at four budgets rather than two, because a single
    before-and-after can fall by luck of the iterate and still not be converging.
    """
    head = Head(TOY, flat)
    seen = []
    for budget in (10, 50, 200, 800):
        while head.iterations < budget:
            head.step()
        seen.append(head.exploitability().pooled)

    assert seen == sorted(seen, reverse=True), f'epsilon did not fall monotonically: {seen}'
    assert seen[-1] < seen[0] / 8, f'epsilon fell only from {seen[0]:.4f} to {seen[-1]:.4f}'


def test_both_seats_improve_not_only_the_pooled_figure():
    """
    §4.4: the target binds the *per-player* quantities, and version_4 could never say which side of
    the model was the exploitable one because it only computed the pooled gap.
    """
    head = Head(TOY, flat)
    head.solve(20)
    early = head.exploitability()
    head.solve(780)
    late = head.exploitability()
    assert late.pone < early.pone
    assert late.dealer < early.dealer
    assert late.pooled == pytest.approx(late.pone + late.dealer)


def test_the_average_value_settles_while_the_iterate_need_not():
    """
    CFR converges in the **average** strategy, not the current one, so reading the iterate as the
    answer makes a converging run look unstable. Measured at four budgets the iterate went -1.059,
    -0.981, -1.068, -1.025 while the average went -1.015, -1.027, -1.035, -1.038. This asserts the
    average settles and deliberately does not ask the iterate to.
    """
    head = Head(TOY, flat)
    head.solve(400)
    first = head.average_value()
    head.solve(1_200)
    assert abs(head.average_value() - first) < 0.02, 'the average value is still moving'
    assert head.exploitability().value == pytest.approx(head.average_value())


def test_the_dealer_is_ahead_in_the_pegging_window():
    """
    A sanity check needing no solver: the dealer lays last in a four-ply window and takes the go, so
    the pone's differential should be negative. If the sign convention were inverted this is what
    would catch it -- and §4.2 records sign confusions as this project's most common single bug.
    """
    assert solved().root_value() < 0


# --- the best response, which is the easiest thing here to get wrong --------------------------

def test_a_best_response_is_per_information_set_not_per_cell():
    """
    §5.5's warning, made concrete. A responder sees its own holding and the public state, never the
    opponent's cards, so it must pick **one** action for all of the opponent's holdings at once.

    A clairvoyant responder -- maximising cell by cell -- is strictly stronger, so it reports a
    larger gain. That larger number is the exploitability of a different game, and it would look
    entirely reasonable on a plot.
    """
    head = solved(iterations=200)
    average = head.average()
    honest = head.exploitability(average)

    # the clairvoyant bound: let the responder see the opponent's holding at every node
    base = head._replay(average, responder=None)
    clairvoyant = _cheating_replay(head, average, PONE)
    assert clairvoyant - base >= honest.dealer - 1e-9, (
        'seeing the opponent cannot be worth less than not seeing them')
    assert clairvoyant - base > honest.dealer, (
        'the two are identical, which means the response is not restricted to an information set')


def _cheating_replay(head, strategies, responder):
    """A deliberately clairvoyant response, used only to bound the honest one from above."""
    # children-first, so the interior blocks the arena released are refilled before anything reads
    # them -- only the boundary has to arrive already valued, and that is never released
    value = [None if block is None else block.copy() for block in head.value]
    for index in reversed(head.order):
        node = head.nodes[index]
        if node.leaf:
            continue
        mine = node.turn
        rows, cols = node.shape
        options = np.full((len(node.acts), rows, cols), -np.inf if mine == PONE else np.inf)
        for slot, child in enumerate(node.kids):
            step = head.down[index][slot]
            moved = step >= 0
            sign = 1.0 if mine == PONE else -1.0
            block = np.zeros((rows, cols))
            if mine == PONE:
                block[moved, :] = value[child][step[moved], :]
                options[slot][moved, :] = (block + sign * head.points[index][slot])[moved, :]
            else:
                block[:, moved] = value[child][:, step[moved]]
                options[slot][:, moved] = (block + sign * head.points[index][slot])[:, moved]

        here = np.zeros((rows, cols))
        acting = head.acting_can[index]
        if mine == responder:
            picked = options.max(axis=0) if mine == PONE else options.min(axis=0)
        else:
            safe = np.where(np.isfinite(options), options, 0.0)
            picked = np.einsum('ap,apc->pc', strategies[index].T, safe) if mine == PONE else \
                np.einsum('ad,apd->pd', strategies[index].T, safe)
        if mine == PONE:
            here[acting, :] = picked[acting, :]
        else:
            here[:, acting] = picked[:, acting]
        stuck = ~acting
        if stuck.any():
            for edge, mask, award in ((node.pass_to, head.other_can[index], 0.0),
                                      (node.reset_to, ~head.other_can[index], 1.0)):
                if edge == window.BEYOND:
                    continue
                paid = 0.0 if award == 0.0 or node.last < 0 else (
                    award * (1.0 if node.last == PONE else -1.0))
                got = value[edge] + paid
                if mine == PONE:
                    here[np.ix_(stuck, mask)] = got[np.ix_(stuck, mask)]
                else:
                    here[np.ix_(mask, stuck)] = got[np.ix_(mask, stuck)]
        value[index] = here
    return float((head.chance_of(head.root) * value[head.root]).sum())


def test_a_best_response_brackets_the_strategy_it_responds_to():
    """
    A necessary property, and the cheapest catch for a sign error: the pone responding can only
    raise the value and the dealer responding can only lower it.
    """
    head = solved(iterations=150)
    average = head.average()
    base = head._replay(average, responder=None)
    assert head._replay(average, responder=PONE) >= base - 1e-9
    assert head._replay(average, responder=DEALER) <= base + 1e-9


def test_exploitability_is_never_negative():
    """A best response cannot be worse than the strategy it is responding to."""
    for budget in (1, 25, 300):
        head = Head(TOY, flat)
        head.solve(budget)
        got = head.exploitability()
        assert got.pone >= -1e-9 and got.dealer >= -1e-9, got


# --- the linearized pass ------------------------------------------------------------------------

def test_the_solve_runs_over_a_verified_parents_first_order():
    """
    §6.6's requirement, asserted on the object the solve actually walks rather than on a claim in a
    docstring. `check_order` raises if any edge runs backward.
    """
    head = Head(TOY, flat)
    window.check_order(head.nodes, head.order)
    assert len(head.order) == len(head.nodes)
    assert head.order[0] == head.root


def test_reach_accumulates_over_parents_rather_than_overwriting():
    """
    The DAG half of §6.6's fix. A node reached two ways has its reach summed; taking the last
    parent's value would silently drop the other path's mass, and the values would be almost right.
    """
    head = Head(GO, flat)
    head.step()
    parents = {}
    for index, node in enumerate(head.nodes):
        for child in window.edges(node):
            parents.setdefault(child, []).append(index)
    shared = [c for c, ps in parents.items() if len(ps) > 1]
    assert shared, 'this size has no node with two parents, so the test proves nothing'
    for child in shared:
        assert head.reach[child][PONE].sum() > 0 or head.reach[child][DEALER].sum() > 0


# --- the pieces the tree is built from -----------------------------------------------------------

def test_descend_maps_a_holding_to_what_is_left():
    got = descend(TOY, 0, 1)
    parents = [h for h in __import__('itertools').combinations_with_replacement(range(4), 2)]
    for i, hand in enumerate(parents):
        if 1 in hand:
            assert got[i] >= 0
        else:
            assert got[i] == -1, f'{hand} does not hold rank 1 and must have no edge'


def test_can_act_is_the_go_mask():
    """A holding with nothing that fits under the limit cannot act -- that is the whole go rule."""
    everything = can_act(TOY, 0, 0)
    assert everything.all(), 'at a count of zero every holding can play'
    nothing = can_act(TOY, 0, TOY.limit)
    assert not nothing.any(), 'at the limit no holding can play'


def test_the_award_comes_from_the_kernel_that_plays_it():
    """§6.5: the points a lay scores are the play's rule, not a second copy of it."""
    assert award_of(TOY, (), 0) == 0
    assert award_of(TOY, (0,), 0) == 2, 'a pair'
    assert award_of(TOY, (0, 0), 0) == 6, 'three of a kind'
    assert award_of(TOY, (0, 1), 2) == 3, 'a three-card run'


# --- the leaf is a parameter ---------------------------------------------------------------------

def test_the_leaf_valuation_is_a_parameter():
    """
    §5.1 makes the objective a parameter: points here, `W` at a board there, and the solver does not
    change between them. A constant leaf must shift the value by exactly that constant.
    """
    plain = Head(ATOM, flat)
    shifted = Head(ATOM, lambda node, mine, theirs: 3.0)
    # the drop schedules are emptied so every interior value is still there to read afterwards --
    # the arena would otherwise leave only the boundary and the root, which is the point of it
    plain.drops = [[] for _ in plain.order]
    shifted.drops = [[] for _ in shifted.order]
    # **Exact for one iteration.** A constant at every leaf propagates unchanged up the tree, so
    # after a single pass every node's value differs by exactly the constant -- checked at every
    # depth, not only at the root.
    plain.step()
    shifted.step()
    for index in range(len(plain.nodes)):
        assert np.allclose(shifted.value[index], plain.value[index] + 3.0), (
            f'node {index} at depth {plain.nodes[index].depth} did not shift by the constant')

    # **Approximate once iterated**, and that is numerical rather than a modelling error. The
    # constant cancels from every regret algebraically -- `gain = counter - base` carries
    # `3 * sum(opposing)` in both terms -- but subtracting two nearly equal quantities loses
    # relative precision, and regret matching thresholds at zero, so the two runs take slightly
    # different trajectories to the same answer. §6.9 owns how much precision each intermediate
    # needs; what matters here is that the shift is exact per step and only the path wanders.
    plain.solve(400)
    shifted.solve(400)
    assert shifted.average_value() == pytest.approx(plain.average_value() + 3.0, abs=0.05)


def test_the_average_strategy_is_a_distribution_over_legal_actions_only():
    """A strategy putting weight on a card it does not hold would be a bug nothing else catches."""
    head = solved(iterations=100)
    for index, node in enumerate(head.nodes):
        if node.leaf:
            continue
        row = head.average()[index]
        assert np.allclose(row.sum(axis=1), 1.0)
        assert not (row * ~head.legal[index]).any(), f'node {index} plays a card it does not hold'


def test_the_report_carries_both_seats_and_the_pooled_gap():
    got = solved(iterations=50).exploitability()
    assert isinstance(got, Exploitability)
    assert got.pooled == pytest.approx(got.pone + got.dealer)
    assert 'epsilon' in repr(got) and 'pone' in repr(got)


# --- §6.8's memory findings, applied -------------------------------------------------------------

def test_no_chance_block_is_stored_anywhere():
    """
    §6.8's largest finding: a node's chance block is a **selection** of rows and columns from one
    keep joint, so every cell of it is a copy of something the base already holds. version_4 stored
    all of them -- 2.07 GB of tree carrying 13.25 MB of content.
    """
    head = Head(TOY, flat)
    assert not hasattr(head, 'chance'), 'blocks are gathered on demand, never held'
    stored = {name for name in head.__slots__ if 'chance' in name}
    assert not stored


def test_the_gathered_block_is_what_a_stored_one_would_have_been():
    """The optimization has to be invisible: same numbers, fewer bytes."""
    head = Head(TOY, flat)
    keys = {hand: i for i, hand in enumerate(holdings_of(TOY, 0))}
    for index in (head.root, head.order[3], head.order[-1]):
        node = head.nodes[index]
        rows = [keys[tuple(sorted(h + node.laid[PONE]))]
                for h in holdings_of(TOY, len(node.laid[PONE]))]
        cols = [keys[tuple(sorted(h + node.laid[DEALER]))]
                for h in holdings_of(TOY, len(node.laid[DEALER]))]
        assert np.array_equal(head.chance_of(index), head.keeps[np.ix_(rows, cols)])


def test_the_gather_indices_are_shared_by_what_a_seat_has_laid():
    """§6.8: the indices depend only on `laid`, of which there are few distinct values."""
    head = Head(TOY, flat)
    assert len(head.picks) < len(head.nodes) / 4
    for index, node in enumerate(head.nodes):
        assert head.rows[index] is head.picks[node.laid[PONE]]
        assert head.cols[index] is head.picks[node.laid[DEALER]]


def test_the_derived_tables_are_shared_objects_not_per_node_copies():
    """
    `down`, `legal` and the go masks depend only on how many cards a seat has laid and the count.
    Measured at the standard size: 20 and 71 distinct arrays against 4,060 interior nodes, which is
    0.156 GB of copies carrying 0.52 MB of content.
    """
    head = Head(TOY, flat)
    interior = [i for i, node in enumerate(head.nodes) if not node.leaf]
    for name in ('down', 'legal', 'acting_can', 'other_can'):
        held = getattr(head, name)
        distinct = {id(held[i]) for i in interior}
        assert len(distinct) < len(interior) / 4, f'{name} is still a copy per node'


def test_the_shared_tables_are_read_only():
    """
    A cached mutable array is a shared one. A caller writing into it would corrupt every node that
    reads the same entry, silently -- which is why `binomials` and the isomorphism tables do this
    too.
    """
    head = Head(TOY, flat)
    interior = next(i for i, node in enumerate(head.nodes) if not node.leaf)
    for name in ('down', 'legal', 'acting_can', 'other_can'):
        array = getattr(head, name)[interior]
        with pytest.raises(ValueError):
            array[0] = array[0]


def test_sharing_does_not_change_the_solve():
    """The whole point: same answer, fewer bytes. Two seeds of the same size must agree exactly."""
    first = Head(TOY, flat)
    second = Head(TOY, flat)
    first.solve(120)
    second.solve(120)
    assert first.root_value() == pytest.approx(second.root_value())
    assert first.exploitability().pooled == pytest.approx(second.exploitability().pooled)


# --- the liveness arena (§6.8) ---------------------------------------------------------------

def test_releasing_interior_values_changes_nothing():
    """
    **Bit-identical, not merely close.** Freeing a value the sweep has finished with cannot alter
    an answer -- unlike an optimization that reorders accumulation, which shifts the last bits and
    sends the regret trajectories apart. That difference is what made it safe to make unconditional.

    The comparison head keeps everything by emptying its drop schedule, which is the only difference
    between the two: same class, same construction, same sweep.
    """
    held = Head(TOY, flat)
    held.drops = [[] for _ in held.order]
    freed = Head(TOY, flat)
    held.solve(200)
    freed.solve(200)
    assert all(block is not None for block in held.value), 'the comparison head must hold all'
    assert freed.average_value() == held.average_value()
    assert freed.exploitability().pooled == held.exploitability().pooled
    for a, b in zip(held.regret, freed.regret):
        if a is not None:
            assert np.array_equal(a, b)


def test_only_the_boundary_and_the_root_survive_a_pass():
    """
    §6.8: the interior is working storage within a sweep, the boundary is not. Leaves come from the
    frozen tail and are read every iteration, so dropping one would mean calling the continuation
    again -- 2.4x slower across a round.
    """
    head = Head(TOY, flat)
    head.solve(5)
    alive = {i for i, block in enumerate(head.value) if block is not None}
    leaves = {i for i, node in enumerate(head.nodes) if node.leaf}
    assert leaves <= alive, 'the boundary must never be released'
    assert alive - leaves == {head.root}, 'only the root should outlive the sweep'


def test_the_arena_peak_is_the_widest_node_and_its_children():
    """
    §6.8 measures 14,077,700 cells live at once against 209,592,110 held -- the root plus its
    thirteen children. Recomputed here from the window rather than quoted.
    """
    nodes, root = window.build(STANDARD)
    order = window.order_of(nodes, root)
    assert _peak_live(nodes, order) == 14_077_700

    widest = max(n.shape[0] * n.shape[1] for n in nodes if not n.leaf)
    kids = sum(nodes[c].shape[0] * nodes[c].shape[1] for c in window.edges(nodes[root]))
    assert _peak_live(nodes, order) == widest + kids


def test_the_footprint_charges_for_the_peak_and_not_the_whole_interior():
    """
    The arena is what `footprint` sizes, so a worker is charged the peak live interior rather than
    every node's block. §6.8's 2.33 GB was the latter; the gap between them is what buys workers.
    """
    nodes, root = window.build(STANDARD)
    order = window.order_of(nodes, root)
    interior = sum(n.shape[0] * n.shape[1] for n in nodes if not n.leaf)
    saved = (interior - _peak_live(nodes, order)) * 4

    freed = footprint(STANDARD)
    budget = int(36e9)
    assert freed.workers(budget) > Footprint(freed.stored + saved, freed.transient).workers(budget)


def _priced(bump=0.0):
    """A leaf that names itself, so a `Head` will cache it. `bump` makes a different objective."""
    def leaf(node, mine, theirs):
        return float(sum(mine) - sum(theirs)) * 0.25 + bump

    leaf.digest = artifact.digest_of('test-leaf', bump)
    return leaf


def test_a_named_leaf_round_trips_through_the_cache(tmp_path):
    """
    §6.7: the second head reads what the first stored, and gets the identical arrays.

    Checked against a head built with **no cache at all** rather than only against its own stored
    copy, because a cache that round-trips its own mistake would pass the weaker check.
    """
    leaf = _priced()
    want = Head(TOY, leaf, carries=False)
    first = Head(TOY, leaf, carries=False, cache=tmp_path)
    stored = sorted(tmp_path.glob(f'{head_mod.LEAVES_STEM}-*.npz'))
    assert len(stored) == 1, f'expected one artifact, found {[p.name for p in stored]}'

    second = Head(TOY, leaf, carries=False, cache=tmp_path)
    leaves = [i for i, node in enumerate(second.nodes) if node.leaf]
    assert leaves, 'the toy window has no leaves, so this proves nothing'
    for i in leaves:
        assert np.array_equal(first.value[i], want.value[i])
        assert np.array_equal(second.value[i], want.value[i])
        assert second.value[i].dtype == want.value[i].dtype


def test_the_cache_is_not_read_for_a_different_objective(tmp_path):
    """A leaf with a different digest must not be answered from another leaf's stored values."""
    Head(TOY, _priced(), carries=False, cache=tmp_path)
    other = Head(TOY, _priced(bump=1.0), carries=False, cache=tmp_path)
    plain = Head(TOY, _priced(bump=1.0), carries=False)
    assert len(sorted(tmp_path.glob(f'{head_mod.LEAVES_STEM}-*.npz'))) == 2
    for i, node in enumerate(other.nodes):
        if node.leaf:
            assert np.array_equal(other.value[i], plain.value[i])


def test_a_leaf_that_cannot_name_itself_is_not_stored(tmp_path):
    """§6.7: an artifact keyed on nothing is the failure this refuses to create."""
    Head(TOY, flat, carries=False, cache=tmp_path)
    assert not list(tmp_path.glob('*.npz'))


def test_the_width_of_the_head_is_part_of_the_cache_key(tmp_path):
    """A `float32` store handed to a `float64` head is a silent precision loss, so it must miss."""
    narrow = Head(TOY, _priced(), carries=False, cache=tmp_path, dtype=np.float32)
    wide = Head(TOY, _priced(), carries=False, cache=tmp_path, dtype=np.float64)
    assert len(sorted(tmp_path.glob(f'{head_mod.LEAVES_STEM}-*.npz'))) == 2
    for i, node in enumerate(wide.nodes):
        if node.leaf:
            assert wide.value[i].dtype == np.float64
            assert narrow.value[i].dtype == np.float32


def test_a_stale_artifact_is_rebuilt_rather_than_trusted(tmp_path):
    """§6.7's `cached` contract: a caller that can regenerate gets a rebuild, not a stale read."""
    leaf = _priced()
    Head(TOY, leaf, carries=False, cache=tmp_path)
    path = sorted(tmp_path.glob(f'{head_mod.LEAVES_STEM}-*.npz'))[0]
    keep = artifact.load(path)
    artifact.save(path, {name: keep[name] for name in head_mod.LEAVES},
                  generator=head_mod.LEAVES_GENERATOR, keyed_to='not the digest it will be asked')

    got = Head(TOY, leaf, carries=False, cache=tmp_path)
    want = Head(TOY, leaf, carries=False)
    for i, node in enumerate(got.nodes):
        if node.leaf:
            assert np.array_equal(got.value[i], want.value[i])


def _materialised(head, index, node, weights, opposing, sign):
    """`mixed` and `counter` the way `_backward` built them before the fusion, for comparison."""
    rows, cols = node.shape
    mine = node.turn
    options = np.empty((len(node.acts), rows, cols), dtype=head.dtype)
    for slot, child in enumerate(node.kids):
        step = head.down[index][slot]
        moved = step >= 0
        options[slot].fill(sign * head.points[index][slot])
        if mine == PONE:
            options[slot][moved, :] += head.value[child][step[moved], :]
        else:
            options[slot][:, moved] += head.value[child][:, step[moved]]
    mixed = (np.einsum('ap,apc->pc', weights.T, options) if mine == PONE
             else np.einsum('ad,apd->pd', weights.T, options))
    counter = (np.einsum('apc,pc->pa', options, opposing) if mine == PONE
               else np.einsum('apd,pd->da', options, opposing))
    return mixed, counter


@pytest.mark.parametrize('size', [TOY, GO, ATOM])
def test_the_fused_backward_is_the_materialised_one(size):
    """
    §6.8's reordering, pinned against the form it replaced. `_backward` no longer builds the
    `(acts, rows, cols)` options array; it lays down the award's rank-one share and lets
    `jit.play.carry_slot` add the child's, following only the holdings that can lay each rank.

    **Checked at every decision node of three windows**, including `GO`, where a holding can be
    stranded -- the go masks are what make the two seats' branches differ, and a fusion that had the
    axes crossed would still produce numbers of the right shape.
    """
    def priced(node, mine, theirs):
        """A leaf worth something, so the comparison is not between two sets of zeros."""
        return float(sum(mine) - sum(theirs)) * 0.5 + 0.25

    head = Head(size, priced, carries=True)
    # §6.8's arena releases an interior value once the sweep passes its earliest parent, and this
    # test needs to read them all afterwards -- so nothing is dropped for the duration
    head.drops = [[] for _ in head.order]
    head.solve(3)                                  # regrets and reach off their starting values
    head._forward()

    seen = 0
    for index, node in enumerate(head.nodes):
        if node.leaf:
            continue
        mine = node.turn
        sign = 1.0 if mine == PONE else -1.0
        weights = head.sigma[index]
        weighted = head.chance_of(index)
        opposing = (weighted * head.reach[index][DEALER][None, :] if mine == PONE
                    else weighted * head.reach[index][PONE][:, None])
        want_mixed, want_counter = _materialised(head, index, node, weights, opposing, sign)

        # the path the solver actually takes, kernel included
        award = sign * head.points[index]
        rows, cols = node.shape
        mixed = np.empty((rows, cols), dtype=head.dtype)
        counter = np.empty((weights.shape[0], len(node.acts)), dtype=head.dtype)
        share = (weights * award[None, :]).sum(axis=1)
        edge = opposing.sum(axis=1) if mine == PONE else opposing.sum(axis=0)
        mixed[:] = share[:, None] if mine == PONE else share[None, :]
        counter[:] = edge[:, None] * award[None, :]
        for slot, child in enumerate(node.kids):
            play_kernel.carry_slot(head.value[child], head.down[index][slot], weights, opposing,
                                   mixed, counter, slot, mine == PONE)

        assert np.allclose(mixed, want_mixed, rtol=1e-5, atol=1e-6), f'mixed at node {index}'
        assert np.allclose(counter, want_counter, rtol=1e-5, atol=1e-6), f'counter at node {index}'
        seen += 1
    assert seen > 20, f'only {seen} decision nodes checked at {size}'


def test_regret_matching_is_discontinuous_at_zero():
    """
    `_strategy` tests `total > 0` with no tolerance, so a row's whole strategy turns on the sign of
    a quantity that is zero in exact arithmetic.

    **Asserted on the function rather than inferred from a solve.** This property used to be pinned
    by running the EV and `W` encodings for one step and counting the rows whose strategies split --
    3.83% at the time. That number is not a fact about the game: it is set by the order the backward
    pass sums its contractions in, and it went to zero at that size when the pass stopped
    materialising its options array, because the residues deciding it sit at 1e-18 and the change
    moved them by 1e-16. The discontinuity itself is what matters and it is exactly checkable.

    Pinned rather than fixed, for the reason it always was: a tolerance would trade a discontinuity
    at zero for one at the tolerance, and the tolerance would have to be chosen per objective --
    §6.9's question, not this module's.
    """
    head = Head(TOY, flat)
    index = next(i for i, node in enumerate(head.nodes)
                 if not node.leaf and head.legal[i].sum(axis=1).max() >= 2)
    row = int(np.argmax(head.legal[index].sum(axis=1)))
    live = np.flatnonzero(head.legal[index][row])
    assert len(live) >= 2

    # a row with no positive regret plays the uniform fallback over its legal actions
    head.regret[index][row, :] = 0.0
    assert np.array_equal(head._strategy(index)[row], head.spread[index][row])

    # negative regret is the same case: `maximum(regret, 0)` erases it, so the fallback still fires
    head.regret[index][row, live] = -1e-30
    assert np.array_equal(head._strategy(index)[row], head.spread[index][row])

    # and the smallest positive nudge on one action takes the whole row to that action, purely
    head.regret[index][row, :] = 0.0
    head.regret[index][row, live[0]] = np.finfo(head.dtype).tiny
    got = head._strategy(index)[row]
    assert got[live[0]] == pytest.approx(1.0), 'a denormal regret did not take the whole row'
    assert got[live[1]] == pytest.approx(0.0)

    # the jump is the discontinuity: nothing between the fallback and the pure strategy
    assert abs(float(got[live[0]]) - float(head.spread[index][row, live[0]])) > 0.4


def test_a_value_can_be_read_against_a_different_prior():
    """
    `value_under` reprices the solved strategies against another keep joint and restores the head.

    The point it exists for is that these two numbers differ: the head is solved against a belief
    and served against a policy, and §5.9's damping keeps those apart until the loop converges. So
    the test requires a *different* answer on a different prior, not merely that it runs -- and
    requires the head to be untouched afterwards, since a reporting call that mutated the prior
    would silently change every value read after it.
    """
    head = solved()
    before = head.exploitability().value
    held = np.array(head.keeps, copy=True)

    # `1e-6`, not exact: the prior is renormalised in float64 and cast back to the head's width,
    # so handing back the same joint round-trips through float32 and lands about 2e-8 away. §6.9
    # puts float32 at roughly 1e-7, so requiring equality here would be requiring more than the
    # dtype carries.
    same = head.value_under(head.keeps)
    assert same == pytest.approx(before, abs=1e-6), 'the same prior must give the same value'

    rng = np.random.default_rng(4)
    other = np.asarray(head.keeps, dtype=np.float64) * rng.uniform(0.5, 1.5, head.keeps.shape)
    moved = head.value_under(other)
    assert moved != pytest.approx(before, abs=1e-6), (
        'a different opponent must give a different value, or this reports nothing')

    assert np.array_equal(np.array(head.keeps), held), 'the prior was not restored'
    assert head.exploitability().value == pytest.approx(before, abs=1e-9)  # untouched
