"""
The CFR passes over the window (M9, DESIGN.md §4.1a).

Two invariants carry this file, and each caught a real bug while it was being written.

**Joint reach is conserved.** A seat's own reach is *not* -- it does not shrink across the
opponent's branches, so summing it over leaves counts a node once per opposing line and is supposed
to. What every path preserves is the joint: the product of the two seats' reaches, summed over
leaves, equals it at the root, because every path ends at exactly one leaf.

**The two seats agree.** Values are the pone's differential throughout, so the pone's root value and
the dealer's are the same number reached by different passes -- one following a strategy down, the
other summing over an opponent's actions. They are also checked against the value summed straight
off the leaves, which is what localised the bug when they disagreed.

`MINI` cannot reach a go, so it exercises neither go edge. Every claim about them is made at
`CRAMPED`, which is the only reduced size where they fire and which is small enough to solve.
"""
import numpy as np
import pytest

from version_6.src.model import solver, window
from version_6.src.rules.size import CRAMPED, MINI

PLIES = 5


def leaves_for(layout, seed=4):
    """Stand-in leaf values. What is under test is the passes, not what the tail is worth."""
    rng = np.random.default_rng(seed)
    return {index: rng.integers(-6, 6, size=(int(layout.width[index, 0]),
                                             int(layout.width[index, 1]))).astype(float)
            for index, node in enumerate(layout.nodes) if node.leaf}


@pytest.fixture(scope='module')
def cramped():
    layout = solver.Layout(CRAMPED, PLIES)
    return layout, leaves_for(layout)


@pytest.fixture(scope='module')
def mini():
    layout = solver.Layout(MINI, PLIES)
    return layout, leaves_for(layout)


def direct_value(solve) -> float:
    """The value summed straight off the leaves, with no backward pass involved."""
    lay = solve.layout
    return sum(float(solve.reach[0, lay.rows(i, 0)] @ got @ solve.reach[1, lay.rows(i, 1)])
               for i, got in solve.leaves.items())


def test_the_go_path_is_only_reachable_at_cramped(cramped, mini):
    """
    Said out loud because it decides where every other claim here has to be made.

    `MINI`'s largest card is worth five, so no seat is ever stranded and both go edges are dead.
    A pass that mishandled them would look perfect there.
    """
    def with_a_go(layout):
        return sum(1 for node in layout.nodes
                   if node.pass_to != window.BEYOND or node.reset_to != window.BEYOND)

    assert with_a_go(mini[0]) == 0
    assert with_a_go(cramped[0]) == 2_420


@pytest.mark.parametrize('which', ['cramped', 'mini'])
def test_joint_reach_is_conserved(request, which):
    """
    Every path ends at one leaf, so the joint reach arrives intact.

    Not each seat's own reach: that survives the opponent's branching unchanged, by design, and
    summing it over leaves is supposed to exceed its value at the root.
    """
    layout, leaves = request.getfixturevalue(which)
    solve = solver.Solve(layout, leaves)
    solve.iterate()
    at_root = (solve.reach[0, layout.rows(layout.root, 0)].sum()
               * solve.reach[1, layout.rows(layout.root, 1)].sum())
    over_leaves = sum(solve.reach[0, layout.rows(i, 0)].sum()
                      * solve.reach[1, layout.rows(i, 1)].sum()
                      for i in leaves)
    assert over_leaves == pytest.approx(at_root, rel=1e-12)


@pytest.mark.parametrize('which', ['cramped', 'mini'])
def test_both_seats_reach_the_value_the_leaves_hold(request, which):
    """
    **The check that found the bug.** The pone's root value and the dealer's are one number by two
    routes, and both must equal the value read straight off the leaves.

    They disagreed because the backward pass gathered the opponent's value from children the
    forward pass had skipped -- actions no admissible holding could lay.
    """
    layout, leaves = request.getfixturevalue(which)
    solve = solver.Solve(layout, leaves)
    for _ in range(12):
        solve.iterate()
    want = direct_value(solve)
    assert solve.root_value(0) == pytest.approx(want, abs=1e-7)
    assert solve.root_value(1) == pytest.approx(want, abs=1e-7)


def test_a_node_can_declare_actions_no_admissible_holding_can_lay(cramped):
    """
    The shape the bug lived in, pinned so it does not quietly stop occurring.

    A node's action list comes from its public state and its support from §4.4a, so a node can
    offer four ranks while the one holding that can still be there plays none of them. It feeds
    those children nothing, and a backward pass that read from them anyway handed the opponent
    value down a line nobody took.

    What cannot be asserted here is that such a child has no reach: the window is a DAG and other
    parents reach it perfectly well. The guard against the bug itself is seat agreement, above.
    """
    layout, leaves = cramped
    solve = solver.Solve(layout, leaves)
    solve.iterate()
    found = [index for index in solve.steps if not (solve.steps[index] >= 0).any()]
    assert found, 'CRAMPED has such nodes, which is why it caught this'
    for index in found[:50]:
        assert layout.nodes[index].acts, 'actions are declared'
        assert (solve.strategy_at(index) == 0.0).all(), 'and none of them is ever played'


@pytest.mark.parametrize('which', ['cramped', 'mini'])
def test_a_strategy_is_a_distribution_where_there_is_a_choice(request, which):
    """One per legal action, nothing on an illegal one, and a stuck holding chooses nothing."""
    layout, leaves = request.getfixturevalue(which)
    solve = solver.Solve(layout, leaves)
    solve.iterate()
    for index in list(solve.steps)[:400]:
        legal = solve.steps[index] >= 0
        for sigma in (solve.strategy_at(index), solve.average_at(index)):
            assert (sigma[~legal] == 0.0).all(), 'no weight on an action the holding cannot lay'
            mass = sigma.sum(axis=1)
            assert np.allclose(mass[legal.any(axis=1)], 1.0)
            assert np.allclose(mass[~legal.any(axis=1)], 0.0), 'stuck holdings do not choose'


def test_regrets_and_strategy_sums_accumulate(cramped):
    """A solve that changed neither would be a very fast way of returning the opening guess."""
    layout, leaves = cramped
    solve = solver.Solve(layout, leaves)
    solve.iterate()
    first = solve.regret.copy(), solve.sums.copy()
    for _ in range(5):
        solve.iterate()
    assert solve.played == 6
    assert not np.array_equal(solve.regret, first[0])
    assert (solve.sums >= first[1] - 1e-12).all(), 'strategy sums only grow'


def test_the_layout_compacts_to_the_supports(cramped):
    """What §4.4a's compaction is for -- and `model/support.py`'s first consumer."""
    layout, _ = cramped
    assert layout.total == sum(int(layout.keep[i][seat].sum())
                               for i in range(len(layout.nodes)) for seat in (0, 1))
    assert layout.total < sum(node.shape[0] + node.shape[1] for node in layout.nodes)
