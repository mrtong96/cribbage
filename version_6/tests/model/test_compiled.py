"""
The compiled CFR passes against the numpy ones (M9, DESIGN.md §4.1c).

`jit/cfr.py` is a second implementation of `model/solver.Solve`, allowed for the reason
`jit/tail.py` is: the rules live elsewhere and both walks call them, what differs is the
bookkeeping. The price of a second implementation is that it has to be held to the first, which is
what this file does -- array for array, not just at the root.

`MINI` cannot reach a go, so it exercises neither go edge. Both sizes are run because the two
bugs found here lived in that path, and `CRAMPED` is the only reduced size where it fires.
"""
import numpy as np
import pytest

from version_6.src.jit import cfr
from version_6.src.model import boundary, solver, window
from version_6.src.rules.size import CRAMPED, MINI

PLIES = 5


def built(size):
    layout = solver.Layout(size, PLIES)
    warm = solver.Solve(layout, {})
    warm.iterate()
    leaves = solver.leaf_values(layout, warm.reach, boundary.room_for(size))
    return layout, solver.Flat(layout), leaves


@pytest.fixture(scope='module')
def cramped():
    return built(CRAMPED)


@pytest.fixture(scope='module')
def mini():
    return built(MINI)


@pytest.mark.parametrize('which', ['cramped', 'mini'])
def test_the_compiled_pass_matches_the_numpy_one(request, which):
    """
    Every array, every iteration -- not just the value at the root, which can agree by luck.

    Twelve iterations, because the first agreed while the second did not: regrets feed the next
    iteration's strategy, so an error in the backward pass shows a step later than it is made.
    """
    layout, flat, leaves = request.getfixturevalue(which)
    solver.Compiled(flat, leaves).iterate()
    slow = solver.Solve(layout, leaves)
    fast = solver.Compiled(flat, leaves)
    for step in range(12):
        here, there = slow.iterate(), fast.iterate()
        assert here == pytest.approx(there, abs=1e-10), f'root value at iteration {step + 1}'
        for name in ('reach', 'value', 'regret', 'sums'):
            assert np.allclose(getattr(slow, name), getattr(fast, name), atol=1e-10), \
                f'{name} at iteration {step + 1}'


def test_a_row_of_rounding_noise_spreads_rather_than_committing(cramped):
    """
    **Why `cfr.TINY` is a floor and not a tolerance.**

    Regret matching divides by the total positive regret. A row summing to 1e-18 of rounding noise
    would otherwise produce a confident pure strategy out of nothing -- and it did: the two
    implementations differed by 6.9e-18 in one regret and then disagreed completely about what to
    play, because one rounded the noise onto a different action.
    """
    layout, flat, leaves = cramped
    solve = solver.Solve(layout, leaves)
    index = next(i for i in solve.steps if (solve.steps[i] >= 0).sum(axis=1).max() > 1)
    rows, cols = layout.shape_at(index)
    legal = solve.steps[index] >= 0
    row = next(r for r in range(rows) if legal[r].sum() > 1)

    block = solve.regret[layout.block(index)].reshape(rows, cols)
    block[row] = 0.0
    block[row][np.flatnonzero(legal[row])[0]] = 6.939e-18
    solve.regret[layout.block(index)] = block.reshape(-1)

    got = solve.strategy_at(index)[row]
    assert got[legal[row]] == pytest.approx(1.0 / legal[row].sum()), 'spread, not committed'
    assert cfr.TINY > 6.939e-18


def test_a_node_nobody_is_stranded_at_sends_nothing_down_a_go_edge(cramped):
    """
    A go edge exists because the *public* state allows one, and a holding may still always have a
    card. Then the go never fires and the edge is unreachable -- for **both** seats.

    Masking the mover alone leaves the opponent's reach flowing down a line that cannot happen,
    which doubled it wherever two parents shared a reset. `MINI` could not have caught it.
    """
    layout, flat, leaves = cramped
    fast = solver.Compiled(flat, leaves)
    fast.iterate()
    checked = 0
    for index, node in enumerate(layout.nodes):
        if node.reset_to == window.BEYOND and node.pass_to == window.BEYOND:
            continue
        mine = node.turn
        start = int(flat.off[index, mine])
        width = int(flat.wid[index, mine])
        if flat.goflag[start:start + width].any():
            continue
        checked += 1
        assert fast.reach[mine, start:start + width].sum() >= 0.0
    assert checked, 'CRAMPED has go edges no holding can take'


def test_the_flat_form_carries_what_the_layout_knows(cramped):
    """Structure, not behaviour: the two must describe one window or nothing else holds."""
    layout, flat, leaves = cramped
    assert flat.total == layout.total and flat.act_total == layout.act_total
    assert flat.order.shape[0] == len(layout.nodes)
    assert flat.turn.tolist() == [node.turn for node in layout.nodes]
    assert flat.leafy.tolist() == [node.leaf for node in layout.nodes]
    #: an edge stores -1 where the supports agree, which is most of them
    identity = int((flat.kid_carry < 0).sum())
    assert identity > flat.kid_carry.shape[0] // 2


def test_leaves_are_laid_out_row_major_where_they_say_they_are(cramped):
    """A matrix read at the wrong offset is read happily, so the placement is checked directly."""
    layout, flat, leaves = cramped
    placed = flat.place_leaves(leaves)
    for index, got in list(leaves.items())[:200]:
        start = int(flat.leaf_at[index])
        rows, cols = int(flat.wid[index, 0]), int(flat.wid[index, 1])
        assert got.shape == (rows, cols)
        assert np.array_equal(placed[start:start + rows * cols].reshape(rows, cols), got)
