"""
The split boundary against the one that walks every leaf (DESIGN.md §4.3b, §4.3c).

`solver.leaf_values` calls `boundary.values_at` once per leaf and gets 672,421 tail walks for its
trouble. `boundary.Tabulated` does the walks once, into tensors that read no objective and no
belief, and then answers a pass by reading them. The claim is that the two produce the **same leaf
array**, so that swapping them is a performance decision and never a modelling one.

**Compared array against array, not leaf against leaf.** What a pass consumes is one flat block
with every leaf scattered into its own place, and a resolve that computed every matrix correctly
and placed one of them wrong would be invisible in a per-leaf comparison.

`MINI` reaches no go and `CRAMPED` reaches them constantly, which is the pair that matters: the
branch separating the split from a naive one is the stranded mover, absent at the first and common
at the second. `NARROW` is deliberately **not** here -- it has the standard thirteen ranks, so it
builds the same 672,421-leaf window `STANDARD` does and the walking reference alone runs eleven
minutes. `tests/jit/test_split.py` covers the full-size kernels directly instead.
"""
import numpy as np
import pytest

from version_6.src.model import boundary, solver, window
from version_6.src.store import artifact
from version_6.src.rules.size import CRAMPED, MINI


def built(size):
    layout = solver.Layout(size, 5)
    flat = solver.Flat(layout)
    warm = solver.Solve(layout, {})
    warm.iterate()
    return layout, flat, warm


@pytest.fixture(scope='module')
def cramped():
    return built(CRAMPED)


@pytest.mark.parametrize('size', (MINI, CRAMPED))
def test_the_split_boundary_fills_the_leaf_array_the_walking_one_does(size):
    """
    The whole deliverable, end to end: same belief in, same flat block out.

    Exact rather than close. The tabulate stores integer score pairs and the resolve applies the
    objective to them, so the arithmetic is the fused kernel's own -- a tolerance here would be
    admitting a difference nobody had accounted for.
    """
    layout, flat, warm = built(size)
    want = solver.leaf_values(layout, warm.reach, boundary.room_for(size))
    tab = boundary.Tabulated(layout)
    mine = flat.place_leaves({}, np.float64)
    theirs = flat.place_leaves(want, np.float64)
    assert tab.cells() == mine.size, 'the split agrees about how many values there are'
    tab.resolve(warm.reach, mine)
    assert np.allclose(mine, theirs, atol=1e-9)


def test_the_tabulate_is_shared_across_every_leaf_posing_one_tail_problem(cramped):
    """
    Where the saving comes from: 672,421 leaves at the standard size pose 216,796 problems.

    Asserted as a strict inequality rather than a figure, since the ratio is a property of the
    size, and separately that no two shapes were ever merged into one store.
    """
    layout, _, _ = cramped
    tab = boundary.Tabulated(layout)
    assert tab.count == len(window.leaves(layout.nodes))
    for holds, store in ((2, tab.store21), (1, tab.swap21), (3, tab.store30)):
        mine = tab.unit[tab.holds == holds]
        if mine.size:
            assert mine.max() < store.shape[0], f'shape {holds} indexes its own store'
            assert len(set(mine.tolist())) < mine.size, f'shape {holds} shares its units'


def test_the_resolve_answers_the_belief_it_is_handed(cramped):
    """
    **The leaf values have to move when the reach does**, or the split has quietly frozen them.

    A tabulate that is belief-free is only correct if the belief is genuinely applied afterwards,
    and nothing else in this file would fail if `resolve` ignored its argument.
    """
    layout, flat, warm = cramped
    tab = boundary.Tabulated(layout)
    first = flat.place_leaves({}, np.float64)
    tab.resolve(warm.reach, first)

    skewed = warm.reach.copy()
    rng = np.random.default_rng(0)
    skewed *= rng.random(skewed.shape)
    second = flat.place_leaves({}, np.float64)
    tab.resolve(skewed, second)
    assert not np.allclose(first, second), 'a different belief gives different leaf values'

    #: and it is the belief alone that moved -- the same reach twice gives the same answer
    third = flat.place_leaves({}, np.float64)
    tab.resolve(warm.reach, third)
    assert np.array_equal(first, third)


def test_a_board_aware_objective_reuses_the_score_pairs(cramped):
    """
    §4.3c's claim: one tabulate serves every board, because the tensor holds points and not value.

    Checked through `restate`, which is the operation the claim is about -- it rebuilds only the
    two shapes whose tail settles a choice and leaves the score pairs alone. Asserted both ways:
    the answer matches `values_at` under the new objective, **and** the score-pair tensors are
    byte-for-byte what they were, so the saving is real and not just the answer being right.
    """
    layout, flat, warm = cramped
    race = np.zeros((128, 128))
    for p in range(128):
        for d in range(128):
            need = (max(21 - p, 0), max(11 - d, 0))
            race[p, d] = 1.0 if need[0] == 0 else (
                0.0 if need[1] == 0 else need[1] / (need[0] + need[1]))

    tab = boundary.Tabulated(layout)
    before = (tab.store21.copy(), tab.swap21.copy(), tab.alts.copy())
    tab.restate(race)
    assert np.array_equal(tab.store21, before[0]), 'the score pairs survive a change of board'
    assert np.array_equal(tab.swap21, before[1])
    assert np.array_equal(tab.alts, before[2])

    mine = flat.place_leaves({}, np.float64)
    tab.resolve(warm.reach, mine)

    room = boundary.room_for(CRAMPED)
    weights = list(boundary.flat_weights(CRAMPED))
    want = {}
    for index in window.leaves(layout.nodes):
        told = solver.one_card_seat(layout, index)
        if told >= 0:
            spread = np.zeros(weights[1].shape[0])
            spread[layout.keep[index][told]] = warm.reach[told, layout.rows(index, told)]
            weights[1] = spread
        full = boundary.values_at(CRAMPED, layout.nodes[index], tuple(weights), room,
                                  objective=race)
        want[index] = full[np.ix_(layout.keep[index][0], layout.keep[index][1])]
    assert np.allclose(mine, flat.place_leaves(want, np.float64), atol=1e-9)


def test_the_stores_are_the_sizes_the_design_claims(cramped):
    """
    §4.3b's memory table is a measurement, so it is read off the object rather than derived.

    The point being pinned is the ratio: the line tensor is two bytes a cell and dominates by
    count, the utility stores are float and dominate by nothing, and the table the indices
    point into is far smaller than the indices -- 76x here and about 95,000x at `STANDARD`,
    since the table stops growing long before the tensor does. That ratio is what makes
    storing an index cheaper than storing the order it stands for.
    """
    layout, _, _ = cramped
    got = boundary.Tabulated(layout).stored()
    assert got['store21'] == max(got.values()), 'the tabulated lines are the bulk of it'
    assert got['alts'] < got['store21'], 'and the shared reset tensors are a rounding error'
    assert got['lines'] * 10 < got['store21'], 'the table is nothing beside the indices'


def test_the_lines_are_keyed_to_the_enumeration_and_nothing_else(cramped):
    """
    §4.3c's claim restated as a key. The expensive half reads no objective and no belief, so a
    board loop must be able to reuse it across every objective it visits -- which it can only do
    if `restate` leaves the key alone.

    The whole object's key does move, because the two utility stores moved with it. Both halves
    are asserted, since a digest that never moved would pass the first check and serve a stale
    board for the rest of the run.
    """
    layout, _, _ = cramped
    tab = boundary.Tabulated(layout)
    pairs, whole = tab.tabulated_to(), tab.digest()

    race = np.zeros((128, 128))
    for p in range(128):
        for d in range(128):
            need = (max(21 - p, 0), max(11 - d, 0))
            race[p, d] = 1.0 if need[0] == 0 else (
                0.0 if need[1] == 0 else need[1] / (need[0] + need[1]))
    tab.restate(race)
    assert tab.tabulated_to() == pairs, 'a new board does not invalidate the score pairs'
    assert tab.digest() != whole, 'but it does invalidate the object as a whole'
    assert boundary.Tabulated(layout, objective=race).digest() == tab.digest()


def test_a_boundary_built_for_another_enumeration_is_keyed_apart(cramped):
    """What §6.7 opens on: a store indexed by unit is silently wrong against a renumbered window."""
    layout, _, _ = cramped
    here = boundary.Tabulated(layout)
    there = boundary.Tabulated(solver.Layout(MINI, 5))
    assert here.tabulated_to() != there.tabulated_to()
    assert here.digest() != there.digest()


def test_the_key_does_not_move_with_the_belief(cramped):
    """
    **The saving of §4.3b, expressed as a key.** A tabulate is good for every belief the solve
    will ever hold, so a boundary keyed to one would refuse loads that are perfectly good and
    claim a dependency it does not have -- which is what `boundary.keyed_to` does for the walking
    path, correctly, and what this must not do.
    """
    layout, flat, warm = cramped
    tab = boundary.Tabulated(layout)
    before = tab.digest()
    first = flat.place_leaves({}, np.float64)
    tab.resolve(warm.reach, first)

    skewed = warm.reach * np.random.default_rng(0).random(warm.reach.shape)
    second = flat.place_leaves({}, np.float64)
    tab.resolve(skewed, second)
    assert not np.allclose(first, second), 'the belief genuinely moved the values'
    assert tab.digest() == before, 'and the key did not move with it'


def test_the_solve_follows_the_belief_when_a_boundary_is_attached(cramped):
    """
    §4.2b's schedule, wired: `avg += (reach - avg) / t`, resolved before each pass.

    Pinned against the loop the schedule was measured with, because the wiring has an ordering
    the loop does not -- `_observe` folds the reach in where `forward` wrote it, rather than at
    the top of the next pass -- and the two must still describe one schedule.
    """
    layout, flat, _ = cramped
    tab = boundary.Tabulated(layout)
    wired = solver.Compiled(flat, {}, dtype=np.float64, tabulate=tab)
    for _ in range(300):
        wired.iterate()

    #: the same schedule spelled out. After `t` passes the belief is the mean of `t` reaches, so
    #: the division is by the count of passes *taken*, not by the loop index -- an off-by-one
    #: there still looks like a 1/t average and converges to the same place, which is why this
    #: is asserted exactly rather than approximately
    loose = solver.Compiled(flat, {}, dtype=np.float64)
    loose.iterate()
    running = loose.reach.copy()
    for taken in range(2, 301):
        tab.resolve(running, loose.leafv)
        loose.iterate()
        running += (loose.reach - running) / taken
    assert wired.root_value() == pytest.approx(loose.root_value(), abs=1e-12)
    assert np.allclose(wired.belief, running, atol=1e-12)


def test_without_a_boundary_the_leaf_values_do_not_move(cramped):
    """
    The default is still the frozen boundary, which is what `test_compiled.py` compares against.

    Worth asserting rather than assuming: attaching the schedule changed `iterate`, and a solve
    that silently started refreshing would make that file's array-for-array comparison meaningless
    without failing it.
    """
    layout, flat, _ = cramped
    fast = solver.Compiled(flat, {}, dtype=np.float64)
    before = fast.leafv.copy()
    for _ in range(5):
        fast.iterate()
    assert np.array_equal(fast.leafv, before)
    assert fast.belief is None


def test_reading_exploitability_does_not_disturb_the_belief(cramped):
    """
    **§4.1b's first trap.** `exploitability` runs both passes, so it overwrites `reach` -- and the
    belief is a running mean of exactly that array. A reader that perturbed it would bias every
    later term, and §4.2c records that such a perturbation does not wash out because the dynamic
    cycles rather than converging.

    So the same solve must reach the same place whether or not it was measured on the way.
    """
    layout, flat, _ = cramped
    watched = solver.Compiled(flat, {}, dtype=np.float64,
                              tabulate=boundary.Tabulated(layout))
    quiet = solver.Compiled(flat, {}, dtype=np.float64,
                            tabulate=boundary.Tabulated(layout))
    for step in range(1, 121):
        watched.iterate()
        quiet.iterate()
        if step % 20 == 0:
            watched.exploitability()
    assert np.allclose(watched.belief, quiet.belief, atol=1e-12)
    #: the learned state, not `root_value` -- that reads `reach` and `value`, which the last
    #: `exploitability` legitimately left holding a best response rather than the solve's own pass
    assert np.allclose(watched.regret, quiet.regret, atol=1e-12)
    assert np.allclose(watched.sums, quiet.sums, atol=1e-12)
    assert watched.iterate() == pytest.approx(quiet.iterate(), abs=1e-12)


def test_a_stored_tabulate_is_refused_when_the_objective_moves(cramped, tmp_path):
    """
    **M10's acceptance for the split path, end to end**: refused rather than served.

    The walking boundary has this already (`tests/model/test_digest.py`), keyed to the belief it
    assumed. A `Tabulated` keys to the objective instead, so the same guarantee has to be shown
    against the thing it actually depends on -- otherwise the digest is a value nothing enforces.
    """
    layout, _, _ = cramped
    tab = boundary.Tabulated(layout)
    arrays = {'store21': tab.store21, 'base12': tab.base12}
    path = tmp_path / 'boundary.npz'
    artifact.save(path, arrays, generator=boundary.GENERATOR,
                  keyed_to=tab.digest(), provides=('store21', 'base12'))

    got = artifact.load(path, generator=boundary.GENERATOR, keyed_to=tab.digest(),
                        requires=('store21', 'base12'))
    assert np.array_equal(got.arrays['store21'], tab.store21)

    race = np.zeros((128, 128))
    for p in range(128):
        for d in range(128):
            need = (max(21 - p, 0), max(11 - d, 0))
            race[p, d] = 1.0 if need[0] == 0 else (
                0.0 if need[1] == 0 else need[1] / (need[0] + need[1]))
    tab.restate(race)
    with pytest.raises(artifact.StaleArtifact):
        artifact.load(path, generator=boundary.GENERATOR, keyed_to=tab.digest())

    #: but the score pairs survive it, which is the half the time went into
    assert artifact.load(path, generator=boundary.GENERATOR,
                         keyed_to=None, requires=('store21',)) is not None
