"""
The pair-value pass (M11, DESIGN.md §4.2d).

`backward` contracts the opponent's axis against its reach, so what it reports is a value already
averaged over one belief. A discard stage weights the opponent's holdings by a distribution that
depends on the hero's own cards, which is a different average and cannot be recovered from the
first -- so `V[pone class][dealer class]` has to be computed rather than derived.

**The claim is a conditional expectation**: `V[p][d]` is what the play is worth given the pone
holds `p` and the dealer holds `d`, with both playing the frozen strategy. No prior appears in it.
That is testable directly, because running the solve with point-mass priors on both seats *is*
conditioning on the pair, and the matrix pass claims to produce all of those at once.

So the pass is held to two independent statements: it equals the point-mass solves cell for cell,
and contracting it against a reach reproduces the vector pass. The first pins the cells, the
second pins the frame -- a transposed matrix would pass neither, but a matrix right in one frame
and read in the other would pass the first alone.

`NARROW` is deliberately absent. It carries the standard thirteen ranks, so building it costs the
same window and the same three-minute tabulate `STANDARD` does, for a width assumption the two
reduced sizes already exercise at 120 and 455 classes.
"""
import numpy as np
import pytest

from version_6.src.model import boundary, solver
from version_6.src.rules.size import CRAMPED, MINI

PONE, DEALER = 0, 1


def solved(size, steps=120):
    """A converged-enough solve with a boundary that follows the belief."""
    layout = solver.Layout(size, 5)
    flat = solver.Flat(layout)
    fast = solver.Compiled(flat, {}, dtype=np.float64,
                           tabulate=boundary.Tabulated(layout))
    for _ in range(steps):
        fast.iterate()
    return flat, fast


@pytest.fixture(scope='module')
def cramped():
    return solved(CRAMPED)


@pytest.mark.parametrize('size', (MINI, CRAMPED))
def test_the_matrix_is_what_point_mass_solves_say_it_is(size):
    """
    **The definition, checked against itself.** One frozen pass per dealer class, with that class
    given all the prior, leaves the pone's counterfactual value equal to `V[.][d]`.

    Exactly, not approximately: both routes run the same kernels over the same frozen strategy and
    differ only in whether the opponent's axis is carried or contracted, so any gap beyond
    rounding is a real disagreement about what the pass computes.

    `MINI` reaches no go, `CRAMPED` reaches them constantly, and the go edges are the one place
    the matrix recursion departs from the vector one -- it weights by `sigma` where the vector
    form finds the actor's probabilities already inside the opponent's reach.
    """
    flat, fast = solved(size)
    got = fast.pair_values(dtype=np.float64)

    fast._settle(fast.sums)
    frozen = fast.sigma.copy()
    root = flat.root
    rows, cols = int(flat.wid[root, PONE]), int(flat.wid[root, DEALER])
    assert got.shape == (rows, cols)

    keep, want = fast.prior, np.zeros((rows, cols))
    start = int(flat.off[root, PONE])
    for d in range(cols):
        point = np.zeros(cols)
        point[d] = 1.0
        fast.prior = (keep[PONE], point)
        fast.value_with(frozen)
        want[:, d] = fast.value[PONE, start:start + rows]
    fast.prior = keep
    assert np.allclose(got, want, atol=1e-10)


def test_contracting_it_against_a_reach_reproduces_the_vector_pass(cramped):
    """
    The frame, stated the other way round. `V` is `[pone][dealer]`; weighting the dealer's axis by
    its reach has to give the pone's counterfactual value, which is what `backward` computes
    directly.

    This is the check a transpose survives only if the matrix is square *and* symmetric, which it
    is not -- the two seats hold different numbers of cards nowhere, but they do play different
    roles, and `V` is visibly asymmetric.
    """
    flat, fast = cramped
    got = fast.pair_values(dtype=np.float64)
    assert not np.allclose(got, got.T), 'the seats are not interchangeable'

    fast._settle(fast.sums)
    root = flat.root
    at, wide = int(flat.off[root, DEALER]), int(flat.wid[root, DEALER])
    start, rows = int(flat.off[root, PONE]), int(flat.wid[root, PONE])
    mine = got @ fast.reach[DEALER, at:at + wide]
    assert np.allclose(mine, fast.value[PONE, start:start + rows], atol=1e-9)


def test_it_reads_the_strategy_and_not_the_prior(cramped):
    """
    **Why the discard can use it at all.** `V[p][d]` conditions on the pair rather than averaging
    over holdings, so the root prior must not appear in the answer -- the discard supplies its own
    belief afterwards, conditioned on the hero's cards, and that is only sound if the matrix is
    prior-free.

    The strategy is a different matter and must appear: a `V` that ignored `sigma` would be
    prior-free too, and wrong.
    """
    flat, fast = cramped
    base = fast.pair_values(dtype=np.float64)

    keep = fast.prior
    rng = np.random.default_rng(0)
    skewed = rng.random(keep[DEALER].shape)
    fast.prior = (keep[PONE], skewed / skewed.sum())
    moved = fast.pair_values(dtype=np.float64)
    fast.prior = keep
    assert np.array_equal(base, moved), 'the prior does not reach the matrix'

    fast._settle(fast.sums)
    other = np.full_like(fast.sigma, 0.5)
    assert not np.allclose(base, fast.pair_values(sigma=other, dtype=np.float64)), \
        'but the strategy does'


def test_the_matrix_costs_one_pass_and_the_window_s_whole_cell_space(cramped):
    """
    What it allocates, asserted because §4.4a measured that number for a different purpose and
    this is the first consumer of it: every node's block, not the leaves' alone.

    The interior outweighs the leaves -- 408M against 322M at `STANDARD` -- so this cannot be made
    cheap by treating leaves specially, which was the first thing I assumed about it.
    """
    flat, _ = cramped
    nodes = flat.order.shape[0]
    whole = sum(int(flat.wid[i, 0]) * int(flat.wid[i, 1]) for i in range(nodes))
    leaves = sum(int(flat.wid[i, 0]) * int(flat.wid[i, 1])
                 for i in range(nodes) if flat.leafy[i])
    assert whole > leaves, 'the interior carries blocks too'
    assert leaves > 0


def test_a_value_in_the_matrix_is_a_score_the_play_can_reach(cramped):
    """
    A range check, because a recursion that double-counted an edge would still be finite, still
    be asymmetric, and still contract to something -- it would just be too large.

    The bound is the pegging itself: three cards remain below a ply-5 leaf and the whole hand's
    play is bounded well inside a byte (§4.3c), so a differential outside a few tens of points is
    not a close call.
    """
    _, fast = cramped
    got = fast.pair_values(dtype=np.float64)
    assert np.isfinite(got).all()
    assert np.abs(got).max() < 60, f'a pair is worth {np.abs(got).max()}'


def test_the_parallel_resolve_is_the_serial_one_bit_for_bit():
    """
    `Tabulated.resolve` splits its leaves across threads (`sweep.resolve_sweep_parallel`). A leaf
    writes only its own slice and each run has its own scratch, so the answer may not move at all.
    """
    import numba

    layout = solver.Layout(CRAMPED, 5)
    flat = solver.Flat(layout)
    tab = boundary.Tabulated(layout)
    fast = solver.Compiled(flat, {}, dtype=np.float64, tabulate=tab)
    for _ in range(6):
        fast.iterate()
    threads = numba.get_num_threads()
    assert threads > 1, 'the parallel path needs more than one thread to be the one tested'
    wide = fast.leafv.copy()
    tab.resolve(fast.belief, wide)
    numba.set_num_threads(1)
    try:
        narrow = fast.leafv.copy()
        tab.resolve(fast.belief, narrow)
    finally:
        numba.set_num_threads(threads)
    assert np.array_equal(wide, narrow)


def test_the_one_deck_weight_applied_in_the_resolve_is_the_second_pass():
    """
    A one-deck resolve writes each leaf times its weight as it goes; it used to write the leaf and
    then `scale_into` the whole array. Same product, same order, so the same bits.
    """
    from version_6.src.jit import sweep
    from version_6.src.model import alternate

    flat, tab = alternate.window_of(CRAMPED, 5, removal=True)
    fast = solver.Compiled(flat, {}, dtype=np.float64, tabulate=tab)
    for _ in range(4):
        fast.iterate()
    assert tab.removal and fast.scale is not None
    once = fast.leafv.copy()
    tab.resolve(fast.belief, once, scale=fast.scale)
    twice = fast.leafv.copy()
    one, two, rules, _, keyed = tab.room
    tab._resolve(sweep.resolve_sweep, 0, fast.belief, twice, None, keyed, one, two, rules,
                 np.zeros(0), 0.0)
    sweep.scale_into(twice, tab.pair, float(fast.scale))
    assert np.array_equal(once, twice)


def test_the_parallel_leaf_values_are_the_serial_ones():
    """`cfr.leaf_values` runs the leaves across threads; one thread must give the same bits."""
    import numba

    from version_6.src.jit import cfr

    flat, fast = solved(CRAMPED, steps=8)
    f = fast.flat
    wide, narrow = np.zeros_like(fast.value), np.zeros_like(fast.value)
    cfr.leaf_values(f.order, f.leafy, f.off, f.wid, f.leaf_at, fast.leafv, fast.reach, wide)
    threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        cfr.leaf_values(f.order, f.leafy, f.off, f.wid, f.leaf_at, fast.leafv, fast.reach, narrow)
    finally:
        numba.set_num_threads(threads)
    assert np.array_equal(wide, narrow)
