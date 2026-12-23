"""
What the play leaves behind, per deal (DESIGN.md §4.3j).

A curved `W` has to see `paid + pegging + shows + crib` as one total, so the discard cannot be
handed the pegging as a *value* -- by the time it is a value, `W` has already been applied and
there is nothing the show can legally be added to (§4.3g). It has to be handed the distribution
of what the play **paid**, and after the play §5.3's remaining events are deterministic given the
keeps and the starter, so all that distribution has to carry is the board the play ends on.

Three claims, in the order they would fail quietly:

  * it is a **distribution** -- every deal's mass is one, so nothing was dropped or double-counted
    across the go edges where a reach splits;
  * it is the **same game** `pair_values` reports, contracted the same way, which is the only
    check that ties it to a solve rather than to itself;
  * it is **sparse**, which is the entire reason it is affordable at all.
"""
import numpy as np
import pytest

from version_6.src.jit import line as packing
from version_6.src.jit import cfr, sweep
from version_6.src.model import boundary, solver
from version_6.src.rules.size import CRAMPED, MINI

PONE, DEALER = 0, 1


def solved(size, steps=60):
    layout = solver.Layout(size, 5)
    flat = solver.Flat(layout)
    fast = solver.Compiled(flat, {}, dtype=np.float64, tabulate=boundary.Tabulated(layout))
    for _ in range(steps):
        fast.iterate()
    return fast


@pytest.fixture(scope='module')
def mini():
    return solved(MINI)


@pytest.fixture(scope='module')
def cramped():
    return solved(CRAMPED)


def spread_of(fast, dtype=np.float32):
    """
    The spread with its axes, as `(start, board, mass, rows, cols)`.

    `dtype` is the shipped one by default. The two tests below that hold the spread to 1e-12 ask
    for `float64` instead, because their claim is about the **arithmetic** -- that the reach
    splits once and that the resolve reaches every leaf -- and narrowing the store to `float32`
    is a storage decision that would put 1e-7 between two numbers the claim says are identical.
    `test_the_shipped_packing_costs_only_what_float32_costs` is where the narrowing is held.
    """
    start, board, mass = fast.pair_spread(dtype=dtype)
    rows, cols = (one.shape[0] for one in fast.pair_axes())
    return start, board, mass, rows, cols


@pytest.mark.parametrize('name', ('mini', 'cramped'))
def test_every_deal_leaves_exactly_one_board(name, request):
    """
    A deal's play ends somewhere, so its mass is one -- **exactly**, not nearly.

    This is the claim that fails first and silently. A reach splits at a go edge, where the
    acting seat is masked to the holdings that are stuck and the opponent to those that can or
    cannot answer, and a spread that gathered both branches would hand the discard a deal that
    happens 1.4 times. A tolerance here would admit precisely that.
    """
    start, _, mass, rows, cols = spread_of(request.getfixturevalue(name), dtype=np.float64)
    tot = np.array([mass[start[at]:start[at + 1]].sum() for at in range(rows * cols)])
    assert tot.shape[0] == rows * cols
    assert np.allclose(tot, 1.0, atol=1e-12), f'worst deal carries {tot.min()} to {tot.max()}'


@pytest.mark.parametrize('name', ('mini', 'cramped'))
def test_its_expectation_is_the_value_the_solve_reports(name, request):
    """
    **The one check that ties the spread to a solve rather than to itself.**

    Under the affine objective a board is worth its differential, so averaging the spread has to
    give back `pair_values` deal for deal. Held to 1e-12: both read the same frozen strategy and
    the same leaf array, so the two are the same arithmetic grouped differently and anything
    looser would hide a term.

    It is also what catches the spread reaching only *some* of the leaves. A report is written
    through the resolve, and two of the three leaf shapes are tabulated as finished utilities
    rather than as lines -- so a report that did not reach them would leave a board of nowhere
    there, which this would see as an expectation off by whole points rather than by 1e-12.
    """
    fast = request.getfixturevalue(name)
    start, board, mass, rows, cols = spread_of(fast, dtype=np.float64)

    #: the same belief on both sides, since the mover's choice at a leaf reads one. A spread
    #: runs its own pass under the average strategy and leaves the solve alone, so the
    #: comparison has to stand that pass up again -- and put the solve back afterwards
    held = (fast.reach.copy(), fast.leafv.copy(), fast.sigma.copy())
    f = fast.flat
    cfr.match(f.order, f.leafy, f.turn, f.wid, f.acts_n, f.reg_at, f.steps,
              fast.sums, fast.sigma)
    cfr.forward(*fast._structure(), fast.reach, fast.prior[PONE], fast.prior[DEALER],
                f.root, fast.buf_m, fast.buf_t)
    fast.tabulate.resolve(fast.reach, fast.leafv)
    want = fast.pair_values(sigma=fast.sigma, dtype=np.float64)
    fast.reach[:], fast.leafv[:], fast.sigma[:] = held

    #: widened first: the pack is unsigned, so the difference would wrap rather than go negative
    wide = board.astype(np.int64)
    diff = (wide // packing.BOARD) - (wide % packing.BOARD)
    got = np.array([(mass[start[at]:start[at + 1]] * diff[start[at]:start[at + 1]]).sum()
                    for at in range(rows * cols)]).reshape(rows, cols)
    assert np.allclose(got, want, atol=1e-12), f'worst deal is off by {np.abs(got - want).max()}'


@pytest.mark.parametrize('name', ('mini', 'cramped'))
def test_a_deal_reaches_few_of_the_boards_it_could(name, request):
    """
    **Sparsity is the design**, not an observation about it (§4.3j).

    §4.3g priced a dense distribution and found three billion numbers. What makes this
    affordable is that a frozen strategy puts mass on a few dozen lines, so a deal reaches a few
    dozen boards out of the thousands the window can produce. Asserted as a ratio rather than as
    a count, since the counts are size-specific and the ratio is the claim.
    """
    start, board, _, rows, cols = spread_of(request.getfixturevalue(name))
    counts = np.diff(start)
    assert counts.min() > 0, 'every deal reaches at least one board'
    assert counts.mean() < 0.2 * len(np.unique(board)), \
        'a deal reaches far fewer boards than the window does'


def test_the_board_reported_is_one_the_play_could_leave(cramped):
    """
    The report is a board and not a value, which is the thing no 2-D `W` could have expressed.

    So every entry has to unpack into a pair of scores that a hand could stand at: neither seat
    negative, neither past what the tail can pay onto the widest board the window carries. A
    value written where a board was expected would fail this rather than merely look odd, which
    is how the first cut of this was caught.

    **The ceiling is what carries that now**, since the store is `uint16`: a negative written
    into it wraps to something enormous rather than staying negative, so it fails on the upper
    bound instead of the lower. The lower bounds are kept because they cost nothing and would
    still speak if the pack ever widened back to a signed type.
    """
    fast = cramped
    _, board, _, _, _ = spread_of(fast)
    pone, dealer = board // packing.BOARD, board % packing.BOARD
    assert pone.min() >= 0 and dealer.min() >= 0
    ceiling = int(fast.tabulate.base.max()) + packing.MOST
    assert pone.max() <= ceiling and dealer.max() <= ceiling


def test_reporting_a_board_does_not_change_the_play(cramped):
    """
    §4.3a's two tables, held where §4.3j relies on them.

    The mover chooses on the objective and the board is read off the line that choice picked.
    Were the board passed as the objective instead, the mover would play to reach a board --
    a different game, and one whose spread would describe a solve nobody ran.

    Checked by resolving twice from the same belief and asserting the *values* are untouched by
    the presence of a report.
    """
    fast = cramped
    tab = fast.tabulate
    first = np.zeros(tab.cells(), dtype=np.float64)
    second = np.zeros(tab.cells(), dtype=np.float64)
    tab.resolve(fast.reach, first)
    tab.resolve(fast.reach, second, report=sweep.boarded_lines(tab.paids, tab.lines, tab.needs))
    assert not np.array_equal(first, second), 'the report really is a different functional'

    again = np.zeros(tab.cells(), dtype=np.float64)
    tab.resolve(fast.reach, again)
    assert np.array_equal(first, again), 'and asking for one left the values where they were'


def test_a_report_keyed_to_something_else_is_refused(cramped):
    """
    A report is keyed by base and line, and one keyed any other way indexes into nonsense.

    It would not raise on its own: a wrongly shaped table still has numbers in it, and every
    downstream check would agree on them. So the shape is asserted where it enters.
    """
    tab = cramped.tabulate
    leafv = np.zeros(tab.cells(), dtype=np.float64)
    with pytest.raises(ValueError, match='keyed'):
        tab.resolve(cramped.reach, leafv, report=boundary.affine_utility(CRAMPED))


def test_asking_for_a_spread_does_not_disturb_the_solve(cramped):
    """
    A measurement that perturbs the run it measures is worse than no measurement.

    `exploitability` had this exact fault and it cost a day of comparing numbers that had moved
    each other. A spread runs its own forward pass under the *average* strategy, which is not
    the strategy the next iteration continues from, so it takes its own reach rather than the
    solve's and puts `sigma` back.
    """
    before = {name: getattr(cramped, name).copy()
              for name in ('reach', 'leafv', 'sums', 'regret', 'sigma')}
    cramped.pair_spread()
    for name, was in before.items():
        assert np.array_equal(was, getattr(cramped, name)), f'{name} moved'


@pytest.mark.parametrize('name', ('mini', 'cramped'))
def test_the_shipped_packing_costs_only_what_float32_costs(name, request):
    """
    **What narrowing the store buys, and what it gives up** (§4.3j).

    The spread is the largest thing a curved discard carries -- 49.4M entries at `STANDARD` --
    and sixteen bytes an entry is 0.80 GiB against a 9.3 GiB peak. Six is 0.30. So the board is
    packed into a `uint16`, which is **exact** because `pone * BOARD + dealer` cannot exceed
    `BOARD * BOARD`, and the mass into a `float32`, which is not.

    Both halves are asserted, because they fail differently: the board has to come back bit for
    bit, and the mass has to come back inside `float32`'s own epsilon rather than inside some
    tolerance chosen to make the test pass. A reduction that had been run in `float32` instead of
    narrowed at the end would miss the second by the length of the longest deal.
    """
    fast = request.getfixturevalue(name)
    start, board, mass = fast.pair_spread()
    wide_start, wide_board, wide_mass = fast.pair_spread(dtype=np.float64)

    assert board.dtype == np.uint16 and mass.dtype == np.float32, 'the shipped dtypes'
    assert np.array_equal(start, wide_start), 'narrowing moved no entry between deals'
    assert np.array_equal(board.astype(np.int64), wide_board.astype(np.int64)), \
        'the board packs exactly, so it has to survive the round trip bit for bit'

    #: the mass is a sum of at most this many terms, so this is the error float32 is entitled to
    worst = int(np.diff(wide_start).max())
    assert np.abs(mass.astype(np.float64) - wide_mass).max() <= worst * np.finfo(np.float32).eps

    cells = board.shape[0]
    assert (board.nbytes + mass.nbytes) / cells == 6, 'six bytes an entry, not sixteen'
