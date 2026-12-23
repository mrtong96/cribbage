"""
Exploitability (M9's acceptance, DESIGN.md §4.1b).

`epsilon` is the real thing rather than a proxy: one seat's average strategy is frozen, the other
best-responds, and the gap is what the frozen seat leaves on the table. Two of them, one per seat,
and their sum is the duality gap the solve is converging on.

**Against the opponent's mixed strategy, not a purified one.** Replacing the frozen seat's mixture
with its most likely action would measure an easier game and flatter the solver exactly where
mixing is doing the work.

The claim that matters is not that the number falls -- a number can fall for many reasons -- but
that it *is* a best response: no other strategy scores better against the same frozen opponent.
That is checked directly.
"""
import numpy as np
import pytest

from version_6.src.model import boundary, solver
from version_6.src.rules.size import CRAMPED, MINI

PLIES = 5


def ready(size):
    layout = solver.Layout(size, PLIES)
    warm = solver.Solve(layout, {})
    warm.iterate()
    leaves = solver.leaf_values(layout, warm.reach, boundary.room_for(size))
    solve = solver.Compiled(solver.Flat(layout), leaves)
    return layout, solve


@pytest.fixture(scope='module')
def solved():
    layout, solve = ready(CRAMPED)
    for _ in range(200):
        solve.iterate()
    return layout, solve


@pytest.fixture(scope='module')
def quiet():
    layout, solve = ready(MINI)
    for _ in range(100):
        solve.iterate()
    return layout, solve


def test_epsilon_falls(solved):
    """
    M9's acceptance, said as a measurement.

    Checked at widely spaced counts rather than every step, because CFR's guarantee is on the
    average strategy over time and a single iteration may go either way.
    """
    layout, _ = ready(CRAMPED)
    _, solve = ready(CRAMPED)
    marks, done = [], 0
    for target in (10, 100, 1000):
        while done < target:
            solve.iterate()
            done += 1
        pone, dealer, _ = solve.exploitability()
        marks.append(pone + dealer)
    assert marks[0] > marks[1] > marks[2], f'epsilon did not fall: {marks}'
    assert marks[-1] < marks[0] / 10, 'and it fell by more than a rounding'


@pytest.mark.parametrize('which', ['solved', 'quiet'])
def test_neither_seat_can_be_exploited_for_less_than_nothing(request, which):
    """A best response cannot do worse than the strategy it replaces, so both gaps are positive."""
    _, solve = request.getfixturevalue(which)
    pone, dealer, value = solve.exploitability()
    assert pone >= -1e-9 and dealer >= -1e-9
    assert np.isfinite(value)


@pytest.mark.parametrize('which', ['solved', 'quiet'])
def test_the_best_response_beats_everything_else_tried(request, which):
    """
    **The claim `epsilon` rests on.** Against the same frozen opponent, no other strategy for the
    responder scores better -- otherwise the gap is an underestimate and means nothing.

    Checked against the average itself and against random profiles, which is weaker than a proof
    and stronger than taking the maximiser's word for it.
    """
    layout, solve = request.getfixturevalue(which)
    pone, dealer, value = solve.exploitability()
    average = solve.sigma.copy()
    rng = np.random.default_rng(0)
    assert solve.value_with(average) == pytest.approx(value, abs=1e-9)

    for seat, gap, better in ((0, pone, 1.0), (1, dealer, -1.0)):
        best = value + better * gap
        for _ in range(4):
            mixed = average.copy()
            for index in range(len(layout.nodes)):
                node = layout.nodes[index]
                if node.leaf or node.turn != seat or not node.acts:
                    continue
                rows, cols = layout.shape_at(index)
                block = rng.random((rows, cols)) * (solve.flat.steps[
                    layout.block(index)].reshape(rows, cols) >= 0)
                total = block.sum(axis=1, keepdims=True)
                mixed[layout.block(index)] = np.where(
                    total > 0, block / np.maximum(total, 1e-300), 0.0).reshape(-1)
            got = solve.value_with(mixed)
            assert better * got <= better * best + 1e-9, \
                f'seat {seat}: a random strategy scored {got} against a best of {best}'


def test_measuring_does_not_disturb_the_solve(solved):
    """Reading the strategy must not change it, or the next iteration is solving something else."""
    _, solve = solved
    regret, sums, played = solve.regret.copy(), solve.sums.copy(), solve.played
    solve.exploitability()
    assert np.array_equal(solve.regret, regret)
    assert np.array_equal(solve.sums, sums)
    assert solve.played == played


def test_the_two_gaps_bracket_the_value(solved):
    """Equivalent to both being positive, and the form the duality gap is usually written in."""
    _, solve = solved
    pone, dealer, value = solve.exploitability()
    assert value + pone >= value >= value - dealer


def race_table(board, width: int = 128) -> np.ndarray:
    """
    A board-aware `W`: how likely the pone is to get there first from `board`, crudely.

    Not a model of anything -- a real `W` is a lattice lookup (§5.1) -- but it has the two
    properties an affine table lacks. It **saturates**, so it is bounded, and it is **not a
    function of the differential**: what matters is how far each seat still has to go, so two
    boards paying the same difference from different totals are worth different amounts.
    """
    got = np.zeros((width, width))
    for pone in range(width):
        for dealer in range(width):
            left = (max(board[0] - pone, 0), max(board[1] - dealer, 0))
            got[pone, dealer] = (1.0 if left[0] == 0 else
                                 0.0 if left[1] == 0 else
                                 left[1] / (left[0] + left[1]))
    return got


@pytest.fixture(scope='module')
def raced():
    """`CRAMPED` solved under a board-aware objective, from a board the window can finish from."""
    size, need = CRAMPED, (21, 11)
    layout = solver.Layout(size, PLIES)
    table = race_table(need)
    tab = boundary.Tabulated(layout, objective=table, needs=need)
    solve = solver.Compiled(solver.Flat(layout), {}, dtype=np.float64, tabulate=tab)
    marks = {}
    for at in range(1, 161):
        solve.iterate()
        if at in (20, 160):
            marks[at] = solve.exploitability()
    return solve, marks


def test_a_curved_objective_solves_end_to_end(raced):
    """
    **§4.3's rule, carried the whole way rather than a component at a time** (§4.3g, §4.3l).

    Every piece of this is separately held to a non-affine objective -- the leaf kernel against
    the readable model, the readable model against the oracle, the tabulate's re-key, the
    discard's walk -- and nothing ran a **solve** under one. §4.3g measured it once and wrote the
    numbers in the design, which is not the same as a test: a measurement in a document cannot
    fail when the code changes under it.

    What a win objective makes checkable that points cannot: the value is a **probability**, so
    it is bounded by construction and any leak -- a line summed past a crossing, a prefix added
    twice, a table read off by a row -- leaves the interval instead of merely looking large.
    """
    solve, _ = raced
    assert np.isfinite(solve.value).all()
    assert solve.value.min() >= -1e-9 and solve.value.max() <= 1.0 + 1e-9, \
        'a win probability that leaves [0, 1] is a leak, not a bad strategy'
    root = solve.root_value()
    assert 0.0 <= root <= 1.0
    assert 1e-6 < root < 1.0 - 1e-6, 'and the board is a real race rather than already decided'


def test_a_curved_objective_converges_like_an_affine_one(raced):
    """
    `epsilon` is in the objective's own units, so under a win objective it is a probability too --
    and it still has to fall. A kernel that read the table but ignored it when choosing would give
    a bounded value that never converged.
    """
    _, marks = raced
    early, late = marks[20], marks[160]
    assert sum(late[:2]) < sum(early[:2]), 'the duality gap closes'
    for gap in late[:2]:
        assert gap >= -1e-9, 'a best response cannot do worse than the strategy it replaces'
        assert gap <= 1.0 + 1e-9, 'and a gap in probabilities cannot exceed one'
