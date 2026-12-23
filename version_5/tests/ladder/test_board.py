"""
§9.6: measuring at a board, and the control that says the harness is unbiased.

A full-game ladder cannot resolve a claim about a thin region at any pair count -- one game in
roughly 215 touches the corner at all. So the game starts at a board, one seat's policy is swapped,
the opponent is held fixed, and the deck is shared between the two arms.

The control is the cheapest statement that any of that is trustworthy, and it belongs before a
claim rather than after a surprising one.
"""
import pytest

from version_5.src.ladder import board, rung
from version_5.src.model import shows
from version_5.src.rules.seats import Player, Seat, seating
from version_5.src.rules.size import MINI as SMALL

CORNER = 2 * (SMALL.target - 1)


@pytest.fixture(scope='module')
def rungs():
    return rung.Uniform(SMALL), rung.Heuristic(SMALL, shows.table_for(SMALL))


def test_a_deterministic_rung_makes_the_control_exact(rungs):
    """
    **The strongest form of §9.6's check.** A deterministic policy makes the two arms of a trial
    exact mirrors of one another, so any asymmetry in the driver, the seating join or the seeding
    shows up immediately and without sampling noise. version_4 pooled to 0.4997 over six cells;
    this is 0.5 exactly, or the harness is wrong.
    """
    _, simple = rungs
    for total in (CORNER, CORNER - 1, 200):
        got = board.control(simple, board.mirrored(total, SMALL), trials=60, seed=11, size=SMALL)
        assert got.rate == pytest.approx(0.5, abs=1e-12), f'at total {total}: {got!r}'
        assert got.bias == pytest.approx(0.0, abs=1e-12)


def test_a_stochastic_rung_passes_the_control_within_noise(rungs):
    """The same check where the answer is only statistical, which is the usual case."""
    anchor, _ = rungs
    got = board.control(anchor, board.mirrored(200, SMALL), trials=1500, seed=5, size=SMALL)
    assert got.clean, f'{got!r}'


def test_the_symmetry_has_to_cover_the_seat_and_not_only_the_scores(rungs):
    """
    The mistake this control was written with, recorded so it is not made again.

    A set of boards closed under swapping the two scores is not a symmetric set: seat one player as
    the pone throughout and the pone/dealer gap survives the pooling. At the corner that gap is the
    difference between 0.33 and 0.67, and it reads as a catastrophically biased harness.
    """
    _, simple = rungs
    cells = board.mirrored(CORNER, SMALL)
    assert cells == ((SMALL.target - 1, SMALL.target - 1),)

    from version_5.src.game import driver

    one_sided = []
    for at in range(400):
        left, right = simple.player(at), simple.player(at + 5000)
        who = seating(Player.FIRST)
        placed = {who[Seat.PONE]: cells[0][0], who[Seat.DEALER]: cells[0][1]}
        record = driver.play_game({Player.FIRST: left, Player.SECOND: right}, size=SMALL,
                                  first_dealer=Player.FIRST, opening=placed, seed=at)
        one_sided.append(1.0 if record.winner is who[Seat.PONE] else 0.0)
    seated = sum(one_sided) / len(one_sided)

    pooled = board.control(simple, cells, trials=200, seed=0, size=SMALL)
    assert pooled.rate == pytest.approx(0.5, abs=1e-12)
    assert seated < 0.45, (
        f'the pone wins {seated:.3f} at this board, so seating one player there throughout is not '
        f'a symmetric set and a control built that way reports cribbage as harness bias')


def test_the_diagonal_is_a_symmetric_set_by_construction():
    """`s_h + s_v = total` is closed under swapping the scores, which is what `mirrored` supplies."""
    for total in (CORNER, CORNER - 1, 150):
        cells = board.mirrored(total, SMALL)
        assert set(cells) == {(b, a) for a, b in cells}
        assert all(a + b == total for a, b in cells)


def test_a_comparison_is_paired_on_the_deck_and_fixes_the_opponent(rungs):
    """
    §9.6's differencing: the only thing that differs between the two arms is the policy under test.

    Asserted through the statistic rather than by inspection -- a comparison of a rung against
    *itself* must come out at zero with no discordant deals at all, because the two arms are then
    the same game twice.
    """
    anchor, simple = rungs
    cells = board.mirrored(CORNER - 1, SMALL)
    got = board.compare(('a', simple.player(1)), ('b', simple.player(1)),
                        ('foe', anchor.player(9)), cells[0], seat=Seat.PONE,
                        trials=80, seed=3, size=SMALL)
    assert got.discordant == 0, f'a rung against itself must never differ: {got!r}'
    assert got.edge == 0.0


def test_a_better_policy_shows_a_positive_edge_at_a_board(rungs):
    """The measurement §9.6 exists for, at the size where it is cheap to assert."""
    anchor, simple = rungs
    got = board.compare(('heuristic', simple.player(1)), ('uniform', anchor.player(2)),
                        ('uniform', anchor.player(3)), (0, 0), seat=Seat.PONE,
                        trials=600, seed=17, size=SMALL)
    assert got.edge > 0.0 and got.los > 0.95, f'{got!r}'
    assert got.discordant > 0, 'an edge with no discordant deals is arithmetic, not evidence'


def test_a_board_whose_outcome_no_policy_can_change_reports_exactly_nothing(rungs):
    """
    **A measured zero is not always a null result**, and near the target it usually is not one.

    At `(100, 120)` the dealer needs a single point and takes one whatever either seat does, so
    swapping a policy cannot change the outcome of any deal: the edge is exactly 0.0 with exactly
    zero discordant trials. That is a fact about the position, not a failure to resolve, and the
    discordant count is what tells the two apart -- a run reporting `0.0000 +/- 0.0000` has not
    measured a tie, it has measured a board where there was nothing to measure.

    §9.6 says a game started at a total of 239 or above is a single hand; this is the neighbouring
    fact, that a game started with either seat one point short is a decided one.
    """
    anchor, simple = rungs
    for seat in (Seat.PONE, Seat.DEALER):
        got = board.compare(('heuristic', simple.player(1)), ('uniform', anchor.player(2)),
                            ('uniform', anchor.player(3)), (100, SMALL.target - 1), seat=seat,
                            trials=200, seed=3, size=SMALL)
        assert got.discordant == 0 and got.edge == 0.0, f'{got!r}'
