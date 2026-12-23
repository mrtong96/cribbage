"""
The per-board loop (§18.6 W7).

The cheap checks are on the two pieces that could be silently backwards: **the crib recombination**,
which turns W6's basis into a per-candidate value, and **the direction each seat optimises**. Every
value in the tree is `W` to the pone, so the dealer maximises its own side by taking the smallest —
and a loop with that backwards still converges, to the fixed point of a dealer playing to lose. That
is §18.5's regret-sign mistake in a new place, so it gets a test rather than a comment.

The expensive one is that a round runs end to end, which is marked `slow` because it is a tree
build, a solve and a crib basis.
"""
import numpy as np
import pytest

from version_4.src.pegging import win_outer


class Discards:
    """A two-deal stub: one deal weighted heavily, with two candidate throws each."""

    keep_index = np.array([[0, 1], [1, 2]], dtype=np.int16)
    throw_class = np.array([[0, 1], [1, 0]], dtype=np.int16)
    weight = np.array([30, 10], dtype=np.int32)


def test_the_crib_recombines_onto_every_throw_class():
    """
    W6's basis, spent. A keep's value against a throw is that throw's crib dotted against the
    curve, and this is the only place the two meet.
    """
    curve = np.zeros((3, 2, 2))
    curve[:, 0, 0] = [0.1, 0.5, 0.9]              # keep 0, pone: better with a bigger crib
    curve[:, 1, 0] = [0.4, 0.4, 0.4]
    crib = np.zeros((2, 2, 64))
    crib[0, :, 0] = 1.0                            # class 0 always scores nothing
    crib[1, :, 2] = 1.0                            # class 1 always scores two
    got = win_outer.candidate_values(curve, crib)
    assert got.shape == (2, 2, 2)
    assert got[0, 0, 0] == pytest.approx(0.1)
    assert got[0, 1, 0] == pytest.approx(0.9)
    assert got[1, 0, 0] == pytest.approx(0.4)


def test_crib_mass_past_the_basis_folds_onto_the_last_column():
    """A crib bigger than the basis covers is rare and must not silently vanish."""
    curve = np.zeros((3, 1, 2))
    curve[:, 0, 0] = [0.0, 0.0, 1.0]
    crib = np.zeros((1, 2, 64))
    crib[0, :, 40] = 1.0                           # far past the basis
    got = win_outer.candidate_values(curve, crib)
    assert got[0, 0, 0] == pytest.approx(1.0), 'the mass was dropped instead of folded'


def test_the_two_seats_optimise_opposite_directions():
    """
    The whole tree is `W` to the pone, so the pone takes the largest and the dealer the smallest.

    One deal, so the choice and the distribution are the same thing. With several deals they are
    not: a seat's most common keep can be one it picked on the heavier deal rather than the one it
    prefers, which is a different question from the direction being right.
    """
    class OneDeal:
        keep_index = np.array([[0, 2]], dtype=np.int16)
        throw_class = np.array([[0, 0]], dtype=np.int16)
        weight = np.array([10], dtype=np.int32)

    values = np.zeros((3, 1, 2))
    values[0, 0, :] = 0.9
    values[2, 0, :] = 0.1
    got = win_outer.discard_update(values, OneDeal())

    assert got[:, 0].tolist() == [1.0, 0.0, 0.0], 'the pone did not take the largest'
    assert got[:, 1].tolist() == [0.0, 0.0, 1.0], 'the dealer did not take the smallest'


def test_the_keep_distribution_is_a_distribution():
    values = np.random.default_rng(0).random((3, 2, 2))
    got = win_outer.discard_update(values, Discards())
    assert got.shape == (3, 2)
    assert (got >= 0).all()
    assert got.sum(axis=0) == pytest.approx([1.0, 1.0])


def test_a_temperature_spreads_the_mass_a_greedy_choice_concentrates():
    """§9.2's rule: a policy served at zero visits nothing else, so coverage runs need the softmax."""
    values = np.zeros((3, 2, 2))
    values[0, 0, :] = 0.9
    values[1, 1, :] = 0.5
    values[2, 0, :] = 0.1
    greedy = win_outer.discard_update(values, Discards())
    warm = win_outer.discard_update(values, Discards(), temperature=0.5)
    assert (greedy > 0).sum() < (warm > 0).sum()


def test_the_round_summary_reports_the_window_both_ways():
    """A solved gap means nothing without the frozen one beside it (§18.5)."""
    got = win_outer.Round(index=1, value=0.42, frozen=0.0588, solved=0.0049, moved=0.004)
    text = str(got)
    assert '0.0588' in text and '0.0049' in text and '0.42' in text


def test_a_board_knows_whether_it_settled():
    board = win_outer.Board(score=(110, 110))
    assert not board.settled
    board.stopped = 'the keep distribution moved 0.0004, under 0.001'
    assert board.settled


@pytest.mark.slow
def test_one_board_runs_end_to_end():
    """
    The point of W7, at the smallest budget that still exercises every stage: the tree, the `W`
    leaves, the solve, the crib basis and the discard update.
    """
    kit = win_outer.tables()
    board = win_outer.solve_board((108, 112), kit, rounds=1, iterations=4, scores=6,
                                  verbose=False)
    assert len(board.rounds) == 1
    got = board.rounds[0]
    assert 0.0 <= got.value <= 1.0, 'the root is a win probability'
    assert got.frozen > got.solved, 'solving did not close any of the window'
    assert board.keep_dist.sum(axis=0) == pytest.approx([1.0, 1.0])
    assert got.response > 0.0, 'the discard did not move off the served distribution'


def test_the_response_gap_is_measured_against_the_belief_it_answered():
    """
    Before the update, not after. Undamped, a round *replaces* the belief with the response, so a
    distance measured afterwards reads zero by construction — which looks exactly like a loop that
    has settled and is the opposite of one.
    """
    got = win_outer.Round(index=0, value=0.4, frozen=0.05, solved=0.01, moved=0.02, response=0.0)
    assert 'response 0.000' in str(got)


@pytest.mark.slow
def test_damping_is_what_makes_the_loop_settle():
    """
    Both seats answering each other's last move at once does not converge. Measured at (110, 110)
    over six rounds: undamped, the keep movement flattened at 1.27 and then **rose**, at ratios
    0.88, 0.95, 0.97, 1.01, 1.02. §6.1's discard solver damps for the same reason, and §18.5 records
    this project making and undoing the same mistake once already.

    Asserted on the *values*, which is what the stopping rule reads and what the next round
    consumes. A damped run at this budget is not converged; it only has to be heading the right way.
    """
    kit = win_outer.tables()
    steady = win_outer.solve_board((108, 112), kit, rounds=3, iterations=4, scores=6,
                                   damping=True, verbose=False)
    swung = win_outer.solve_board((108, 112), kit, rounds=3, iterations=4, scores=6,
                                  damping=False, verbose=False)
    assert steady.rounds[-1].moved < swung.rounds[-1].moved, (
        [r.moved for r in steady.rounds], [r.moved for r in swung.rounds])


def test_folding_keeps_the_mass_and_never_renormalises():
    """
    The basis's last vector is "the crib alone carried the dealer over", and every larger crib is
    that same vector — so the mass past the basis belongs on it. Truncating instead would drop mass
    and price every candidate against a crib that scores less than it really does.
    """
    dist = np.zeros(64)
    dist[0], dist[5], dist[40] = 0.5, 0.3, 0.2
    got = win_outer.fold(dist, 3)
    assert got.shape == (3,)
    assert got.sum() == pytest.approx(1.0)
    assert got[2] == pytest.approx(0.5), 'both the five and the forty land on the last column'


def test_folding_a_basis_shorter_than_the_board_needs():
    """
    `crib_curve` shortens the basis near the target, so a caller must fold to what came back rather
    than to what it asked for. At (120, 120) that is two vectors against a requested twenty-four.
    """
    crib = np.zeros((2, 2, 64))
    crib[:, :, 0] = 0.25
    crib[:, :, 9] = 0.75
    got = win_outer.fold(crib, 2)
    assert got.shape == (2, 2, 2)
    assert got[..., 1] == pytest.approx(0.75)
    assert got.sum(axis=-1) == pytest.approx(np.ones((2, 2)))
