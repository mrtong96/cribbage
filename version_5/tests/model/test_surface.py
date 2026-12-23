"""
§8's sweep: the order that makes each board exact, and the bookkeeping that keeps it honest.

The claims here are structural rather than numerical. Whether a board's value is *right* is §7.4's
audit and not a unit test; what this file holds the line on is that the boards are visited in an
order §5.7 licenses, that one solve lands in the two cells §4.3 says it fixes and not their
transposes, that a partial surface can say which cells it has filled, and that the stopping rule
reports what it actually measured.

**The seat/role pairs are the point.** §4.3 calls the confusion between them the source of seven
version_3 bugs, and the failure mode is quiet: a value written into the transposed cell is still a
plausible number in a plausible place. Three tests here exist only to make that mistake loud.
"""
import numpy as np
import pytest

from version_5.src.model import bulk as bulkmod
from version_5.src.model import loop
from version_5.src.model import surface
from version_5.src.model.board import Lattice
from version_5.src.model.tabular import Tabular
from version_5.src.rules.seats import Seat, slot_of
from version_5.src.rules.size import TINY as SMALL

#: what a board's checkpoint is keyed against beside the lattice -- any tuple will do
SPEC = (2_000, 1.0, 1)


@pytest.fixture(scope='module')
def tiny():
    """
    A board loop small enough to sweep several boards inside a test.

    **`TINY` and not `MINI`, because the cost here is the boundary and not the solve.** Building a
    board's boundary enumerates a seat's keeps against its opponent's, so it falls with the hand
    and is untouched by `rounds=2, iterations=6` already being as small as they go. Every claim in
    this file is structural, so the game underneath only has to be a legal one.
    """
    frozen = Tabular(SMALL)
    frozen.train(SPEC[0], temperature=SPEC[1], seed=SPEC[2])
    return frozen, bulkmod.representatives(SMALL)[:24]


def band(size, count):
    """The top `count` diagonals -- the corner and inwards, which is where a partial run starts."""
    return dict(top=(surface.live(size) - 1) * 2, count=count)


def swept(tiny, count=2, **kw):
    frozen, hands = tiny
    return surface.sweep(SMALL, frozen, rounds=2, iterations=6, hands=hands, spec=SPEC,
                         **band(SMALL, count), **kw)


# --- the order -------------------------------------------------------------------------------

def test_every_board_is_visited_once_in_descending_total():
    """
    §5.7's induction is the order, not a scheduling choice: a successor is always already solved.

    Checked as a *partition* rather than a walk. The dangerous failure is a board that appears on
    two diagonals or on none, and either reads as a working sweep -- the first re-solves a board
    with a surface that moved under it, the second leaves a hole every later board reads through.
    """
    rows = surface.diagonals(SMALL)
    seen = [one for row in rows for one in row]
    n = surface.live(SMALL)
    assert sorted(seen) == sorted((h, v) for h in range(n) for v in range(n))
    assert len(seen) == len(set(seen)) == n * n

    totals = [row[0][0] + row[0][1] for row in rows]
    assert totals == sorted(totals, reverse=True)
    for row, total in zip(rows, totals):
        assert all(one[0] + one[1] == total for one in row)


def test_no_board_on_a_diagonal_is_another_s_successor():
    """
    What licenses solving a diagonal together (§8.2), and it rests on §3.4 rather than on hardware.

    A hand awards at least one point, so a successor's total is strictly larger -- and every board
    on one diagonal shares a total. Stated here because `sweep` hands a whole diagonal the same
    snapshot, and that is only sound if nothing in it reads what another board in it writes.
    """
    for row in surface.diagonals(SMALL):
        assert len({one[0] + one[1] for one in row}) == 1


def test_a_band_is_the_top_of_the_order_and_not_a_slice_of_it():
    """`top`/`count` run §8.7's band -- the endgame first, which is where the EV fallback is worst."""
    whole = surface.diagonals(SMALL)
    got = surface.diagonals(SMALL, **band(SMALL, 3))
    assert got == whole[:3]
    assert got[0] == [(surface.live(SMALL) - 1, surface.live(SMALL) - 1)]


# --- the two cells one solve fixes -----------------------------------------------------------

def test_one_solve_fills_the_board_and_its_transpose_in_the_other_seat():
    """§4.3's arithmetic: 14,641 solves for 29,282 states, which §8's budget is built on."""
    lattice = Lattice.of(SMALL)
    surface.write(lattice, (100, 90), 0.4)
    assert lattice.values[100, 90, slot_of(Seat.PONE)] == pytest.approx(0.4)
    assert lattice.values[90, 100, slot_of(Seat.DEALER)] == pytest.approx(0.6)


def test_the_dealer_plane_is_masked_by_the_transpose_of_what_was_solved():
    """
    `written_cells` is not `seen`, and using one for the other is §4.3's confusion in mask form.

    A solve at `(p, d)` writes the dealer's cell at `(d, p)`, so masking the dealer plane with
    `seen` marks cells that were never written and leaves the written ones unmarked -- which makes
    §8.5's checks scan zeros and skip values, i.e. exactly backwards.
    """
    seen = np.zeros((surface.live(SMALL), surface.live(SMALL)), dtype=bool)
    seen[100, 90] = True
    got = surface.written_cells(seen)
    assert got[100, 90, slot_of(Seat.PONE)]
    assert got[90, 100, slot_of(Seat.DEALER)]
    assert not got[90, 100, slot_of(Seat.PONE)]
    assert not got[100, 90, slot_of(Seat.DEALER)]


def test_monotonicity_catches_a_value_put_in_the_transposed_cell():
    """
    §8.5's live check, and the reason it is worth more than it looks.

    A transposed write barely moves any number -- the lattice still holds win probabilities, in
    range, summing to one across the seats -- so nothing about the *values* looks wrong. It breaks
    the ordering immediately, which is what this catches.
    """
    size = SMALL
    lattice = Lattice.affine(size)
    seen = np.ones((surface.live(size), surface.live(size)), dtype=bool)
    worst, _ = surface.monotone(lattice, seen)
    assert worst == pytest.approx(0.0, abs=1e-12)

    p, d = 60, 40
    lattice.values[p, d, slot_of(Seat.PONE)] = lattice.values[d, p, slot_of(Seat.PONE)]
    worst, where = surface.monotone(lattice, seen)
    assert worst > 0.0
    assert where[1] == slot_of(Seat.PONE)


def test_monotonicity_scans_written_cells_and_not_whatever_is_non_zero():
    """
    A written cell can legitimately hold zero, so `> 0` is a guess where the mask is a fact.

    An unwritten cell reads as zero and would break the ordering against every written neighbour,
    which is how a sweep two boards in reports a violation of the full range and every later one
    does too.
    """
    lattice = Lattice.of(SMALL)
    seen = np.zeros((surface.live(SMALL), surface.live(SMALL)), dtype=bool)
    surface.write(lattice, (100, 90), 0.0)
    seen[100, 90] = True
    surface.write(lattice, (99, 90), 0.0)
    seen[99, 90] = True
    worst, where = surface.monotone(lattice, seen)
    assert worst == pytest.approx(0.0), where


# --- what a board reports --------------------------------------------------------------------

def made(against, pone=0.0, dealer=0.0, gap=0.0):
    """
    A `Solved` whose trace carries a given `against` trajectory.

    `gap` sets `W - against` -- the fixed-point gap, which is the second thing `met` now tests and
    which defaults to zero so a caller varying only the value gets the trajectory it asked for.
    """
    return surface.Solved((1, 1), against[-1], pone, dealer, len(against), surface.CAPPED, 0.0,
                          tuple((pone, dealer, one + gap, one) for one in against))


def test_a_board_is_settled_on_its_value_and_not_on_the_head_s_gaps():
    """
    The bar is the number §5.7 writes into the lattice, not the one the inner solve converged on.

    `pone`/`dealer` are one round's CFR gaps: they say the *play* best-responded to the belief it
    was handed, and they are small from the first round at most boards while the discard and the
    belief are still moving by whole percent. A board stopping on those has converged an inner loop
    and called the outer one done.
    """
    moving = made([0.30, 0.34, 0.38, 0.34, 0.38], pone=1e-9, dealer=1e-9)
    assert not moving.met(1e-3)

    still = made([0.30, 0.3002, 0.3001, 0.3002, 0.3001], pone=0.5, dealer=0.5)
    assert still.met(1e-3)


def test_a_flat_value_with_a_live_fixed_point_gap_is_not_settled():
    """
    **The failure this rule was tightened for.** `W` prices the play against the damped belief and
    `against` against the joint this round's throws induce; at a fixed point they are the same
    distribution, so a difference proves the loop is not at one -- whatever the value is doing.

    Measured, and it is not a corner case: `(119, 120)` and `(120, 119)` were recorded as settled at
    eight and six rounds with their values ranging 0.00073 and 0.00085 while `W - against` sat at
    0.0037, and the corner had needed fifteen rounds to reach half that.
    """
    still = made([0.30, 0.3002, 0.3001, 0.3002, 0.3001], gap=0.0037)
    assert still.spread(5) < 1e-3, 'the value has stopped moving, which is the trap'
    assert still.gap(5) == pytest.approx(0.0037)
    assert not still.met(1e-3)

    closed = made([0.30, 0.3002, 0.3001, 0.3002, 0.3001], gap=0.0004)
    assert closed.met(1e-3)


def test_five_rounds_not_three():
    """
    A three-round window catches a quiet patch in an oscillating series often enough to matter.

    The series below drifts by 0.004 over six rounds while any three consecutive rounds of it span
    less than the bar -- which is exactly how a drifting board passes a range test.
    """
    drifting = [0.3000, 0.3005, 0.3002, 0.3020, 0.3025, 0.3022, 0.3040]
    assert surface.PATIENCE == 5
    assert made(drifting[:3]).spread(3) < 1e-3, 'three rounds of it look settled'
    assert made(drifting).spread(5) > 1e-3, 'five do not'
    assert not made(drifting).met(1e-3)


def test_the_bar_is_a_range_and_not_a_step():
    """
    A value alternating between two numbers has a small step every other round and has not settled.

    §5.9's whole complaint about stopping rules is that a proxy can go small for the wrong reason,
    and a per-round difference is the proxy that goes small for this one.
    """
    swinging = made([0.30, 0.35, 0.30, 0.35])
    assert abs(swinging.trace[-1][3] - swinging.trace[-3][3]) == pytest.approx(0.0)
    assert not swinging.met(1e-3, patience=3)


def test_too_few_rounds_is_not_settled():
    """`patience` rounds or it has not been shown, rather than a one-round run reading as converged."""
    assert np.isnan(made([0.3]).spread(3))
    assert not made([0.3]).met(1e-3, patience=3)
    assert not made([0.3, 0.3]).met(1e-3, patience=3)


def test_a_round_without_against_cannot_settle_a_board():
    """
    `against` is `nan` on a round restored from a checkpoint written before it existed (§6.7).

    That has to read as "not shown" and not as a comparison against `nan`, which is false for every
    operator and would make such a board silently capped -- or, with the comparison the other way
    round, silently converged.
    """
    got = made([0.30, float('nan'), 0.30])
    assert np.isnan(got.spread(3))
    assert not got.met(1e-3, patience=3)


def test_a_board_writes_the_value_it_would_serve(tiny):
    """
    `Solved.value` is `BoardRound.against`, not `BoardRound.value` -- §5.7's number.

    The two price the solved play against different opponents: `value` against the damped belief,
    which is a running average over the rounds before it, and `against` against the keep joint this
    round's own throws induce. They agree at a fixed point; away from one the belief lags, and it is
    the lagging one this used to write.
    """
    frozen, hands = tiny
    got = surface.solve(SMALL, frozen, (120, 120), Lattice.of(SMALL), rounds=2, iterations=6,
                        hands=hands, spec=SPEC)
    rounds = loop.at_board(SMALL, frozen, (120, 120), Lattice.of(SMALL), rounds=2, iterations=6,
                           tolerance=0.0, hands=hands, spec=SPEC)
    assert got.value == pytest.approx(rounds[-1].against)
    assert got.trace[-1][3] == pytest.approx(rounds[-1].against)
    assert got.trace[-1][2] == pytest.approx(rounds[-1].value)


def test_a_settled_board_stops_before_the_round_cap(tiny):
    """
    `rounds` is a ceiling and `settled` is what ends a board, which is what makes a band affordable.

    Run against a bar wide enough that any two rounds clear it: what is under test is that the loop
    reads the rule at all, not where the bar belongs.
    """
    frozen, hands = tiny
    got = surface.solve(SMALL, frozen, (120, 120), Lattice.of(SMALL), rounds=8, iterations=6,
                        settled=1.0, patience=2, hands=hands, spec=SPEC)
    assert got.rounds < 8
    assert got.stopped == surface.MET


def test_a_capped_board_says_so(tiny):
    """
    §8.6: version_4 could not tell a converged board from a capped one without re-solving it.

    The two are different products -- a capped board is a number with an unknown error bar -- and
    the distinction has to survive into the record, not just the log.
    """
    frozen, hands = tiny
    got = surface.solve(SMALL, frozen, (120, 120), Lattice.of(SMALL), rounds=2, iterations=6,
                        settled=1e-12, patience=2, hands=hands, spec=SPEC)
    assert got.rounds == 2
    assert got.stopped == surface.CAPPED
    held = surface.Surface(SMALL)
    held.put(got)
    assert held.capped() == [got]
    assert held.check()['capped'] == 1


# --- the surface as a resumable object ---------------------------------------------------------

def test_a_surface_round_trips_through_its_arrays(tiny):
    """§6.7's contract: a checkpoint has to be resumable from, not merely readable."""
    got = swept(tiny)
    back = surface.Surface.restored(SMALL, got.arrays())
    assert back.solved == got.solved
    assert np.array_equal(back.seen, got.seen)
    assert np.allclose(back.lattice.values, got.lattice.values)
    assert sorted(back.records) == sorted(got.records)
    for key, one in got.records.items():
        assert back.records[key].value == pytest.approx(one.value)
        assert back.records[key].stopped == one.stopped


def test_a_resumed_sweep_is_the_run_that_was_not_interrupted(tiny, tmp_path):
    """
    The diagonal is the unit of resume (§8.4), and a half-finished one is the dangerous state.

    Compared cell by cell rather than on the count: a resume that re-solved a finished diagonal
    against a surface that had moved under it would still produce a full lattice, and a plausible
    one.
    """
    whole = swept(tiny, count=3)
    part = swept(tiny, count=2, root=tmp_path / 'sweep')
    assert part.solved == 3
    rest = swept(tiny, count=3, got=part, root=tmp_path / 'sweep')
    assert rest.solved == whole.solved == 6
    assert np.array_equal(rest.seen, whole.seen)
    assert np.allclose(rest.lattice.values, whole.lattice.values)


def test_each_board_keeps_its_own_rounds_under_its_own_position(tiny, tmp_path):
    """
    Two checkpoints at two units, because a kill happens at a board and a read happens at a diagonal.

    A standard board is around forty minutes a round, so without the per-board tree a stop costs the
    whole board -- and the surface checkpoint cannot help, since it only lands once the diagonal is
    complete.
    """
    swept(tiny, count=2, boards=tmp_path)
    for one in [(120, 120), (119, 120), (120, 119)]:
        got = loop.board_root(one, tmp_path)
        assert got.is_dir(), got
        assert list(got.glob('round*.npz'))


def test_board_checkpoints_are_off_unless_asked_for(tiny, tmp_path):
    """`None` is off, and a path or `True` is on -- three things, decided in one place."""
    assert surface.board_root((1, 2), None) is None
    assert surface.board_root((1, 2), False) is None
    assert surface.board_root((1, 2), tmp_path) == tmp_path / 'boards' / 'p_1_d_2'
    swept(tiny, count=1)
    assert not list(tmp_path.glob('**/round*.npz'))
