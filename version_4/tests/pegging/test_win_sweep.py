"""
The sweep driver (§18.6 W8).

Most of what can go wrong here is bookkeeping, and bookkeeping errors in a four-day job are the
expensive kind: an order that reads a successor before it is written, a board recorded into the
wrong cell, or a resume that starts over. So the order, the recording and the resume are each
checked on their own, and the invariants `sweep.py` already uses -- antisymmetry and monotonicity --
are borrowed as the cheap end-to-end check.
"""
import numpy as np
import pytest

from version_4.src.lattice.state import SCORES
from version_4.src.pegging import win_sweep


# --------------------------------------------------------------------------- the order

def test_the_band_is_walked_by_descending_total():
    """§5.3's induction order, and the whole reason the leaf values are constants."""
    got = win_sweep.band(rem=12)
    totals = [total for total, _boards in got]
    assert totals == sorted(totals, reverse=True)


def test_every_successor_is_solved_before_the_board_that_reads_it():
    """
    The property the order exists for. Every hand awards at least one point (§5.3), so a successor
    sits at a strictly larger total and must already have been written -- a sweep that walked the
    other way would read `W` it had not produced yet, silently, and give back a plausible surface.
    """
    order = {}
    for total, boards in win_sweep.band(rem=12):
        for score in boards:
            order[score] = (total, len(order))

    for (pone, dealer), (_total, position) in order.items():
        for gain_p, gain_d in ((1, 0), (0, 1), (2, 3), (5, 5), (0, 9)):
            after = (min(pone + gain_p, SCORES - 1), min(dealer + gain_d, SCORES - 1))
            if after == (pone, dealer) or after not in order:
                continue                      # off the board or outside the band, so not read here
            assert order[after][1] < position, (
                f'{after} is a successor of {(pone, dealer)} and is solved after it')


def test_the_band_holds_the_states_it_claims():
    """5,954 lattice states inside `rem <= 12`, which is 2,977 games — §18.7's counting correction."""
    boards = [score for _total, group in win_sweep.band(rem=12) for score in group]
    assert len(boards) == 2_977
    assert len(set(boards)) == len(boards)
    for pone, dealer in boards:
        assert min(SCORES - 1 - pone, SCORES - 1 - dealer) <= 12


def test_a_narrower_band_is_a_subset_of_a_wider_one():
    wide = {s for _t, g in win_sweep.band(rem=12) for s in g}
    narrow = {s for _t, g in win_sweep.band(rem=8) for s in g}
    assert narrow < wide


# --------------------------------------------------------------------------- recording

def test_one_board_fills_both_sides_of_the_lattice():
    """
    §4.4's antisymmetry, spent rather than merely checked: the pone's value is what the tree
    produced and the dealer's is its complement at the mirrored state, so 2,977 solves settle 5,954
    states.
    """
    got = win_sweep.Progress(win=np.full((SCORES, SCORES, 2), 0.5))
    got.record((110, 108), 0.42, rounds=6)
    assert got.win[110, 108, win_sweep.PONE_SLOT] == pytest.approx(0.42)
    assert got.win[108, 110, win_sweep.DEALER_SLOT] == pytest.approx(0.58)
    assert (110, 108) in got.done


def test_the_mirrored_game_is_a_different_solve():
    """
    `(p, d)` and `(d, p)` are two *games*, not one seen twice: who deals is not a relabelling. Each
    writes the entries the other does not, so neither overwrites the other.
    """
    got = win_sweep.Progress(win=np.full((SCORES, SCORES, 2), 0.5))
    got.record((110, 108), 0.42, rounds=6)
    got.record((108, 110), 0.63, rounds=6)
    assert got.win[110, 108, win_sweep.PONE_SLOT] == pytest.approx(0.42)
    assert got.win[108, 110, win_sweep.PONE_SLOT] == pytest.approx(0.63)
    assert got.win[108, 110, win_sweep.DEALER_SLOT] == pytest.approx(0.58)
    assert got.win[110, 108, win_sweep.DEALER_SLOT] == pytest.approx(0.37)


def test_progress_round_trips_through_a_file(tmp_path):
    """A four-day job that cannot resume is a four-day job that never finishes."""
    got = win_sweep.Progress(win=np.random.default_rng(0).random((SCORES, SCORES, 2)))
    got.record((120, 119), 0.7, rounds=5)
    got.record((118, 120), 0.3, rounds=9)
    got.seconds = 1234.5
    path = str(tmp_path / 'progress.npz')
    got.save(path)

    back = win_sweep.Progress.load(path)
    assert back.done == got.done
    assert back.rounds == got.rounds
    assert back.seconds == pytest.approx(1234.5)
    assert (back.win == got.win).all()


# --------------------------------------------------------------------------- the invariants

def test_antisymmetry_and_monotonicity_are_read_off_the_surface():
    """The two checks `sweep.py` already applies, borrowed so a sweep can apply them to its own."""
    hero = np.arange(SCORES)[:, None] / (SCORES - 1)
    villain = np.arange(SCORES)[None, :] / (SCORES - 1)
    rising = np.clip(0.5 + (hero - villain) / 2.0, 0.0, 1.0)
    win = np.stack([rising, 1.0 - rising.T], axis=2)
    assert win_sweep.antisymmetry(win) == pytest.approx(0.0, abs=1e-12)
    assert win_sweep.monotone(win) == 0


def test_a_transposed_board_breaks_monotonicity():
    """
    The cheapest thing that catches a value written into the wrong cell. A transposition barely
    changes any number, so nothing about the *values* would look wrong — but the surface has to rise
    in the hero's score and fall in the villain's, and a swap does not.
    """
    hero = np.arange(SCORES)[:, None] / (SCORES - 1)
    villain = np.arange(SCORES)[None, :] / (SCORES - 1)
    rising = np.clip(0.5 + (hero - villain) / 2.0, 0.0, 1.0)
    win = np.stack([rising, 1.0 - rising.T], axis=2)
    win[60, 40, 0], win[40, 60, 0] = win[40, 60, 0], win[60, 40, 0]
    assert win_sweep.monotone(win) > 0


# --------------------------------------------------------------------------- end to end

@pytest.mark.slow
def test_the_sweep_writes_what_the_boards_below_it_read():
    """
    The point of W8: a board's value lands in `W` and the next board down reads it. Two boards on
    the top corner, at the smallest budget that still runs every stage.
    """
    from version_4.src.pegging import win_outer

    kit = win_outer.tables()
    before = np.array(kit.win)
    got = win_sweep.run(kit, rem=1, limit=2, rounds=1, iterations=4, scores=6, verbose=False)

    assert len(got.done) == 2
    for score in got.done:
        pone, dealer = score
        assert got.win[pone, dealer, win_sweep.PONE_SLOT] != before[pone, dealer,
                                                                   win_sweep.PONE_SLOT]
        assert 0.0 <= got.win[pone, dealer, win_sweep.PONE_SLOT] <= 1.0
    assert kit.win is got.win, 'the boards must read the array the sweep is writing'


# --- parallelism (§18.6 W8) -----------------------------------------------------------------

def test_a_diagonals_boards_are_independent_of_each_other():
    """
    What licenses sharing a diagonal out. No board on one anti-diagonal is a successor of another,
    because a successor has a strictly larger total (§5.3) -- so they can all read the same `W` and
    none of them needs another's answer.
    """
    for _total, boards in win_sweep.band(rem=12, least=200):
        for pone, dealer in boards:
            for other in boards:
                if other == (pone, dealer):
                    continue
                assert other[0] + other[1] == pone + dealer
                assert not (other[0] >= pone and other[1] >= dealer), (
                    f'{other} is reachable from {(pone, dealer)} on the same diagonal')


def test_the_worker_helper_reads_the_win_it_is_handed():
    """
    `W` moves between diagonals, so it travels with the job rather than with the worker's tables --
    a worker that kept its own copy would price every board against the artifact it started from.
    """
    class Kit:
        win = np.zeros((SCORES, SCORES, 2))

    calls = {}

    def fake(score, kit, verbose=False, **board):
        calls['win'] = kit.win
        calls['board'] = board

        class Board:
            value = 0.25
            rounds = [1, 2, 3]
        return Board()

    saved_kit, saved_solve = win_sweep._KIT, win_sweep.win_outer.solve_board
    try:
        win_sweep._KIT = Kit()
        win_sweep.win_outer.solve_board = fake
        handed = np.full((SCORES, SCORES, 2), 0.7)
        got = win_sweep._solve_there(((110, 108), handed, None, {'rounds': 2}))
        assert got == ((110, 108), 0.25, 3)
        assert calls['win'] is handed
        assert calls['board'] == {'rounds': 2}
    finally:
        win_sweep._KIT, win_sweep.win_outer.solve_board = saved_kit, saved_solve


def test_a_worker_writes_its_own_board_out_rather_than_shipping_it_home(tmp_path):
    """
    17 million strategy cells per board. Pickling that back through the pool so the parent can
    write it would cost more than the board is worth -- and the worker is already holding it in
    exactly the form `win_shelf.save` wants (§18.6 W9).
    """
    from version_4.src.pegging import win_shelf

    class Kit:
        win = np.zeros((SCORES, SCORES, 2))

    def fake(score, kit, verbose=False, **board):
        class Board:
            value = 0.25
            rounds = [1]
            average = {0: np.array([[0.5, 0.5]])}
            curve = np.zeros((1, 1, 2))
            signature = 'abc'
            keep_dist = np.full((3, 2), 0.5)
            stopped = 'ran out'
        Board.score = score
        return Board()

    saved_kit, saved_solve = win_sweep._KIT, win_sweep.win_outer.solve_board
    try:
        win_sweep._KIT = Kit()
        win_sweep.win_outer.solve_board = fake
        win_sweep._solve_there(((110, 108), Kit.win, str(tmp_path), {'rounds': 1}))
    finally:
        win_sweep._KIT, win_sweep.win_outer.solve_board = saved_kit, saved_solve

    assert (tmp_path / win_shelf.name((110, 108))).exists()
    strategy, _curve = win_shelf.read(str(tmp_path), (110, 108), 'abc')
    assert np.abs(strategy[0] - np.array([[0.5, 0.5]])).max() <= 1.0 / win_shelf.SCALE


def test_without_a_shelf_the_sweep_keeps_only_the_value(tmp_path):
    """
    The default, and it has to stay the default: `W` is 29,282 floats and the policies are 5.1 GB.
    A run that wants the strategies asks for them.
    """
    class Board:
        score = (110, 108)
        average = None      # would raise if `_shelve` looked at it
        curve = None
        signature = ''
        value = 0.5
        rounds = []
        keep_dist = None
        stopped = ''

    win_sweep._shelve(None, Board())
    assert not list(tmp_path.iterdir())


@pytest.mark.slow
def test_workers_give_the_same_answers_as_one_process():
    """
    Parallelism is a scheduling change, not a numerical one: the same boards must come back with the
    same values. A diagonal shared out reads a snapshot of `W`, and this is what says the snapshot
    is the same thing the serial path would have read.
    """
    from version_4.src.pegging import win_outer

    budget = dict(rem=1, least=239, rounds=1, iterations=4, scores=6, verbose=False)
    alone = win_sweep.run(win_outer.tables(), **budget)
    shared = win_sweep.run(win_outer.tables(), workers=2, **budget)

    assert alone.done == shared.done
    assert len(alone.done) >= 2, 'the slice was too small to have shared anything out'
    for score in alone.done:
        pone, dealer = score
        assert (shared.win[pone, dealer, win_sweep.PONE_SLOT]
                == pytest.approx(alone.win[pone, dealer, win_sweep.PONE_SLOT], abs=1e-9)), score
