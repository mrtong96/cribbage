"""
The board-aware model, served (M15, DESIGN.md §4.3r).

What has to hold, in order of how quietly each one fails:

  * **a board model is what the artifact says it is**, since the two tables a board loop holds
    are the same shape and `tests/ladder/test_lattice.py` is where that adapter is pinned;
  * **a board model is refused where its spread is missing**, rather than served as though it had
    none, which would quietly make it the EV model under another name;
  * **the board reaches the pricing**, so one model asked at two boards answers twice;
  * **the field dispatches per board** and plays a whole game across the boards it covers.
"""
import itertools

import numpy as np
import pytest

from version_6.src.bot.simple import Greedy
from version_6.src.bot.solved import Boarded, Solved
from version_6.src.game import driver, log
from version_6.src.ladder import lattice
from version_6.src.model import alternate, discard, fitted, solver
from version_6.src.rules import deck
from version_6.src.rules.cards import deck_of
from version_6.src.rules.seats import DEALER, PONE, Seat
from version_6.src.rules.size import CRAMPED
from version_6.src.state.solver import SolverState
from version_6.src.store.artifact import IncompleteArtifact, StaleArtifact

STEPS = 60
HANDS = 400

#: near the target, which is where §4.3r's walk starts and where the crossings bite
BOARD = (118, 117)


@pytest.fixture(scope='module')
def surface():
    """A real win surface, which is what a board model is solved against."""
    hero, villain = Greedy('hero'), Greedy('villain')
    return lattice.solved(lattice.sampled(hero, villain, CRAMPED, HANDS, 0),
                          lattice.sampled(villain, hero, CRAMPED, HANDS, 0))


@pytest.fixture(scope='module')
def models(surface):
    """The EV model and one board model, off one window so the enumeration is shared."""
    size = CRAMPED
    every = list(itertools.combinations(deck_of(size), size.dealt))
    rng = np.random.default_rng(5)
    hands = [every[int(i)] for i in rng.choice(len(every), 60, replace=False)]
    window = alternate.window_of(size, 5)
    flat, tabulate = window

    got = alternate.alternate(size, rounds=2, steps=STEPS, hands=hands, window=window)
    blind = _fitted('ev-test', size, got[-1], window, steps=STEPS)

    #: the boundary takes the **shifted** table and the discard the absolute one, and
    #: `alternate` is what restates onto the first so that a caller cannot forget to
    absolute = lattice.objective(surface, size)
    shifted = lattice.objective(surface, size, BOARD)
    under = alternate.alternate(size, rounds=1, steps=STEPS, hands=hands, window=window,
                                table=absolute, shifted=shifted, board=BOARD,
                                opening={seat: got[-1].held[seat] for seat in (PONE, DEALER)})
    aware = _fitted('board-test', size, under[-1], window, steps=STEPS,
                    board=BOARD, table=absolute)
    return blind, aware, absolute


def _fitted(name, size, got, window, steps, board=(0, 0), table=None):
    """One more solve against the round's own tables, which is what `of_round` reads."""
    flat, tabulate = window
    prior = alternate.priors_of({seat: got.tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    solve = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tabulate)
    for _ in range(steps):
        solve.iterate()
    return fitted.of_round(name, size, got, solve, rounds=1, steps=steps, swept=60,
                           board=board, table=table)


def test_a_board_model_carries_its_spread_through_the_artifact(models, tmp_path):
    _, aware, absolute = models
    assert aware.spread is not None
    path = fitted.save(aware, tmp_path / 'board.npz')
    back = fitted.load(path, CRAMPED, board=BOARD, table=absolute)
    assert back.spread is not None
    for was, now in zip(aware.spread, back.spread):
        assert np.array_equal(np.asarray(was), np.asarray(now))
    assert back.board == BOARD


def test_a_board_model_read_as_the_ev_model_is_refused(models, tmp_path):
    _, aware, _ = models
    path = fitted.save(aware, tmp_path / 'board.npz')
    with pytest.raises(StaleArtifact):
        fitted.load(path, CRAMPED)


def test_a_file_without_its_spread_is_refused_rather_than_served_blind(models, tmp_path):
    """
    The digest catches a *wrong* objective; this is the other half.

    A file agreeing about the objective and not holding what pricing under one needs would load,
    and `discard.split_values` would fall through to `value_of` -- the EV model wearing a board
    model's name, which no later measurement could tell from the real thing.
    """
    _, aware, absolute = models
    path = fitted.save(aware, tmp_path / 'board.npz')
    with np.load(path, allow_pickle=False) as got:
        kept = {name: got[name] for name in got.files if name not in fitted._SPREAD_PARTS}
    assert len(kept) < len(fitted._requires(True))
    np.savez_compressed(tmp_path / 'stripped.npz', **kept)
    with pytest.raises(IncompleteArtifact):
        fitted.load(tmp_path / 'stripped.npz', CRAMPED, board=BOARD, table=absolute)


def test_a_fitted_under_an_objective_refuses_to_exist_without_a_spread(models):
    blind, _, absolute = models
    with pytest.raises(ValueError, match='carries no spread'):
        fitted.Fitted('bad', CRAMPED, blind.counts, blind.sigma, blind.pairs, blind.axes,
                      board=BOARD, table=absolute)


def test_the_board_reaches_the_pricing_so_one_model_answers_twice(models):
    _, aware, _ = models
    bot = Solved(aware, seed=3)
    deck.seed(17)
    cards, _ = deck.deal(CRAMPED)
    here = SolverState.at_discard(CRAMPED, cards.pone, cards.dealer, BOARD).project(Seat.PONE)
    there = SolverState.at_discard(CRAMPED, cards.pone, cards.dealer, (0, 0)).project(Seat.PONE)
    assert here.scores == BOARD and there.scores == (0, 0)
    assert bot.throws(here) != bot.throws(there)


def test_a_served_board_model_reproduces_its_own_discard(models):
    _, aware, absolute = models
    bot = Solved(aware, seed=3)
    deck.seed(23)
    cards, _ = deck.deal(CRAMPED)
    state = SolverState.at_discard(CRAMPED, cards.pone, cards.dealer, BOARD).project(Seat.PONE)
    want = discard.choose(CRAMPED, state.kept, PONE, aware.pairs, aware.axes,
                          room=discard.counting_room(CRAMPED),
                          tables=aware.tables[DEALER], spread=aware.spread,
                          table=absolute, board=BOARD)
    assert bot.choose(state) == want[1]


def test_the_field_dispatches_on_the_board_and_falls_back_to_the_ev_model(models):
    blind, aware, _ = models
    field = Boarded({BOARD: Solved(aware)}, Solved(blind), name='field')
    assert field.covers() == (BOARD,)
    deck.seed(29)
    cards, _ = deck.deal(CRAMPED)
    at = SolverState.at_discard(CRAMPED, cards.pone, cards.dealer, BOARD).project(Seat.PONE)
    away = SolverState.at_discard(CRAMPED, cards.pone, cards.dealer, (3, 4)).project(Seat.PONE)
    assert field.at(at).got is aware
    assert field.at(away).got is blind


def test_a_field_refuses_a_model_solved_at_another_board(models):
    blind, aware, _ = models
    with pytest.raises(ValueError, match='answers for one board'):
        Boarded({(1, 2): Solved(aware)}, Solved(blind))
    with pytest.raises(ValueError, match='carries no objective'):
        Boarded({(0, 0): Solved(blind)}, Solved(blind))


def test_the_field_plays_a_whole_game_from_a_board_it_covers(models):
    blind, aware, _ = models
    field = Boarded({BOARD: Solved(aware, seed=1)}, Solved(blind, seed=1), name='field')
    other = Solved(blind, seed=2, name='ev')
    record = driver.play_game(field, other, CRAMPED, seed=41, board=BOARD)
    assert record.winner is not None
    #: one point ends it from here, so the game is the hand -- which is also why a duel at this
    #: depth is cheap (§4.3r)
    assert record.length == 1
    assert log.matches(record)


@pytest.mark.parametrize('workers', [1, 2])
def test_the_duel_reads_nothing_where_the_field_is_the_ev_model(models, workers):
    """
    **The duel's control, with real models and through the fork.** A field covering no board is
    the EV model at every board, so both seats read exactly `0.5` on every deck -- and that has to
    survive the worker pool, which shares the field by forking rather than reloading it.
    """
    from version_6.tools import board

    blind, _, _ = models
    field = Boarded({}, Solved(blind, name='ev-test'), name='empty')
    bases = tuple(Solved(blind, name='ev-test') for _ in range(2))
    got = board.duel(field, bases, [BOARD, (100, 80)], 6, seed=11, workers=workers)
    assert sorted(got) == sorted([BOARD, (100, 80)])
    for pone, dealer in got.values():
        assert pone.pairs == dealer.pairs == 6
        assert set(pone.scores) == set(dealer.scores) == {0.5}


def test_the_duel_is_the_same_reading_however_it_is_sharded(models):
    """Shards tile the seeds, so a forked run is the contiguous `seated` run it reports."""
    from version_6.tools import board

    blind, aware, _ = models
    layout = solver.Layout(CRAMPED, aware.plies)
    field = Boarded({BOARD: Solved(aware, layout=layout)}, Solved(blind, layout=layout))
    bases = tuple(Solved(blind, layout=layout) for _ in range(2))
    one = board.duel(field, bases, [BOARD], 6, seed=3, workers=1)[BOARD]
    many = board.duel(field, bases, [BOARD], 6, seed=3, workers=3)[BOARD]
    assert [got.scores for got in one] == [got.scores for got in many]


class _Solve:
    """Stands in for a round's `Compiled`: all `record_epsilon` asks of it is the reading."""

    def exploitability(self):
        return 0.00026, 0.00034, -0.1234


def test_a_board_s_epsilon_is_kept_beside_its_model_and_read_back(models, tmp_path):
    """§4.3r's convergence diagnostic, per seat, under the name the walk resumes by."""
    from version_6.tools import board

    _, aware, absolute = models
    path = fitted.save(aware, tmp_path / 'cramped-b118-117-r01.npz')
    assert board.read_epsilon(path, CRAMPED, BOARD, absolute, aware.plies) is None
    assert board.record_epsilon(aware, path, _Solve()) == (0.00026, 0.00034, -0.1234)
    assert board.epsilon_path(path).name == 'cramped-b118-117-r01-epsilon.npz'
    got = board.read_epsilon(path, CRAMPED, BOARD, absolute, aware.plies)
    assert got == (0.00026, 0.00034, -0.1234, STEPS)


def test_a_board_s_epsilon_read_under_another_board_or_objective_is_refused(models, tmp_path):
    """
    **Keyed to the model's digest**, so a reading cannot be reported beside a board it was not
    measured at -- the same refusal that keeps a board model from loading as the EV model.
    """
    from version_6.tools import board

    _, aware, absolute = models
    path = fitted.save(aware, tmp_path / 'cramped-b118-117-r01.npz')
    board.record_epsilon(aware, path, _Solve())
    with pytest.raises(StaleArtifact):
        board.read_epsilon(path, CRAMPED, (117, 118), absolute, aware.plies)
    with pytest.raises(StaleArtifact):
        board.read_epsilon(path, CRAMPED, BOARD, None, aware.plies)


def test_a_round_read_against_itself_takes_nothing_though_the_chairs_share_its_models(models):
    """
    **A round-over-round reading's control.** Both chairs field the same board models -- shared
    objects, as `Walk` shares its finished boards -- and differ only in the outer rung, whose
    stream is the one a seat plays from. Identical policies on identical streams read exactly
    `0.5` on every deck, through the fork.
    """
    from version_6.tools import board

    blind, aware, _ = models
    layout = solver.Layout(CRAMPED, aware.plies)
    held = {BOARD: Solved(aware, layout=layout)}
    ev = Solved(blind, layout=layout)
    hero, *bases = (Boarded(dict(held), ev, name=f'r01-{at}') for at in range(3))
    got = board.duel(hero, bases, [BOARD], 6, seed=7, workers=2)[BOARD]
    assert all(set(one.scores) == {0.5} for one in got)
