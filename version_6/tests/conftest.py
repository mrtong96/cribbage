"""
A real field on disk at `CRAMPED`: the EV model and one board model, as a walk would write them.

Small enough to solve in the suite and shaped exactly like M15's output -- `<prefix>-bPPP-DDD-rNN`
models, an `-epsilon` sidecar and the walk's objective -- so `bot/field.py` reads it through the
same path it reads `runs/boards` through.
"""
import itertools

import numpy as np
import pytest

from version_6.src.bot.simple import Greedy
from version_6.src.ladder import lattice
from version_6.src.model import alternate, fitted, solver
from version_6.src.rules.cards import deck_of
from version_6.src.rules.seats import DEALER, PONE
from version_6.src.rules.size import CRAMPED

STEPS = 60
BOARD = (118, 117)


class _Solve:
    """Stands in for a round's `Compiled`, which is all `record_epsilon` reads."""

    def exploitability(self):
        return 0.0125, 0.0250, 0.1


def _fitted(name, size, got, window, board=(0, 0), table=None):
    flat, tabulate = window
    prior = alternate.priors_of({seat: got.tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    solve = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tabulate)
    for _ in range(STEPS):
        solve.iterate()
    return fitted.of_round(name, size, got, solve, rounds=1, steps=STEPS, swept=60,
                           board=board, table=table)


@pytest.fixture(scope='session')
def walked(tmp_path_factory):
    """`(ev path, boards directory, absolute W)` for a one-board walk at `CRAMPED`."""
    size = CRAMPED
    hero, villain = Greedy('hero'), Greedy('villain')
    surface = lattice.solved(lattice.sampled(hero, villain, size, 400, 0),
                             lattice.sampled(villain, hero, size, 400, 0))
    every = list(itertools.combinations(deck_of(size), size.dealt))
    rng = np.random.default_rng(5)
    hands = [every[int(i)] for i in rng.choice(len(every), 60, replace=False)]
    window = alternate.window_of(size, 5)
    got = alternate.alternate(size, rounds=2, steps=STEPS, hands=hands, window=window)
    blind = _fitted('cramped-ev', size, got[-1], window)
    absolute = lattice.objective(surface, size)
    under = alternate.alternate(size, rounds=1, steps=STEPS, hands=hands, window=window,
                                table=absolute, shifted=lattice.objective(surface, size, BOARD),
                                board=BOARD,
                                opening={seat: got[-1].held[seat] for seat in (PONE, DEALER)})
    root = tmp_path_factory.mktemp('walk')
    ev = fitted.save(blind, root / 'cramped-ev.npz')
    into = root / 'boards'
    into.mkdir()
    for played in (1, 2):
        name = f'cramped-b{BOARD[0]:03d}-{BOARD[1]:03d}-r{played:02d}'
        model = _fitted(name, size, under[-1], window, board=BOARD, table=absolute)
        path = fitted.save(model, into / f'{name}.npz')
        if played == 2:
            fitted.record_epsilon(model, path, _Solve())
    fitted.save_objective(absolute, into / 'cramped-objective.npz', size, 'greedy-surface')
    return ev, into, absolute
