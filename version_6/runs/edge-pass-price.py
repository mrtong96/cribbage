"""
What one board's edge pass costs at STANDARD (DESIGN.md §4.3r, M15 phase 0).

An edge pass is `restate` onto a board, a solve against the model's own prior, and
`Compiled.exploitability` -- the three calls §4.3r's walk makes per board and nothing else. All
three are priced here at boards the walk actually starts from, which are the ones **near the
target**: the sweep is by descending `s_h + s_v`, so the first shell is `(target - 1, target - 1)`
and the crossings §4.3i built the line stores for are at their most frequent there.

**The objective's values do not reach the clock.** `restate` rebuilds two shapes and a row per
base, and a solve reads a table it does not branch on, so what is timed depends on `needs` and on
the window and not on what `W` says. The `W` here is therefore a stand-in with the right shape --
a real win surface, solved from a cheap matchup's lattice -- and the epsilon it reports is a
smoke test of the path rather than a measurement of the model.
"""
import os

#: before numpy, as everywhere else in this project
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, '/Users/mtong/src/cribbage')

from version_6.src.bot import simple  # noqa: E402
from version_6.src.ladder import lattice  # noqa: E402
from version_6.src.model import alternate, boundary, fitted, solver  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402


def surface(size, hands: int, seed: int) -> np.ndarray:
    """A real win surface to restate against, as `lattice.solved` gives it."""
    hero, villain = simple.Greedy('hero'), simple.Greedy('villain')
    return lattice.solved(lattice.sampled(hero, villain, size, hands, seed),
                          lattice.sampled(villain, hero, size, hands, seed))


def board_aware(size, values, board) -> np.ndarray:
    """
    `W` for a window dealt at `board`: the pone's chance of winning, window-relative.

    The table is indexed by what the window awarded each seat (§4.3b builds no board into a
    window), so the board enters twice -- once as the shift that says where the hand lands, and
    once as `needs_at`, which says where it stops. Below both needs the hand is a move and the
    chairs swap, so the pone of this hand reads the next board as its dealer.

    **Cells at or past both needs are unreachable**: a walk stops on the award that crosses, that
    award pays one seat, and the other was below its need the instant before.
    """
    target = size.target
    width = boundary.board_width(size)
    want = boundary.needs_at(size, board)
    got = np.arange(width)
    after = values[np.ix_(np.clip(board[0] + got, 0, target - 1),
                          np.clip(board[1] + got, 0, target - 1))]
    out = np.array(after[:, :, lattice.HERO_DEALER], dtype=np.float64)
    out[:, got >= want[1]] = 0.0
    out[got >= want[0], :] = 1.0
    return out


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('model', help='a round artifact, whose own prior each solve is rebuilt from')
    ask.add_argument('--boards', nargs='+', default=['0,0', '60,60', '112,112', '118,118',
                                                     '120,115', '120,120'],
                     help='boards to price, as `pone,dealer`')
    ask.add_argument('--steps', type=int, default=40, help='solve steps to time per board')
    ask.add_argument('--hands', type=int, default=20_000, help='hands a seating for the surface')
    ask.add_argument('--plies', type=int, default=5)
    got = ask.parse_args()

    boards = [tuple(int(one) for one in text.split(',')) for text in got.boards]
    began = time.perf_counter()
    was = fitted.load(got.model, STANDARD)
    print(f'{was.name}: edge pass priced at {len(boards)} board(s), {got.steps} steps each, '
          f'{was.rounds} round(s) of provenance', flush=True)

    mark = time.perf_counter()
    values = surface(STANDARD, got.hands, 0)
    print(f'  surface            {time.perf_counter() - mark:8.2f}s  '
          f'({got.hands:,} hands a seating, greedy)', flush=True)

    mark = time.perf_counter()
    flat, tabulate = alternate.window_of(STANDARD, got.plies)
    print(f'  window             {time.perf_counter() - mark:8.2f}s  '
          f'{tabulate.count:,} leaves, {len(tabulate.lines):,} lines', flush=True)

    axes = flat.root_class
    prior = alternate.priors_of({seat: was.tables[seat].keeps for seat in (PONE, DEALER)}, axes)
    affine = boundary.affine_utility(STANDARD)

    for board in [None] + boards:
        name = 'affine at 0,0' if board is None else f'W at {board[0]},{board[1]}'
        table = affine if board is None else board_aware(STANDARD, values, board)
        needs = None if board is None else boundary.needs_at(STANDARD, board)
        mark = time.perf_counter()
        tabulate.restate(table, needs)
        restated = time.perf_counter() - mark
        keyed = tabulate.room[4]
        print(f'\n{name}', flush=True)
        print(f'  needs              {tabulate.needs}', flush=True)
        print(f'  restate            {restated:8.2f}s', flush=True)
        print(f'  bases              {len(tabulate.paids):>8,}   keyed lines '
              f'{keyed.nbytes / 2 ** 20:,.0f} MiB', flush=True)

        fast = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tabulate)
        mark = time.perf_counter()
        fast.iterate()
        first = time.perf_counter() - mark
        mark = time.perf_counter()
        for _ in range(got.steps - 1):
            fast.iterate()
        each = (time.perf_counter() - mark) / max(got.steps - 1, 1)
        mark = time.perf_counter()
        pone, dealer, value = fast.exploitability()
        read = time.perf_counter() - mark
        print(f'  first iterate      {first:8.2f}s', flush=True)
        print(f'  per step           {each:8.3f}s   -> 2,000 steps '
              f'{2000 * each / 3600:.2f} core-h', flush=True)
        print(f'  exploitability     {read:8.2f}s', flush=True)
        print(f'  at {got.steps} steps      epsilon pone {pone:8.5f}   dealer {dealer:8.5f}   '
              f'value {value:+.5f}', flush=True)
        del fast

    print(f'\ndone in {(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
