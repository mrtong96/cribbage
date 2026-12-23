"""
What a spread costs per board at STANDARD (DESIGN.md §4.3j, §4.3r).

§4.3j measured one spread -- 49.4 million entries, 14.9 boards a deal, 0.30 GiB -- and measured
it **under the EV model**, where `needs` is a standing start and no line is ever cut. §4.3r then
carried that one number onto the board models the walk builds, which are at the other end of the
board: at `(120, 120)` every line is cut on its first award, so far fewer distinct boards are
reachable and the CSR's `nnz` has to fall with them. This measures that fall instead of assuming
it either way.

**Every board is read at the same step count, nil-nil included.** A spread's support is whatever
`sigma` gives mass to, and an unconverged `sigma` is more mixed and so spreads over more boards.
That makes each figure an upper bound, and makes the nil-nil row the control that says how loose
the bound is -- against §4.3j's 14.9 at a converged average strategy.

The `indptr` is `rows * cols + 1` however few boards a deal leaves, so it is reported apart: it
is the floor no board can go under, and the part of the cost that is about the deal rather than
about the play.
"""
import os

#: before numpy, as everywhere else in this project
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, '/Users/mtong/src/cribbage')

from version_6.src.ladder import lattice  # noqa: E402
from version_6.src.model import alternate, boundary, fitted, solver  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402

#: what the packed form stores an entry: a `uint16` board and a `float32` mass (`_as_spread`)
PER_ENTRY = 6


def peak() -> float:
    """This process's high-water mark in GiB, which is what decides how many can run at once."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('model', help='the EV model, whose prior each solve is rebuilt from')
    ask.add_argument('--surface', default='runs/wblind-standard-r08-pooled.npz')
    ask.add_argument('--boards', nargs='+',
                     default=['0,0', '60,60', '100,100', '112,112', '118,118', '120,115',
                              '120,120'],
                     help='boards to measure, as `pone,dealer`')
    ask.add_argument('--steps', type=int, default=24, help='solve steps before the spread')
    ask.add_argument('--plies', type=int, default=5)
    got = ask.parse_args()

    boards = [tuple(int(one) for one in text.split(',')) for text in got.boards]
    began = time.perf_counter()
    was = fitted.load(got.model, STANDARD)
    held = np.load(got.surface)
    one = lattice.Outcomes(STANDARD, held['joint'], held['first'], int(held['hands']))
    values = lattice.solved(one, one)
    print(f'{was.name}: spread sized at {len(boards)} board(s), {got.steps} steps each, '
          f'surface {one.hands:,} hands', flush=True)

    flat, tabulate = alternate.window_of(STANDARD, got.plies)
    prior = alternate.priors_of({seat: was.tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    deals = int(flat.wid[flat.root, PONE]) * int(flat.wid[flat.root, DEALER])
    floor = 8 * (deals + 1) / 2 ** 20
    print(f'  window built, {time.perf_counter() - began:.0f}s   {deals:,} deal pairs, '
          f'indptr floor {floor:,.0f} MiB', flush=True)

    out = []
    for board in boards:
        table = lattice.objective(values, STANDARD, board)
        needs = boundary.needs_at(STANDARD, board)
        mark = time.perf_counter()
        tabulate.restate(table, needs)
        fast = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tabulate)
        for _ in range(got.steps):
            fast.iterate()
        solved = time.perf_counter() - mark
        mark = time.perf_counter()
        at, where, mass = fast.pair_spread()
        built = time.perf_counter() - mark
        each = np.diff(np.asarray(at))
        nnz = int(each.sum())
        megs = floor + nnz * PER_ENTRY / 2 ** 20
        out.append((board, tuple(needs), len(tabulate.paids), nnz, float(each.mean()),
                    int(np.median(each)), int(each.max()), int(each.min()), megs, built))
        print(f'\nW at {board[0]},{board[1]}   needs {tuple(needs)}   '
              f'bases {len(tabulate.paids)}', flush=True)
        print(f'  solve {solved:.0f}s   spread {built:.0f}s   peak {peak():.1f} GiB', flush=True)
        print(f'  entries {nnz:,}   boards a deal mean {each.mean():.2f} median '
              f'{int(np.median(each))} max {int(each.max())} min {int(each.min())}', flush=True)
        print(f'  packed {megs:,.0f} MiB  = {floor:,.0f} indptr + '
              f'{nnz * PER_ENTRY / 2 ** 20:,.0f} entries', flush=True)
        del fast, at, where, mass, each

    print(f'\n{"board":>10}{"needs":>12}{"bases":>7}{"entries":>14}{"a deal":>9}'
          f'{"median":>8}{"max":>6}{"MiB":>8}{"vs 0,0":>9}')
    base = out[0][3]
    for board, needs, bases, nnz, mean, mid, most, _, megs, _ in out:
        print(f'{board[0]:>5},{board[1]:<4}{str(needs):>12}{bases:>7}{nnz:>14,}{mean:>9.2f}'
              f'{mid:>8}{most:>6}{megs:>8,.0f}{nnz / base:>9.3f}')
    print(f'\ndone in {(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
