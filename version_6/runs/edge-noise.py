"""
Whether `W`'s sampling noise survives as an objective (DESIGN.md §4.3r, M15 phase 0 step 4).

`W_blind` is sampled, so it has an error bar -- 0.00111 at `(120,120)` over 192,000 hands, which
is 22% of the 0.005 edge §4.3r stops on. The question is not how noisy `W` is but **how much of
that noise reaches the number the walk decides by**, and there is reason to expect the answer is
"little": `exploitability` is a difference of two best responses taken under the *same* objective,
so a surface that is uniformly a little high lifts both and cancels.

So the same board is solved under several surfaces drawn from the same model, and the spread of
the epsilons is read against the spread of the surfaces that produced them. Two sizes of surface
are used on purpose. Two independent full samples answer the question asked; two halves of one
sample answer it again at twice the noise, which bounds the full-size answer from above and says
whether the first reading was luck.

The window is built once and `restate` points it at each surface in turn, which is §4.3c's split
doing the job M15 built it for -- the line stores do not know what an objective is.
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

from version_6.src.ladder import lattice  # noqa: E402
from version_6.src.model import alternate, boundary, fitted, solver  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402


def loaded(spec: str) -> lattice.Outcomes:
    """
    One surface, as `path` for a pooled sample or `path#lo:hi` for a run of a kept sample's blocks.

    Blocks add, so a slice of them is a smaller sample of the same thing and not a different
    measurement -- which is what lets one sample be cut into two independent surfaces.
    """
    path, _, cut = spec.partition('#')
    held = np.load(path)
    if not cut:
        return lattice.Outcomes(STANDARD, held['joint'], held['first'], int(held['hands']))
    lo, hi = (int(one) for one in cut.split(':'))
    return lattice.Outcomes(STANDARD, held['joint'][lo:hi].sum(axis=0),
                            held['first'][lo:hi].sum(axis=0), int(held['hands'][lo:hi].sum()))


def objective(size, values, board) -> np.ndarray:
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
    got = np.arange(boundary.board_width(size))
    want = boundary.needs_at(size, board)
    after = values[np.ix_(np.clip(board[0] + got, 0, target - 1),
                          np.clip(board[1] + got, 0, target - 1))]
    out = np.array(after[:, :, lattice.HERO_DEALER], dtype=np.float64)
    out[:, got >= want[1]] = 0.0
    out[got >= want[0], :] = 1.0
    return out


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('model', help='the EV model, whose prior each solve is rebuilt from')
    ask.add_argument('--surfaces', nargs='+', required=True,
                     help='`path` or `path#lo:hi`, each a sample of the same model')
    ask.add_argument('--board', default='120,120', help='the board to solve, as `pone,dealer`')
    ask.add_argument('--steps', type=int, default=2000)
    ask.add_argument('--plies', type=int, default=5)
    got = ask.parse_args()

    board = tuple(int(one) for one in got.board.split(','))
    began = time.perf_counter()
    was = fitted.load(got.model, STANDARD)
    print(f'{was.name} at board {board[0]},{board[1]}: {len(got.surfaces)} surface(s), '
          f'{got.steps:,} steps each', flush=True)

    tables, named = [], []
    for spec in got.surfaces:
        one = loaded(spec)
        values = lattice.solved(one, one)
        tables.append(objective(STANDARD, values, board))
        named.append((spec, one.hands, float(values[board[0], board[1], lattice.HERO_PONE])))
        print(f'  {spec:<52} {one.hands:>8,} hands   '
              f'W {named[-1][2]:.5f}', flush=True)

    flat, tabulate = alternate.window_of(STANDARD, got.plies)
    print(f'  window built, {time.perf_counter() - began:.0f}s', flush=True)
    prior = alternate.priors_of({seat: was.tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    needs = boundary.needs_at(STANDARD, board)

    out = []
    for (spec, hands, where), table in zip(named, tables):
        mark = time.perf_counter()
        tabulate.restate(table, needs)
        fast = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tabulate)
        for _ in range(got.steps):
            fast.iterate()
        pone, dealer, value = fast.exploitability()
        out.append((spec, hands, where, pone, dealer, value))
        print(f'  {spec:<52} epsilon pone {pone:8.5f}  dealer {dealer:8.5f}  '
              f'max {max(pone, dealer):8.5f}  value {value:+.5f}  '
              f'{(time.perf_counter() - mark) / 60:.0f} min', flush=True)
        del fast

    print(f'\n{"surface":<52}{"hands":>9}{"W":>9}{"eps pone":>10}{"eps dealer":>12}{"max":>9}')
    for spec, hands, where, pone, dealer, _ in out:
        print(f'{spec:<52}{hands:>9,}{where:>9.5f}{pone:>10.5f}{dealer:>12.5f}'
              f'{max(pone, dealer):>9.5f}')
    for name, at in (('W', 2), ('eps pone', 3), ('eps dealer', 4)):
        held = [one[at] for one in out]
        print(f'{name:>12} spread {max(held) - min(held):.5f}   '
              f'range {min(held):.5f} to {max(held):.5f}')
    print(f'\ndone in {(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
