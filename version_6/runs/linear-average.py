"""
r16's play re-solved with **linear averaging**, against r16's own keep prior (DESIGN.md §4.6b).

The served head is CFR's average strategy, which weights every iteration by the mover's own reach
alike. Where that reach is tiny the first, near-uniform iterations never wash out: a user's note
found the dealer holding 4-J-Q after A-J-A mixing 25/34/41 where the solve's own game prices the 4
0.95 points better than either alternative. Linear averaging weights iteration `t` by `t`, which is
the averaging DCFR and CFR+ use and the usual cure.

**Done without touching the kernel.** Scaling the strategy sums by `(t - 1) / t` before iteration
`t` makes them `(1 / t) sum_k k x_k`, and `cfr.match` normalises, so the scale never shows.

Read beside the uniform-averaged control from `runs/cut-heads.py` (`cut-heads/blind.npz`): same
prior, same 240 steps, epsilon 0.02769 + 0.01580. Also reported: the last iterate's own epsilon,
and the note's decision under each strategy.
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.game import view  # noqa: E402
from version_6.src.jit import cfr, indexing  # noqa: E402
from version_6.src.model import alternate, boundary, fitted, solver, window  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
STEPS = 240
_began = time.perf_counter()


def say(line):
    print(f'{line}   {time.perf_counter() - _began:.0f}s', flush=True)


def note_row(layout, sigma):
    """The dealer's mixture holding 4H JH QS after AH JS AD (count 12), by rank."""
    held = tuple(view.read(n, S) for n in '4H JH QS'.split())
    at = window.locate(layout.nodes, layout.root, ((0, 0, 0), (1, 10, 1), (0, 0, 11)), DEALER, 12)
    node = layout.nodes[at]
    row = int(layout.place[at][DEALER][indexing.index_of(S, indexing.PEGGING, held)])
    block = sigma[layout.block(at)].reshape(int(layout.width[at, node.turn]), int(layout.act_n[at]))
    names = {3: '4', 10: 'J', 11: 'Q'}
    return {names[r]: round(float(w), 3) for r, w in zip(node.acts, block[row]) if r in names}


def main():
    got = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    layout = solver.Layout(S, window.PLIES)
    flat = solver.Flat(layout)
    tab = boundary.Tabulated(layout, removal=True)
    prior = alternate.priors_of({s: got.tables[s].keeps for s in (PONE, DEALER)}, flat.root_class)
    fast = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tab)
    say('window built')
    for step in range(1, STEPS + 1):
        fast.sums *= (step - 1) / step
        fast.iterate()
        if step % 60 == 0:
            say(f'  step {step}')
    pone, dealer, value = fast.exploitability()
    say(f'linear-averaged, 240 steps: epsilon pone {pone:.5f} dealer {dealer:.5f} total '
        f'{pone + dealer:.5f} value {value:+.5f}')
    average = np.zeros(flat.act_total)
    cfr.match(flat.order, flat.leafy, flat.turn, flat.wid, flat.acts_n, flat.reg_at, flat.steps,
              fast.sums, average)
    np.savez_compressed(RUNS / 'linear-average-sigma.npz', sigma=average.astype(np.float32),
                        epsilon=np.array([pone, dealer]), value=np.array(value))
    #: the last iterate, read the same way: its regrets matched into a strategy
    last = np.zeros(flat.act_total)
    cfr.match(flat.order, flat.leafy, flat.turn, flat.wid, flat.acts_n, flat.reg_at, flat.steps,
              fast.regret, last)
    fast.sums[:] = last
    lp, ld, lv = fast.exploitability()
    say(f'last iterate: epsilon pone {lp:.5f} dealer {ld:.5f} total {lp + ld:.5f} value {lv:+.5f}')
    control = np.load(RUNS / 'cut-heads' / 'blind.npz')['sigma'].astype(np.float64)
    say(f'note 2 decision, dealer 4H JH QS after AH JS AD: r16 {note_row(layout, got.sigma)}, '
        f'uniform control {note_row(layout, control)}, linear {note_row(layout, average)}, '
        f'last iterate {note_row(layout, last)}')
    say('control (runs/cut-heads/blind.npz, uniform averaging, same prior): epsilon 0.02769 + '
        '0.01580 = 0.04349')


if __name__ == '__main__':
    main()
