"""
Where a board round's CFR step goes, at `STANDARD` on the walk's one-deck window, and what threads
buy the resolve (`sweep.resolve_sweep_parallel`). Mirrors `alternate`'s solve: the r16 priors, the
119-119 objective, float64. Each part of `Compiled.iterate` is timed on its own.

    python version_6/runs/cfr-profile.py > version_6/runs/cfr-profile.log
"""
import pathlib
import sys
import time

import numba
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.jit import cfr  # noqa: E402
from version_6.src.ladder import lattice  # noqa: E402
from version_6.src.model import alternate, boundary, fitted, solver  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
BOARD = (119, 119)
STEPS = 5


def main():
    began = time.perf_counter()
    held = np.load(RUNS / 'wblind-standard-removal-r16.npz')
    drawn = lattice.Outcomes(S, held['joint'], held['first'], int(held['hands']))
    values = lattice.solved(drawn, drawn)
    was = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    flat, tab = alternate.window_of(S, 5, removal=True)
    tab.restate(lattice.objective(values, S, BOARD), boundary.needs_at(S, BOARD))
    prior = alternate.priors_of({seat: was.tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    fast = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tab)
    print(f'window and solve built in {time.perf_counter() - began:.0f}s; {tab.count:,} leaves, '
          f'{numba.get_num_threads()} threads, layer {numba.threading_layer() if False else "?"}',
          flush=True)
    for _ in range(3):
        fast.iterate()
    print(f'warm, threading layer {numba.threading_layer()}', flush=True)
    f = fast.flat
    asked = sys.argv[1] if len(sys.argv) > 1 else "1,2,4,8,14"
    for threads in [int(one) for one in asked.split(",")]:
        numba.set_num_threads(threads)
        parts = np.zeros(5)
        for _ in range(STEPS):
            t = [time.perf_counter()]
            tab.resolve(fast.belief, fast.leafv, scale=fast.scale)
            t.append(time.perf_counter())
            cfr.match(f.order, f.leafy, f.turn, f.wid, f.acts_n, f.reg_at, f.steps,
                      fast.regret, fast.sigma)
            t.append(time.perf_counter())
            cfr.forward(*fast._structure(), fast.reach, fast.prior[PONE], fast.prior[DEALER],
                        f.root, fast.buf_m, fast.buf_t)
            t.append(time.perf_counter())
            cfr.backward(*fast._structure(), f.leaf_at, fast.leafv, fast.reach, fast.value,
                         fast.regret, fast.sums, fast.buf_m, fast.buf_t, fast.each, True)
            t.append(time.perf_counter())
            fast.played += 1
            fast._observe()
            t.append(time.perf_counter())
            parts += np.diff(t)
        parts /= STEPS
        names = ('resolve', 'match', 'forward', 'backward', 'observe')
        print(f'{threads:>2} thread(s): step {parts.sum():.3f}s = ' +
              ', '.join(f'{n} {p:.3f}' for n, p in zip(names, parts)), flush=True)
    print(f'done in {(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
