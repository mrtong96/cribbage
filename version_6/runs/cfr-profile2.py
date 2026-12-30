"""
The code pass on a `STANDARD` CFR step, timed piece by piece against what it replaced: the old
`backward` (column-wise leaf sums) and numpy's belief update, the resolve at the eight-thread cap,
the one-deck scaling pass on its own, and how many one-card leaves need `resolve_12`'s swapped
`resolve_21` at all.

    python version_6/runs/cfr-profile2.py <old cfr.py> > version_6/runs/cfr-profile2.log
"""
import importlib.util
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.jit import cfr, sweep, threads  # noqa: E402
from version_6.src.ladder import lattice  # noqa: E402
from version_6.src.model import alternate, boundary, fitted, solver  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
BOARD = (119, 119)


def timed(work, times=5):
    work()
    began = time.perf_counter()
    for _ in range(times):
        work()
    return (time.perf_counter() - began) / times


def main():
    spec = importlib.util.spec_from_file_location('cfr_old', sys.argv[1])
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    held = np.load(RUNS / 'wblind-standard-removal-r16.npz')
    drawn = lattice.Outcomes(S, held['joint'], held['first'], int(held['hands']))
    was = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    flat, tab = alternate.window_of(S, 5, removal=True)
    shifted = lattice.objective(lattice.solved(drawn, drawn), S, BOARD)
    tab.restate(shifted, boundary.needs_at(S, BOARD))
    prior = alternate.priors_of({seat: was.tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    fast = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tab)
    for _ in range(4):
        fast.iterate()
    f = fast.flat
    print(f'{tab.count:,} leaves, leafv {fast.leafv.size:,} values '
          f'({fast.leafv.nbytes / 2**30:.2f} GiB), '
          f'axis {fast.reach.shape}', flush=True)

    def back(module):
        return lambda: module.backward(*fast._structure(), f.leaf_at, fast.leafv, fast.reach,
                                       fast.value, fast.regret, fast.sums, fast.buf_m,
                                       fast.buf_t, fast.each, False)
    print(f'backward: old {timed(back(old)):.3f}s, new {timed(back(cfr)):.3f}s', flush=True)

    belief = fast.belief.copy()

    def numpy_way():
        belief[...] += (fast.reach - belief) / 7

    def kernel_way():
        cfr.observe(belief, fast.reach, 7.0)
    print(f'observe: numpy {timed(numpy_way):.3f}s, kernel {timed(kernel_way):.3f}s', flush=True)

    out = fast.leafv.copy()
    whole = timed(lambda: tab.resolve(fast.belief, out, scale=fast.scale))
    alone = timed(lambda: sweep.scale_into(out, tab.pair, float(fast.scale))) if tab.removal else 0.0
    print(f'resolve at {threads.THREADS} threads {whole:.3f}s (the scaling now inside it; alone '
          f'it is {alone:.3f}s)', flush=True)

    ones = tab.holds == 1
    if ones.any():
        units = np.unique(tab.unit[ones])
        need = np.array([bool(tab.flag12[u].any()) for u in units])
        print(f'one-card leaves: {int(ones.sum()):,} of {tab.count:,}; their tensors needing the '
              f'swapped resolve: {need.mean():.1%} of {units.size:,}', flush=True)


if __name__ == '__main__':
    main()
