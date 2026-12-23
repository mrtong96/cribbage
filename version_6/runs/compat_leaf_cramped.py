"""CRAMPED: plain, leaf-weighted and fully joint solves, each graded in the fully joint game."""
import sys, time
import numpy as np
sys.path.insert(0, '/Users/mtong/src/cribbage')
sys.path.insert(0, '/Users/mtong/src/cribbage/version_6/runs')
import compat_leaf  # noqa: E402
import compat_prototype as compat  # noqa: E402
from version_6.src.model import alternate, solver  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import CRAMPED  # noqa: E402

t0 = time.time()
flat, plain = alternate.window_of(CRAMPED, 5)
got = alternate.alternate(CRAMPED, rounds=3, steps=240, window=(flat, plain))
prior = alternate.priors_of({s: got[-1].tables[s].keeps for s in (PONE, DEALER)}, flat.root_class)
weight, Z = compat.build(flat, prior)
kw, k_at = compat_leaf.leaf_weights(plain, flat.layout)
games = {'plain': plain, 'leaf weight': compat.Weighted(plain, weight),
         'joint': compat_leaf.Joint(plain, weight, kw, k_at)}


def grade(tab, sums):
    judge = solver.Compiled(flat, {}, prior=prior, tabulate=tab, dtype=np.float64)
    judge.sums[:] = sums
    return judge.exploitability()


for steps in (240, 1000):
    for name, tab in games.items():
        fast = solver.Compiled(flat, {}, prior=prior, tabulate=tab, dtype=np.float64)
        for _ in range(steps):
            fast.iterate()
        own = grade(tab, fast.sums)
        real = grade(games['joint'], fast.sums)
        print(f'{steps:5d} steps, trained {name:>11}: own game {own[0] + own[1]:.4f} '
              f'value {own[2]:+.4f} | fully joint game {real[0]:.4f} + {real[1]:.4f} = '
              f'{real[0] + real[1]:.4f} value {real[2]:+.4f}   {time.time() - t0:.0f}s', flush=True)
