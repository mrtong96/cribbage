"""r16 graded in the joint (card-removal-weighted) STANDARD game, and a weighted solve beside it."""
import os
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
import sys, time  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, '/Users/mtong/src/cribbage')
sys.path.insert(0, '/Users/mtong/src/cribbage/version_6/runs')
import compat_prototype as compat  # noqa: E402
from version_6.src.model import alternate, fitted, solver  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402

DT = np.float64
began = time.perf_counter()
say = lambda line: print(f'{line}   {time.perf_counter() - began:.0f}s', flush=True)
was = fitted.load('/Users/mtong/src/cribbage/version_6/runs/standard-r16.npz', STANDARD)
flat, plain = alternate.window_of(STANDARD, 5)
say('window built')
prior = alternate.priors_of({s: was.tables[s].keeps for s in (PONE, DEALER)}, flat.root_class)
weight, Z = compat.build(flat, prior, DT)
joint = compat.Weighted(plain, weight)
assert weight.size == solver.Compiled(flat, {}, prior=prior, dtype=DT).leafv.size
say(f'pair weight built: Z {Z:.4f}, {weight.size:,} leaf cells, '
    f'{np.mean(weight == 0):.2%} impossible, max {weight.max():.3f}')


def grade(label, sums):
    for name, tab in (('plain game', plain), ('joint game', joint)):
        judge = solver.Compiled(flat, {}, prior=prior, dtype=DT, tabulate=tab)
        judge.sums[:] = sums
        pone, dealer, value = judge.exploitability()
        say(f'{label:>28} in the {name}: epsilon pone {pone:.5f} dealer {dealer:.5f} '
            f'total {pone + dealer:.5f} value {value:+.5f}')
        del judge


grade('r16 as saved', was.sigma)
fast = solver.Compiled(flat, {}, prior=prior, dtype=DT, tabulate=joint)
for step in range(1, 241):
    fast.iterate()
    if step % 60 == 0:
        say(f'weighted solve, step {step}')
sums = np.array(fast.sums, copy=True)
del fast
grade('weighted solve, 240 steps', sums)
np.save('/Users/mtong/src/cribbage/version_6/runs/compat-standard-sums.npy', sums)
say('done')
