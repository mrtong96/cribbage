"""
r16 graded in the one-deck STANDARD game, and a one-deck solve beside it (DESIGN.md §4.6b).

Through `alternate.window_of(removal=True)` -- the integrated leaf weight and two-against-one
belief -- rather than the prototype's wrappers, so this is also the integration's check at scale.
"""
import os
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
import sys, time  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, '/Users/mtong/src/cribbage')
from version_6.src.model import alternate, fitted, solver  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402

RUNS = '/Users/mtong/src/cribbage/version_6/runs'
began = time.perf_counter()
say = lambda line: print(f'{line}   {time.perf_counter() - began:.0f}s', flush=True)
was = fitted.load(f'{RUNS}/standard-r16.npz', STANDARD)
flat, joint = alternate.window_of(STANDARD, 5, removal=True)
say(f'one-deck window built: {joint.pair.size:,} leaf cells, {np.mean(joint.pair == 0):.2%} '
    f'no deal; {joint.kw.size:,} kernel weights over {int((joint.k_at >= 0).sum()):,} leaves')
prior = alternate.priors_of({s: was.tables[s].keeps for s in (PONE, DEALER)}, flat.root_class)


def grade(label, sums):
    judge = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=joint)
    judge.sums[:] = sums
    pone, dealer, value = judge.exploitability()
    say(f'{label:>26} in the one-deck game: epsilon pone {pone:.5f} dealer {dealer:.5f} '
        f'total {pone + dealer:.5f} value {value:+.5f}')


grade('r16 as saved', was.sigma)
fast = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=joint)
for step in range(1, 241):
    fast.iterate()
    if step % 60 == 0:
        say(f'one-deck solve, step {step}')
sums = np.array(fast.sums, copy=True)
pairs = fast.pair_values(dtype=np.float64)
say(f'pair values: {np.mean(fast.joint == 0):.2%} of root pairs no deal, '
    f'range {pairs.min():+.2f} to {pairs.max():+.2f}')
del fast
grade('one-deck solve, 240 steps', sums)
np.save(f'{RUNS}/removal-standard-sums.npy', sums)
say('done')
