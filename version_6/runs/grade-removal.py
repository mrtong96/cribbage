"""
Fitted models graded in the one-deck STANDARD game (DESIGN.md §4.6b): how much a best response
takes from each model's play, under the rules and nothing else.

Each model is graded twice: under its **own** discard prior, which is the game its discards put it
in, and under **r16's**, so every model is read against one common deal distribution and the
difference is the play alone. Usage: grade-removal.py MODEL.npz [MODEL.npz ...]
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
flat, joint = alternate.window_of(STANDARD, 5, removal=True)
say('one-deck window built')


def prior_of(got):
    return alternate.priors_of({s: got.tables[s].keeps for s in (PONE, DEALER)}, flat.root_class)


common = prior_of(fitted.load(f'{RUNS}/standard-r16.npz', STANDARD))
for path in sys.argv[1:]:
    got = fitted.load(path, STANDARD)
    for label, prior in (('own discards', prior_of(got)), ("r16's discards", common)):
        judge = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=joint)
        judge.sums[:] = got.sigma
        pone, dealer, value = judge.exploitability()
        say(f'{got.name:>22} under {label:>14}: epsilon pone {pone:.5f} dealer {dealer:.5f} '
            f'total {pone + dealer:.5f} value {value:+.5f}')
        del judge
say('done')
