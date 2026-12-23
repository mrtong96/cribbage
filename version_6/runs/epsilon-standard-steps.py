"""
`epsilon` at STANDARD for one alternation artifact, at several step counts (DESIGN.md §4.1b).

Never measured at full size: §4.2b's schedule table and §4.1b's convergence table are both
`CRAMPED`. This reconstructs a round's solve from an artifact's own prior and reads
`Compiled.exploitability` at each mark, which is the self-consistent form -- the boundary is
re-solved against the profile's average-strategy belief before the two best responses run.

**Reading it perturbs it** (§4.1b): `exploitability` overwrites `reach`, `sigma` and `value`, and
§4.2b's dynamic cycles rather than converging, so the perturbation does not wash out. Every
mutable array is snapshotted before the read and restored after, and the restore is then checked
bit-for-bit -- so continuing to iterate is provably the same run as one that never read.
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

from version_6.src.model import alternate, fitted, solver  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402

#: every slot `exploitability` or `iterate` may write. `flat`, `tabulate` and `prior` are the
#: problem rather than the state, and `belief` is included because a wrong restore of it is
#: exactly the failure §4.1b describes
MUTABLE = ('leafv', 'reach', 'value', 'regret', 'sums', 'sigma', 'buf_m', 'buf_t', 'each', 'belief')


def _snapshot(fast) -> dict:
    """Every mutable array of the solve, copied."""
    out = {}
    for name in MUTABLE:
        held = getattr(fast, name, None)
        out[name] = None if held is None else np.array(held, copy=True)
    out['played'] = getattr(fast, 'played', None)
    return out


def _restore(fast, held: dict) -> None:
    for name in MUTABLE:
        if held[name] is not None:
            getattr(fast, name)[...] = held[name]
    if held['played'] is not None:
        fast.played = held['played']


def _same(fast, held: dict) -> bool:
    """Whether the solve is bit-for-bit what it was, which is what makes the next step honest."""
    for name in MUTABLE:
        if held[name] is None:
            continue
        if not np.array_equal(np.asarray(getattr(fast, name)), held[name]):
            return False
    return True


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('model', help='a round artifact, whose own prior the solve is rebuilt from')
    ask.add_argument('--marks', type=int, nargs='+', default=[240, 720, 2000],
                     help='step counts to read epsilon at, ascending')
    ask.add_argument('--plies', type=int, default=5)
    got = ask.parse_args()

    marks = sorted(set(got.marks))
    began = time.perf_counter()
    was = fitted.load(got.model, STANDARD)
    print(f'{was.name}: epsilon at {", ".join(f"{one:,}" for one in marks)} steps, '
          f'{was.rounds} round(s) of provenance', flush=True)

    flat, tabulate = alternate.window_of(STANDARD, got.plies)
    print(f'  window built, {time.perf_counter() - began:.0f}s', flush=True)

    axes = flat.root_class
    tables = was.tables
    prior = alternate.priors_of({seat: tables[seat].keeps for seat in (PONE, DEALER)}, axes)
    fast = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tabulate)

    done = 0
    for mark in marks:
        for _ in range(mark - done):
            fast.iterate()
        done = mark
        held = _snapshot(fast)
        pone, dealer, value = fast.exploitability()
        _restore(fast, held)
        print(f'  {mark:>6,} steps   epsilon pone {pone:8.5f}   dealer {dealer:8.5f}   '
              f'total {pone + dealer:8.5f}   value {value:+.5f}   '
              f'restored {"yes" if _same(fast, held) else "NO"}   '
              f'{time.perf_counter() - began:.0f}s', flush=True)

    print(f'done in {(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
