"""
Re-solve one model's head at a different step count, keeping everything else (M14 step 8).

**This is the fidelity grid's cleanest axis**, because it is the only one that moves a single dial.
A model's strength comes from two things solved against each other (§4.3k) -- the discard tables a
sweep produced, and the head those tables were priced against -- and an alternation run at a
different `steps` moves both, because every round's discard is priced off that round's solve. Re-
solving from *stored* counts moves only the second: the tables are the ones on disk, the prior they
imply is the same prior, and what differs between the artifacts this writes is `sigma` and `pairs`
and nothing else.

So a rating difference between two of these is what the CFR iterations bought, with no sweep noise
in it. §4.3k puts the average strategy's own value inside a spread of 0.011 from 30 steps to 480,
which makes this the axis most likely to come back flat -- and a flat result is worth having
cheaply rather than inferred from a run that also changed the sample.

**The prior is rebuilt and not stored**, which is what makes this possible at all: `priors_of`
derives it from the tables, and the tables are what `model/fitted.py` keeps. Nothing about a solve
is carried forward -- regrets accumulated against one prior are a different game's regrets, and
§4.3k declines to warm-start from them for the same reason here as there.
"""
import os

#: before numpy, and therefore before anything that imports it
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402 -- the cap above has to precede every one of these
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

#: run as a script, this file's own directory is what is importable and the repo root is not
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.model import alternate, fitted, solver  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import CRAMPED, MINI, NARROW, STANDARD, TINY  # noqa: E402

SIZES = {'standard': STANDARD, 'narrow': NARROW, 'cramped': CRAMPED, 'mini': MINI, 'tiny': TINY}


class _Held:
    """
    What `fitted.of_round` reads off a round, which is one field.

    A shim rather than a `Round`, because a re-solve has no round: there was no sweep, nothing
    moved and `value`, `moved` and `settled` would be numbers about something that did not happen.
    Going through `of_round` anyway is deliberate -- it is where the average strategy is taken, and
    its docstring is why that has to happen after `pair_values` and not beside it.
    """

    __slots__ = ('held',)

    def __init__(self, counts: dict):
        self.held = counts


def resolved(got: fitted.Fitted, steps: int, name: str, window=None) -> fitted.Fitted:
    """One model's tables, with a head solved at `steps` instead of whatever made it."""
    flat, tabulate = alternate.window_of(got.size, got.plies) if window is None else window
    prior = alternate.priors_of({seat: got.tables[seat].keeps for seat in (PONE, DEALER)},
                                flat.root_class)
    solve = solver.Compiled(flat, {}, prior=prior, dtype=np.float64, tabulate=tabulate)
    for _ in range(steps):
        solve.iterate()
    return fitted.of_round(name, got.size, _Held(got.counts), solve, plies=got.plies,
                           board=got.board, table=got.table, rounds=got.rounds, steps=steps,
                           swept=got.swept)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('model', help='a round artifact, as tools/fit.py writes')
    ask.add_argument('--steps', type=int, nargs='+', required=True,
                     help='one artifact is written per step count')
    ask.add_argument('--size', default='standard', choices=sorted(SIZES))
    ask.add_argument('--into', default='runs', help='where the re-solved models are written')
    got = ask.parse_args()

    size = SIZES[got.size]
    into = pathlib.Path(got.into)
    into.mkdir(parents=True, exist_ok=True)
    was = fitted.load(got.model, size)
    began = time.perf_counter()
    print(f'{was!r}, re-solved at {got.steps}', flush=True)

    #: built once and reused, because it depends on the size and not on the prior -- minutes
    #: against the seconds a solve takes, and this loop solves several
    window = alternate.window_of(size, was.plies)
    for steps in got.steps:
        name = f'{was.name}-s{steps:04d}'
        at = time.perf_counter()
        path = fitted.save(resolved(was, steps, name, window), into / f'{name}.npz')
        print(f'  {steps:>5} steps: {time.perf_counter() - at:7.1f}s -> {path}', flush=True)
    print(f'done in {(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
