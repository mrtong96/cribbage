"""
Compare what the EV model says a hand is worth to what the hand pays it (M14 step 6).

**It lives outside `src/` for the reason `fit.py` does**: it is a run, not a component. What it
adds to `ladder/audit.py` is where the model is loaded from, how many processes the hands may use,
and the two environment facts below, none of which a library should decide.

**The thread cap is set before numpy is imported**, which is the only place it can be set for this
process, and `store/parallel.one_thread_each` covers the workers. §4.3k measures the cap worth
1.3x in one process and 4.8x across fourteen. **And the main guard is load-bearing**, for the
reason `model/sweeping.py` sets out at length: without one a worker re-runs this module, reaches a
pool of its own, dies, and is replaced by a parent that does not know why.

**A shard here is an independent sample and not a slice of one.** This is the difference from the
sweep, where the deals are given and splitting them is exact: an audit *draws* its hands, and the
deck stream belongs to the thread, so each worker is handed its own seed and the shards are
summed as the separate samples they are (`Residuals.__add__`). A sharded run therefore answers
close to a serial one rather than bit for bit, and only the serial one is reproducible from a
single seed.

**Each worker loads the artifact itself rather than being sent one.** A `Fitted` at `STANDARD` is
50 MB on disk and mounts a layout of 2.17 GiB beside it, and the layout is what a worker cannot
avoid paying for -- `bot/solved.Solved` needs it to read the head's mixture inside the window. So
the resident cost of this run is about that much a worker, which is the figure to check against
the machine before choosing a worker count, and not the per-hand cost.

**An audited hand costs about twice a played one, and that is `expected` repricing the split.**
`throws` prices all fifteen to choose one and `expected` prices all fifteen again to report the
chosen one's terms, because a `Bot` keeps no working state between the two and `discard.terms_for`
is where the fifteen are priced. Halving it would mean either a second single-split path through
the pricing or a cache on a served policy, and §6.5 and §4.6 respectively are why neither is here
for a measurement's benefit. What it means for a run is that the hand count buys precision at
twice the rate a game does, and the rate is what §4.3k's figures are in.
"""
import os

#: before numpy, and therefore before anything that imports it
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402 -- the cap above has to precede every one of these
import functools  # noqa: E402
import multiprocessing as mp  # noqa: E402
import operator  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

#: run as a script, this file's own directory is what is importable and the repo root is not
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.solved import Solved  # noqa: E402
from version_6.src.ladder import audit  # noqa: E402
from version_6.src.model import fitted  # noqa: E402
from version_6.src.rules.size import CRAMPED, MINI, NARROW, STANDARD, TINY  # noqa: E402
from version_6.src.store import parallel  # noqa: E402

SIZES = {'standard': STANDARD, 'narrow': NARROW, 'cramped': CRAMPED, 'mini': MINI, 'tiny': TINY}

#: how many processes this run takes unless told otherwise. Not the machine: an audit mounts a
#: layout a worker and the binding resource is memory rather than cores (§6.8)
WORKERS = 10

#: the smallest shard worth a process. A worker is spawned, so it pays for its own imports and for
#: mounting the model before it plays a hand, and that is far more than a sweep's worker pays
SHARD = 500

#: the model this worker was started for, mounted once rather than sent with every shard
_RUNNING = None


def _install(path: str, which: str, dealer: str = None) -> None:
    """
    Give this worker the model, in both chairs, over one layout -- or `dealer` in the dealer's.

    **Each chair is audited against its own model's claim**, so a cross audit asks whether a model
    is paid what it said against an opponent it was not solved against, which self-play cannot.
    """
    global _RUNNING
    size = SIZES[which]
    got = fitted.load(path, size)
    first = Solved(got, seed=0)
    other = got if dealer is None else fitted.load(dealer, size)
    _RUNNING = (size, first, Solved(other, layout=first.head.layout, seed=0))


def _shard(job) -> audit.Residuals:
    many, seed = job
    size, pone, dealer = _RUNNING
    #: the deals come from the seed and the lays from the bots, so both are reseeded per shard --
    #: two shards sharing bot streams would play correlated pegging over uncorrelated deals
    pone.reseed(2 * seed + 1)
    dealer.reseed(2 * seed + 2)
    return audit.audited(pone, dealer, size, many, seed=seed)


def _cuts(many: int, parts: int) -> list:
    """How many hands each shard plays, as evenly as they go."""
    edges = [(many * at) // parts for at in range(parts + 1)]
    return [edges[at + 1] - edges[at] for at in range(parts)]


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('model', help='a round artifact, as tools/fit.py writes')
    ask.add_argument('--size', default='standard', choices=sorted(SIZES))
    ask.add_argument('--hands', type=int, default=20_000)
    ask.add_argument('--workers', type=int, default=WORKERS)
    ask.add_argument('--seed', type=int, default=0)
    ask.add_argument('--dealer', default=None,
                     help='a second artifact for the dealer\'s chair; `model` is the pone')
    got = ask.parse_args()

    began = time.perf_counter()
    count = min(parallel.allowed(got.workers), max(got.hands // SHARD, 1))
    print(f'{got.model} at {got.size}'
          f'{"" if got.dealer is None else f" (pone) against {got.dealer} (dealer)"}, '
          f'{got.hands:,} hands on {count} worker(s)', flush=True)

    if count < 2:
        _install(got.model, got.size, got.dealer)
        out = _shard((got.hands, got.seed))
    else:
        jobs = [(many, got.seed + at) for at, many in enumerate(_cuts(got.hands, count))]
        with parallel.one_thread_each(), mp.Pool(count, initializer=_install,
                                                 initargs=(got.model, got.size, got.dealer)) as pool:
            out = functools.reduce(operator.add, pool.map(_shard, jobs, chunksize=1))

    spent = time.perf_counter() - began
    print(out.table(), flush=True)
    print(f'{spent:.1f}s, {1000 * spent / max(out.hands, 1):.1f} ms a hand', flush=True)


if __name__ == '__main__':
    main()
