"""
One matchup, at the largest sample a budget buys, with no field and no fit (M14, DESIGN.md §4.6).

**This answers a question `tools/rate.py` cannot, and that is why it is a second tool.** A ladder
reports a rating, which is a pooled quantity: it assumes strength is scalar, reads every edge
through the Bradley-Terry link, and shrinks each edge toward what the rest of the field says. Those
assumptions are what let a rating generalise, and they are exactly what a surprising result needs
ruled out.

So this plays the one matchup and reports **the record**. No anchor, no field, no link function,
nothing to shrink toward: two bots, a pile of paired games, and the count of which won. A claim
that survives both instruments is a claim about the bots; a claim that appears only in the pooled
figure is a claim about the model that pooled it.

**It exists because that difference decided a result** (§7, M14 step 8). A 105-edge fidelity field
placed round one of the alternation `+7.19 +/- 2.63` above round eight, at 228 pairs an edge and a
`Field.residual` of 0.53 sigma. Run here at 20,000 pairs the same two bots returned
`0.4938 +/- 0.0013` **the other way** -- a record of 1,303-1,553 -- and `ladder/lattice.py`, which
shares none of this machinery, read 0.4928. The pooled error bar was wrong by `4.4 sigma` while
the field's own diagnostics reported nothing amiss, because at 29 decisive pairs an edge they
cannot.

**The symmetry control is run beside it and is not optional.** A rung against itself must score
exactly 0.5, because the two arms are one game with the labels exchanged (§4.6) -- so anything
else is the driver, the seating join or the seeding rather than cribbage. It is exact at the first
pair rather than statistical, so a run that reports a gap without it has not earned the gap.

**Shards take disjoint seed ranges**, so the run is identical to one contiguous `observe` from the
base seed and remains reproducible from the two numbers printed with it. `pairs.observe` walks
`seed, seed + 1, ...`, which is what makes that true.
"""
import os

#: before numpy, and therefore before anything that imports it
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402 -- the cap above has to precede every one of these
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

#: run as a script, this file's own directory is what is importable and the repo root is not
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.simple import Greedy, Uniform  # noqa: E402
from version_6.src.bot.solved import DECK, REACH, Solved  # noqa: E402
from version_6.src.ladder import lattice, pairs  # noqa: E402
from version_6.src.model import fitted, solver, window  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402
from version_6.src.store import parallel  # noqa: E402

#: bounded by memory rather than by cores (§6.8): one layout and two mounted models a worker
WORKERS = 8

#: the rungs that are not artifacts, so a duel can be fought against a baseline too
FIXED = {'uniform': Uniform, 'greedy': Greedy}

_RUNNING = None


def _install(paths: dict) -> None:
    """One layout and both models, mounted once a worker. A duel needs no cache: there are two."""
    global _RUNNING
    layout = solver.Layout(STANDARD, window.PLIES)
    held = {name: make() for name, make in FIXED.items()}
    for name, (path, prior) in paths.items():
        got = fitted.load(path, STANDARD)
        if got.name != name.removesuffix(f'+{DECK}'):
            raise ValueError(f'{path} calls itself {got.name!r} and is fielded as {name!r}')
        held[name] = Solved(got, layout=layout, prior=prior)
    _RUNNING = held


def _fought(job) -> tuple:
    """
    One shard of one matchup, as `(first, second, seed, scores)`.

    **It reports as it goes**, because `Pool.map` returns nothing until every shard is done and a
    run of this length is otherwise a header line and a three-hour silence. A reader cannot tell
    that from a hang, which is the state a long measurement must never be ambiguous about.
    """
    first, second, seed, many = job

    def along(at, whole, score):
        print(f'    shard {seed:>8}: {at:,}/{whole:,} pairs, {first} at {score:.4f}', flush=True)

    got = pairs.observe(_RUNNING[first], _RUNNING[second], STANDARD, pairs=many, seed=seed,
                        report=along)
    return (first, second, seed, got.scores)


def _drawn(job) -> tuple:
    """One slice of a head-to-head lattice sample, as `(seating, Outcomes)`."""
    hero, villain, seed, many = job
    return (hero, villain), lattice.sampled(_RUNNING[hero], _RUNNING[villain], STANDARD,
                                            hands=many, seed=seed)


def _split(many: int, parts: int) -> list:
    """Where to cut `many` units into `parts`, in order, as evenly as they go."""
    edges = [(many * at) // parts for at in range(parts + 1)]
    return [(edges[at], edges[at + 1]) for at in range(parts)]


def _record(scores) -> str:
    """The raw record, which is the thing this tool exists to print."""
    got = np.asarray(scores, dtype=np.float64)
    won, lost = int((got > 0.5).sum()), int((got < 0.5).sum())
    decisive = won + lost
    #: the record's own binomial sigma, which is the right one **here**: among decisive pairs
    #: there is no third outcome, so the split rate has already been divided out
    sigma = (won - decisive / 2) / math.sqrt(decisive * 0.25) if decisive else float('nan')
    return (f'{won:,}-{lost:,} in decisive pairs, {len(got) - decisive:,} split of {len(got):,}'
            f'   ({sigma:+.2f} sigma on the record alone)')


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('hero', help=f'a round artifact, or one of uniform/greedy; an artifact '
                     f'ending +{DECK} plays its tail on the deck prior (bot/solved.py)')
    ask.add_argument('villain', help='the same')
    ask.add_argument('--pairs', type=int, default=20_000, help='paired games, all on this edge')
    ask.add_argument('--hands', type=int, default=0,
                     help='also read the edge with ladder/lattice.py, which does not play it')
    ask.add_argument('--control', type=int, default=200,
                     help='pairs of the hero against itself, which must score exactly 0.5')
    ask.add_argument('--workers', type=int, default=WORKERS)
    ask.add_argument('--seed', type=int, default=0)
    ask.add_argument('--into', default=None, help='where the observations are written')
    got = ask.parse_args()

    paths, named = {}, []
    for one in (got.hero, got.villain):
        if one in FIXED:
            named.append(one)
            continue
        prior = DECK if one.endswith(f'+{DECK}') else REACH
        path = pathlib.Path(one.removesuffix(f'+{DECK}'))
        name = path.stem if prior == REACH else f'{path.stem}+{DECK}'
        paths[name] = (str(path), prior)
        named.append(name)
    hero, villain = named
    if hero == villain:
        raise SystemExit('a duel needs two rungs; the hero against itself is --control')

    count = max(min(parallel.allowed(got.workers), got.pairs), 1)
    began = time.perf_counter()
    print(f'{hero} against {villain}: {got.pairs:,} pairs on {count} worker(s), seed {got.seed}',
          flush=True)

    #: disjoint seed ranges, so the shards together are one contiguous run from `--seed`
    jobs = [(hero, villain, got.seed + lo, hi - lo)
            for lo, hi in _split(got.pairs, count) if hi > lo]
    if got.control > 0:
        jobs += [(hero, hero, got.seed + got.pairs + lo, hi - lo)
                 for lo, hi in _split(got.control, count) if hi > lo]
    drawn = []
    if got.hands > 0:
        for a, b in ((hero, villain), (villain, hero)):
            drawn += [(a, b, got.seed + at, hi - lo) for at, (lo, hi)
                      in enumerate(_split(got.hands, count)) if hi > lo]

    with parallel.one_thread_each(), mp.Pool(count, initializer=_install,
                                             initargs=(paths,)) as pool:
        done = pool.map(_fought, jobs, chunksize=1)
        sampled = pool.map(_drawn, drawn, chunksize=1) if drawn else []

    merged = {}
    for first, second, seed, scores in done:
        merged.setdefault((first, second), []).extend(scores)
    duel = pairs.Observation(hero, villain, (0, 0), tuple(merged[(hero, villain)]), got.seed)

    print(f'\n{hero} scores {duel.score:.4f} +/- {duel.error:.4f} over {duel.pairs:,} pairs')
    print(f'  record   {_record(duel.scores)}')
    print(f'  implied  {-400 * math.log10(1.0 / max(duel.score, 1e-9) - 1.0):+.2f} Elo, '
          f'from this edge alone and nothing else')
    print(f'  split    {duel.split_rate:.1%} of pairs said nothing')

    if (hero, hero) in merged:
        same = pairs.Observation(hero, hero, (0, 0), tuple(merged[(hero, hero)]), 0)
        print(f'\ncontrol  {hero} against itself scores {same.score:.4f} over {same.pairs:,} '
              f'pairs, and must be exactly 0.5000')
        if same.score != 0.5:
            print('  THE APPARATUS IS NOT SYMMETRIC, and the edge above is not interpretable')

    if sampled:
        held = {}
        for key, out in sampled:
            held[key] = out if key not in held else held[key] + out
        share = lattice.solved(held[(hero, villain)], held[(villain, hero)])[0, 0].mean()
        print(f'\nlattice  {got.hands:,} hands a seating, solved rather than played: '
              f'{hero} takes {float(share):.4f}')

    print(f'\n{(time.perf_counter() - began) / 60:.1f} min', flush=True)
    if got.into is not None:
        print(f'observations -> {pairs.save([duel], got.into, STANDARD)}', flush=True)


if __name__ == '__main__':
    main()
