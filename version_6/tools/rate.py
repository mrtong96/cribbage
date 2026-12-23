"""
The ladder: a field of rungs, every pair of them played (M14 steps 7 and 8, DESIGN.md §4.6, §9.7).

**Two measurements share this tool because they are one measurement.** Step 7 puts version_5's
champion on the field, which is the only thing that says what §4.1 and §4.2 are worth (§2.3); step
8 puts the same model solved at several fidelities on it, which is what §6's threshold is read off.
Both are "rate these rungs against each other", and a second tool would be a second statement of
the pool, the cache and the fit (§6.5).

**The field is weakest first and anchored at uniform play**, which is §9.7's rule and the reason
zero never moves: a rating says how far above uniform a rung sits, not how it compares to whatever
was best last week. `greedy` sits between uniform and everything else so the graph has an edge
nobody wins outright -- a perfectly separated rung sends Bradley-Terry to infinity, which a first
run at 40 pairs duly produced.

**Round robin and not a star, and the reason is not precision.** At equal total pairs the two
designs differ by about 15% in the error on a gap. But a star over `n` rungs has `n - 1` edges and
`n - 1` free parameters, so it fits exactly and `rate.Field.residual` is identically zero -- and
the scalar-skill assumption is what licenses pooling evidence across the field in the first place.
A design that cannot test that assumption reports a summary of something that may not be there,
which for a fidelity family is a live risk: a model solved with fewer CFR iterations is not
obviously a weaker version of one solved with more.

**Budget the total and not the matchup.** Evidence pools, so the error on a gap is set by the
total pairs across the field rather than by the pairs on any one edge. `--pairs` is therefore a
total and is divided by the edge count, which is the opposite of how it reads.

**Memory, not cores, decides the worker count** (§6.8) -- and here it decides the design. A
`Layout` at `STANDARD` is about 1.7 GiB and a mounted model about 0.44 beside it, so a worker
holding a twelve-rung field is 7 GiB and eight of those do not fit on a 36 GiB machine. A worker
therefore keeps a bounded cache and takes its edges in sorted blocks, which makes the resident set
a function of `--cached` rather than of how many rungs are rated. The cost is re-mounting a model
now and then, about twelve seconds, against a matchup that runs for minutes.

**`--lattice` is the other instrument and does not feed the fit.** `ladder/lattice.py` answers the
same question without the variance, and is valid wherever both rungs are board-blind -- but it
returns a rate rather than per-pair scores with an empirical variance, so it is printed beside the
table rather than fitted into it. It is kept because §4.6 records a result taken with it.
"""
import os

#: before numpy, and therefore before anything that imports it
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402 -- the cap above has to precede every one of these
import collections  # noqa: E402
import itertools  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

#: run as a script, this file's own directory is what is importable and the repo root is not
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.simple import Greedy, Uniform  # noqa: E402
from version_6.src.bot.solved import Solved  # noqa: E402
from version_6.src.ladder import lattice, pairs, rate  # noqa: E402
from version_6.src.model import fitted, solver, window  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402
from version_6.src.store import parallel  # noqa: E402
from version_6.tools import champion  # noqa: E402

#: bounded by memory rather than by cores, with `--cached` models resident beside one layout
WORKERS = 8

#: chunks an edge's pairs are cut into. The defect this fixes is that one task a worker leaves
#: nothing to steal: edge costs differ by orders of magnitude -- `uniform` answers instantly where
#: two mounted models take hours -- so the makespan was the slowest single edge and three of six
#: workers sat at zero CPU for a two-hour phase. More tasks than workers is the whole fix
CHUNKS = 8

#: the smallest chunk worth dispatching, in pairs. A model mount is about twelve seconds, so a
#: chunk below this can spend more on re-mounting than the balance buys back
FLOOR = 250

#: blocks a worker to aim for. The chunks are grouped into contiguous blocks only to schedule
#: them and to keep a block's edges adjacent for the cache, so this may depend on the worker count
#: where `CHUNKS` may not
SPARE = 4

#: how many mounted models a worker keeps. Two is the floor -- a matchup needs both ends at once
CACHED = 3

#: the rungs that are not artifacts, built once a worker and never evicted
FIXED = {'uniform': Uniform, 'greedy': Greedy}

_RUNNING = None


def _install(paths: dict, cached: int, crossed: bool) -> None:
    """One layout and an empty cache. The layout is what every mounted model shares."""
    global _RUNNING
    fixed = {name: make() for name, make in FIXED.items()}
    if crossed:
        fixed[champion.CHAMPION] = champion.built(STANDARD)
    _RUNNING = (solver.Layout(STANDARD, window.PLIES), fixed,
                collections.OrderedDict(), paths, cached)


def _bot(name: str):
    """This rung, mounting it if the cache has let it go. Least recently used is evicted."""
    layout, fixed, cache, paths, cached = _RUNNING
    if name in fixed:
        return fixed[name]
    if name in cache:
        cache.move_to_end(name)
        return cache[name]
    got = fitted.load(paths[name], STANDARD)
    if got.name != name:
        raise ValueError(f'{paths[name]} calls itself {got.name!r} and is fielded as {name!r}: a '
                         'rating table is keyed by name and two runs must not answer to one')
    cache[name] = Solved(got, layout=layout, name=name)
    while len(cache) > max(cached, 2):
        cache.popitem(last=False)
    return cache[name]


def _block(job) -> list:
    """One worker's share of the chunks, in order, so the cache holds what the next one wants."""
    out = []
    for first, second, seed, many in job:
        got = pairs.observe(_bot(first), _bot(second), STANDARD, pairs=many, seed=seed)
        out.append((first, second, seed, got.scores))
    return out


def _drawn(job) -> tuple:
    """One slice of a head-to-head lattice sample, as `(seating, Outcomes)`."""
    hero, villain, seed, many = job
    return (hero, villain), lattice.sampled(_bot(hero), _bot(villain), STANDARD,
                                            hands=many, seed=seed)


def _chunked(edges, each: int, seed: int) -> list:
    """
    Every edge cut into runs of pairs, in order, as `(first, second, seed, pairs)`.

    **The cut is by pair offset, so it changes nothing about what is played.** `pairs.observe`
    plays its `at`-th pair at `seed + at`, so an edge begun at `seed` and cut at the offsets
    `_split` gives covers exactly the seeds one uncut call would have: the scores concatenate back
    to the same tuple, in the same order, bit for bit. The cut is therefore a scheduling decision
    with no statistical content, which is the only kind of cut worth making here.

    **It is a function of the edge and not of the worker count**, so a field rated on four workers
    and one rated on ten play the same games.

    **The edges are strided apart and not offset by one**, which is a correctness fix and not a
    tidying. `play_game` draws its deck from the seed alone, so an edge starting at `seed + at`
    shared 3,995 of its 4,000 decks with every other edge. Measured on the observations §4.6 kept,
    that put edges which share a rung at a correlation of **+0.49** where `rate.fit` assumes zero,
    and a block bootstrap over those decks put the marginal ratings at `+/- 17.2` where the field
    reported `+/- 11.8`. Striding by `each` makes the decks disjoint and the assumption true.
    """
    out = []
    for at, (first, second) in enumerate(edges):
        parts = max(1, min(CHUNKS, each // FLOOR))
        out += [(first, second, seed + at * each + lo, hi - lo) for lo, hi in _split(each, parts)]
    return out


def _gathered(done) -> list:
    """
    The chunks rejoined, one `Observation` an edge, in the order they were played.

    **The chunks rejoin before anything reads them**, so the fit sees one row an edge as it always
    did and the matchup table prints one line. Leaving them apart would work arithmetically --
    `rate.fit` weights rows independently -- but each chunk's own `error` is an estimate, and
    weighting by eight noisy estimates where one good one exists is a worse fit for no gain.

    `pool.map` returns in task order and the blocks are contiguous slices of `_chunked`'s output,
    so appending in arrival order restores the uncut tuple exactly. The edge keeps the seed of its
    first chunk, which is the seed the uncut run would have carried.
    """
    out = collections.OrderedDict()
    for block in done:
        for first, second, seed, scores in block:
            was = out.get((first, second))
            out[(first, second)] = (seed if was is None else was[0],
                                    (was[1] if was else ()) + tuple(scores))
    return [pairs.Observation(first, second, (0, 0), scores, seed)
            for (first, second), (seed, scores) in out.items()]


def _split(many: int, parts: int) -> list:
    """Where to cut `many` units into `parts`, in order, as evenly as they go."""
    edges = [(many * at) // parts for at in range(parts + 1)]
    return [(edges[at], edges[at + 1]) for at in range(parts)]


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('models', nargs='+', help='round artifacts; each is a rung named by its file')
    ask.add_argument('--pairs', type=int, default=24_000,
                     help='TOTAL paired games across the field, not per matchup')
    ask.add_argument('--champion', action='store_true', help="field version_5's champion too")
    ask.add_argument('--lattice', nargs=2, metavar=('HERO', 'VILLAIN'), default=None,
                     help='also read these two with ladder/lattice.py, which does not fit')
    ask.add_argument('--hands', type=int, default=50_000, help='hands a seating for --lattice')
    ask.add_argument('--workers', type=int, default=WORKERS)
    ask.add_argument('--cached', type=int, default=CACHED, help='mounted models a worker keeps')
    ask.add_argument('--seed', type=int, default=0)
    ask.add_argument('--into', default=None, help='where the observations are written')
    got = ask.parse_args()

    paths = {pathlib.Path(one).stem: str(one) for one in got.models}
    if len(paths) != len(got.models):
        raise SystemExit('two models share a file name, and a rung is named by its file')
    names = sorted(FIXED) + ([champion.CHAMPION] if got.champion else []) + sorted(paths)
    edges = list(itertools.combinations(names, 2))
    each = max(got.pairs // len(edges), 1)
    count = min(parallel.allowed(got.workers), len(edges))

    began = time.perf_counter()
    print(f'{len(names)} rungs, {len(edges)} edges, {each:,} pairs each '
          f'({each * len(edges):,} total) on {count} worker(s)', flush=True)

    #: sorted, then cut into contiguous blocks: consecutive edges share their first rung, so a
    #: worker's cache turns over once a block rather than once an edge
    numbered = _chunked(edges, each, got.seed)
    blocks = min(SPARE * count, len(numbered))
    jobs = [one for one in (numbered[lo:hi] for lo, hi in _split(len(numbered), blocks)) if one]
    drawn = []
    if got.lattice is not None:
        hero, villain = got.lattice
        for a, b in ((hero, villain), (villain, hero)):
            drawn += [(a, b, got.seed + at, many) for at, (lo, hi) in
                      enumerate(_split(got.hands, count)) for many in [hi - lo] if many]

    with parallel.one_thread_each(), mp.Pool(count, initializer=_install,
                                             initargs=(paths, got.cached, got.champion)) as pool:
        done = pool.map(_block, jobs, chunksize=1)
        sampled = pool.map(_drawn, drawn, chunksize=1) if drawn else []

    seen = _gathered(done)
    field = rate.fit(seen)

    #: **the matchups before the fit**, because a rating is a summary and the scores are the
    #: evidence. A run printing only the summary answers a question about itself with another run
    print(f'\n{"matchup":<48}{"score":>9}{"+/-":>8}{"pairs":>8}{"decisive":>10}', flush=True)
    for one in sorted(seen, key=lambda x: -x.score):
        print(f'{f"{one.first} vs {one.second}":<48}{one.score:>9.4f}{one.error:>8.4f}'
              f'{one.pairs:>8,}{one.decisive:>10,}', flush=True)

    print(f'\n{field.table()}', flush=True)
    print(f'\nresidual {field.residual:.2f} sigma over {len(seen)} matchup(s), '
          f'{(time.perf_counter() - began) / 60:.1f} min', flush=True)

    if sampled:
        merged = {}
        for key, out in sampled:
            merged[key] = out if key not in merged else merged[key] + out
        hero, villain = got.lattice
        share = lattice.solved(merged[(hero, villain)], merged[(villain, hero)])[0, 0].mean()
        print(f'lattice, {got.hands:,} hands a seating: {hero} takes {float(share):.4f}',
              flush=True)

    if got.into is not None:
        print(f'observations -> {pairs.save(seen, got.into, STANDARD)}', flush=True)


if __name__ == '__main__':
    main()
