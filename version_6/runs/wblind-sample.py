"""
`W_blind` at STANDARD: the EV model's own win surface, sampled and solved (DESIGN.md §4.3r, M15).

**The objective a board loop grades against has to be the continuation value of the policy that
plays the window.** Priced for anyone else, `exploitability` reads part of the disagreement
between the two rather than the board's edge -- measured at 0.075 in win probability with a
greedy stand-in, which is fifteen times §4.3r's threshold. So the surface is the EV model against
itself, and this is what producing it costs.

**One sample serves both seats.** `lattice.solved` wants the matchup from each seating, and for
self-play those are the same distribution: a hand's `joint` already holds the pone's awards on
one axis and the dealer's on the other. Feeding the pooled sample to both feeds is therefore
exact and not an approximation, and it is what makes a self-play surface half the price of a
matchup's.

Sampled in blocks so the surface arrives with its own error bar. The blocks are independent
samples of the same thing, so their spread is `W`'s sampling noise at a block's size, and the
pooled noise falls from there as `1 / sqrt(blocks)` -- which is what says whether the surface is
sharp enough to decide a 0.005 edge.
"""
import os

#: before numpy, as everywhere else in this project
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, '/Users/mtong/src/cribbage')

from version_6.src.bot.solved import Solved  # noqa: E402
from version_6.src.ladder import lattice  # noqa: E402
from version_6.src.model import fitted, solver, window  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402
from version_6.src.store import parallel  # noqa: E402

#: seeds a block apart. Far enough that no two blocks walk into the same stretch of one stream,
#: which `np.random.seed` does not promise but which spacing makes vanishingly unlikely
APART = 1_000_003

_RUNNING = None


def _install(path: str) -> None:
    """One layout and two mounts a worker. The layout is the eleven seconds; the mounts are free."""
    global _RUNNING
    layout = solver.Layout(STANDARD, window.PLIES)
    got = fitted.load(path, STANDARD)
    _RUNNING = (Solved(got, layout=layout, name='hero'),
                Solved(got, layout=layout, name='villain'))


def _block(job) -> tuple:
    """One block of hands, as `(its seed, how long it took, what it saw)`."""
    seed, many = job
    hero, villain = _RUNNING
    began = time.perf_counter()
    got = lattice.sampled(hero, villain, STANDARD, many, seed)
    return seed, time.perf_counter() - began, got.joint, got.first, got.hands


def _spread(blocks, boards) -> tuple:
    """Each block's surface solved alone, and the spread of the answers, per board."""
    each = []
    for joint, first, hands in blocks:
        one = lattice.Outcomes(STANDARD, joint, first, hands)
        got = lattice.solved(one, one)
        each.append([float(got[p, d, lattice.HERO_PONE]) for p, d in boards])
    return np.array(each).mean(axis=0), np.array(each).std(axis=0, ddof=1)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('model', help='the EV model whose own surface this is')
    ask.add_argument('--blocks', type=int, default=24, help='independent samples')
    ask.add_argument('--each', type=int, default=4_000, help='hands a block')
    ask.add_argument('--workers', type=int, default=8)
    ask.add_argument('--seed', type=int, default=0)
    ask.add_argument('--into', default=None, help='where the pooled surface is kept')
    ask.add_argument('--blocks-into', default=None,
                     help='where the blocks are kept, so a later run need not resample to '
                          'ask what the noise was')
    got = ask.parse_args()

    began = time.perf_counter()
    jobs = [(got.seed + at * APART, got.each) for at in range(got.blocks)]
    total = got.blocks * got.each
    print(f'W_blind from {got.model}: {got.blocks} block(s) of {got.each:,}, '
          f'{total:,} hands on {got.workers} worker(s)', flush=True)

    with parallel.one_thread_each(), mp.Pool(got.workers, initializer=_install,
                                             initargs=(got.model,)) as pool:
        done = pool.map(_block, jobs, chunksize=1)

    wall = time.perf_counter() - began
    spent = sum(took for _, took, *_ in done)
    print(f'  sampled            {wall / 60:8.1f} min wall, {spent / 3600:.2f} core-h', flush=True)
    print(f'  per hand           {spent / total * 1000:8.2f} ms   '
          f'{total / spent:.2f} hands/s a core', flush=True)
    for many in (50_000, 200_000, 1_000_000):
        print(f'  {many:>9,} hands  {many * spent / total / 3600:8.2f} core-h   '
              f'{many * spent / total / 3600 / got.workers:6.2f} h on {got.workers}', flush=True)

    blocks = [(joint, first, hands) for _, _, joint, first, hands in done]
    pooled = lattice.Outcomes(STANDARD, sum(one[0] for one in blocks),
                              sum(one[1] for one in blocks), sum(one[2] for one in blocks))
    print(f'\n  {pooled!r}', flush=True)

    boards = [(0, 0), (60, 60), (100, 100), (110, 110), (115, 115), (118, 118),
              (120, 120), (120, 115), (115, 120), (90, 120)]
    mean, sd = _spread(blocks, boards)
    held = lattice.solved(pooled, pooled)
    print(f'\n{"board":>12}{"pooled":>9}{"block SD":>10}{"pooled SD":>11}'
          f'{"hands for 0.001":>17}', flush=True)
    for at, (p, d) in enumerate(boards):
        thin = sd[at] / np.sqrt(got.blocks)
        want = got.each * (sd[at] / 0.001) ** 2
        print(f'{f"{p},{d}":>12}{held[p, d, lattice.HERO_PONE]:9.4f}{sd[at]:10.5f}'
              f'{thin:11.5f}{want:17,.0f}', flush=True)

    worst = float(np.max(sd))
    print(f'\nworst block SD {worst:.5f} at {got.each:,} hands -> pooled '
          f'{worst / np.sqrt(got.blocks):.5f} over {total:,}', flush=True)
    print(f'0.001 everywhere wants {got.each * (worst / 0.001) ** 2:,.0f} hands, '
          f'{got.each * (worst / 0.001) ** 2 * spent / total / 3600:,.1f} core-h', flush=True)

    if got.into is not None:
        np.savez_compressed(got.into, joint=pooled.joint, first=pooled.first,
                            hands=np.int64(pooled.hands))
        print(f'\nsurface -> {got.into}', flush=True)
    if got.blocks_into is not None:
        #: **the blocks and not only their pooled sum.** The spread above is the only
        #: statement of this surface's error, and a sum cannot be taken apart again -- so a
        #: later question about the noise would cost the whole sample a second time
        np.savez_compressed(got.blocks_into,
                            joint=np.array([one[0] for one in blocks]),
                            first=np.array([one[1] for one in blocks]),
                            hands=np.array([one[2] for one in blocks]),
                            seeds=np.array([seed for seed, *_ in done]))
        print(f'blocks  -> {got.blocks_into}', flush=True)
    print(f'done in {(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
