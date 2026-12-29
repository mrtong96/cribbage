"""
How much the re-solve is worth: `Resolving` against `Solved` on the lattice (DESIGN.md §4.6b).

The lattice (`ladder/lattice.py`) is the instrument for a gap this small: both bots are board-blind,
so a hand's outcome distribution is all a win rate needs, and the boards are solved rather than
played. **Paired to the hand**: in a chunk both seatings deal the same hands, and each chair's
stream is reseeded every hand by the chair and the hand alone -- so a hand on which `Resolving`
never re-solves is played identically by the two bots and cancels, and the estimate's noise is
only the hands it acted on. Chunks are independent, and the error is their spread.

    python version_6/runs/resolve-lattice.py --variants A,B --chunks 16 --hands 3000

Prints, for each variant (`VARIANTS`), the win share against `Solved` at nil-nil over both deals,
its standard error across chunks, the implied rating points, and how often and how expensively the
re-solve fired. The whole re-solve as first built took 0.49559 +/- 0.00028 over 14 chunks of 3,000
(-3.07 +/- 0.20 rating points): the deck belief and the uniform range cost more, against an
opponent that is the model, than the re-solve buys.
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.resolving import Resolving  # noqa: E402
from version_6.src.bot.solved import Solved  # noqa: E402
from version_6.src.game import driver  # noqa: E402
from version_6.src.ladder import lattice  # noqa: E402
from version_6.src.model import fitted, solver, window  # noqa: E402
from version_6.src.rules import deck  # noqa: E402
from version_6.src.rules.seats import Player  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402
from version_6.src.store import parallel  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
_BOTS = None


#: the variants a run can measure, each against `Solved`: the whole re-solve as first built, and its
#: two parts alone -- A the window re-solve on the model's posterior, B the tail on the deck belief
#: spelled out in full, since `Resolving`'s defaults are now the safe re-solve (`S`)
UNSAFE = dict(safe=False, posterior=False, tail_deck=True, leaf_belief=False)
VARIANTS = {'full': UNSAFE, 'A': {**UNSAFE, 'posterior': True, 'tail_deck': False},
            'B': {**UNSAFE, 'window': False},
            'C': {**UNSAFE, 'posterior': True, 'tail_deck': False, 'leaf_belief': True},
            'S': {}, 'S2': {'mix': 0.2}}


def _install(variants):
    global _BOTS
    got = fitted.load(str(RUNS / 'standard-removal-r16.npz'), S)
    layout = solver.Layout(S, window.PLIES)
    _BOTS = {name: Resolving(got, layout=layout, audit=True, **VARIANTS[name]) for name in variants}
    _BOTS['solved'] = Solved(got, layout=layout)


def _sample(pone, dealer, hands: int, seed: int, resolving) -> tuple:
    """`lattice.sampled`, with each chair reseeded every hand by the chair and the hand."""
    width = S.target + 1
    joint = np.zeros((width, width), dtype=np.int64)
    first = np.zeros((width, width), dtype=np.int64)
    people = {Player.FIRST: pone, Player.SECOND: dealer}
    board = driver.nil(S)
    deck.seed(seed)
    acted, spent = 0, 0.0
    for at in range(hands):
        pone.reseed(seed * 2_000_003 + 2 * at)
        dealer.reseed(seed * 2_000_003 + 2 * at + 1)
        before = resolving.resolved + resolving.tails
        began = time.perf_counter()
        _, hand = driver.play_hand(people, Player.SECOND, S, board)
        if resolving.resolved + resolving.tails > before:
            acted += 1
            spent += time.perf_counter() - began
        rungs, got_pone, got_dealer = hand.ladder()
        joint[got_pone, got_dealer] += 1
        if got_pone and got_dealer:
            reach = rungs[1:got_pone + 1]
            first[1:got_pone + 1, 1:got_dealer + 1] += (
                reach[:, None] < np.arange(1, got_dealer + 1)[None, :])
    return lattice.Outcomes(S, joint, first, hands), acted, spent


def _chunk(job):
    variant, seed, hands = job
    resolving, solved = _BOTS[variant], _BOTS['solved']
    r0, t0 = resolving.resolved, resolving.tails
    a0 = len(resolving.audit)
    began = time.perf_counter()
    as_pone, acted_a, spent_a = _sample(resolving, solved, hands, seed, resolving)
    as_dealer, acted_b, spent_b = _sample(solved, resolving, hands, seed, resolving)
    share = float(lattice.solved(as_pone, as_dealer)[0, 0].mean())
    print(f'  {variant} chunk {seed}: share {share:.5f}; re-solved {resolving.resolved - r0}, '
          f'deck tails '
          f'{resolving.tails - t0}, in {acted_a + acted_b} of {2 * hands} hands   '
          f'{time.perf_counter() - began:.0f}s', flush=True)
    return (variant, seed, share, as_pone, as_dealer, resolving.resolved - r0, resolving.tails - t0,
            acted_a + acted_b, spent_a + spent_b, time.perf_counter() - began,
            resolving.audit[a0:])


def elo(share: float) -> float:
    return -400 * math.log10(1.0 / share - 1.0)


def report(variant, done, hands_each):
    shares = np.array([one[2] for one in done])
    pooled_pone = sum((one[3] for one in done[1:]), done[0][3])
    pooled_dealer = sum((one[4] for one in done[1:]), done[0][4])
    share = float(lattice.solved(pooled_pone, pooled_dealer)[0, 0].mean())
    error = float(shares.std(ddof=1) / math.sqrt(len(shares))) if len(shares) > 1 else float('nan')
    resolved, tails = sum(one[5] for one in done), sum(one[6] for one in done)
    acted, spent = sum(one[7] for one in done), sum(one[8] for one in done)
    hands = 2 * len(done) * hands_each
    what = VARIANTS[variant] or 'the whole re-solve'
    print(f'\n{variant} ({what}): takes {share:.5f} +/- {error:.5f} at '
          f'nil-nil over both deals ({(share - 0.5) / error:+.2f} sigma), {elo(share):+.2f} '
          f'+/- {abs(elo(share + error) - elo(share)):.2f} rating points')
    print(f'  re-solved {resolved:,} window decisions and played {tails:,} tail decisions on the '
          f'deck belief, in {acted:,} of {hands:,} hands ({acted / hands:.1%}); '
          f'{spent / max(acted, 1):.2f}s a hand it acted on')
    audit = np.array([row for one in done for row in one[10]])
    if audit.size:
        print(f'  certificate over {len(audit):,} safe re-solves, the opponent holding best off '
              f'against each: head {np.median(audit[:, 0]):+.4f} median; solved plan median '
              f'{np.median(audit[:, 1]):+.4f}, 99th {np.quantile(audit[:, 1], 0.99):+.4f}, max '
              f'{audit[:, 1].max():+.4f}; head mixed in at {np.mean(audit[:, 3] > 0):.1%} of them, '
              f'mean chance {audit[:, 3].mean():.3f}; weighted mean excess median '
              f'{np.median(audit[:, 2]):+.4f}')

def main():
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('--variants', default='A,B', help=f'comma-separated, of {",".join(VARIANTS)}')
    ask.add_argument('--chunks', type=int, default=16, help='chunks a variant')
    ask.add_argument('--hands', type=int, default=3000, help='hands a seating a chunk')
    ask.add_argument('--workers', type=int, default=7)
    ask.add_argument('--seed', type=int, default=700_000)
    got = ask.parse_args()
    variants = got.variants.split(',')
    count = max(1, min(parallel.allowed(got.workers), got.chunks * len(variants)))
    began = time.perf_counter()
    print(f'{" and ".join(variants)} against Solved on the lattice: {got.chunks} chunks x '
          f'{got.hands:,} hands a seating each, on {count} workers', flush=True)
    #: the same seeds for every variant, so they are paired with each other as well as with Solved
    jobs = [(variant, got.seed + at, got.hands) for at in range(got.chunks) for variant in variants]
    with parallel.one_thread_each(), \
            mp.Pool(count, initializer=_install, initargs=(variants,)) as pool:
        done = pool.map(_chunk, jobs, chunksize=1)
    for variant in variants:
        report(variant, [one for one in done if one[0] == variant], got.hands)
    print(f'\n{(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
