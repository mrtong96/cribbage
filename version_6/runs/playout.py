"""
One six-card hand, two keeps, played out to the end of the hand under one model (DESIGN.md §4.6b).

Checks a model's priced split against what its own play delivers. The hero's six are fixed; each
deal draws the dealer's six and the starter, the dealer throws by the model, and both keeps are
played from that same deal with the same random stream -- common random numbers, so the per-deal
difference carries none of the deal's luck. Both seats are the model throughout, so this measures
the keeps **against that model's play**, which is the claim its pricing makes, and nothing wider.

Usage: playout.py MODEL.npz [MODEL.npz ...] --deals N --workers K
"""
import os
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
from version_6.src.model import fitted, solver, window  # noqa: E402
from version_6.src.rules import cards as C  # noqa: E402
from version_6.src.rules.hand import Deal, Hand  # noqa: E402
from version_6.src.rules.seats import Seat  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402
from version_6.src.state.solver import SolverState  # noqa: E402

SIX = C.hand('2C 3D 4H 5S 6C 7D', S)
KEEPS = {'3456 (throw 2-7)': C.hand('2C 7D', S), '2456 (throw 3-7)': C.hand('3D 7D', S)}
_BOT = None


def _install(path):
    global _BOT
    got = fitted.load(path, S)
    _BOT = Solved(got, layout=solver.Layout(S, window.PLIES), name=got.name)


def _one(seed):
    """Per keep: (pegging differential, pone show, dealer show, crib) for one deal."""
    rng = np.random.default_rng(seed)
    rest = [c for c in range(S.deck) if c not in SIX]
    picked = rng.choice(len(rest), S.dealt + 1, replace=False)
    dealer, starter = tuple(rest[i] for i in picked[:-1]), int(rest[picked[-1]])
    _BOT.reseed(seed)
    before = SolverState.at_discard(S, SIX, dealer)
    theirs = tuple(int(c) for c in _BOT.choose(before.project(Seat.DEALER)))
    out = []
    for throw in KEEPS.values():
        hand = Hand(Deal(SIX, dealer), S)
        hand.discard(Seat.PONE, throw)
        hand.discard(Seat.DEALER, theirs)
        hand.turn_starter(starter)
        kept = (hand.kept(Seat.PONE), hand.kept(Seat.DEALER))
        _BOT.reseed(seed * 7 + 1)
        while not hand.play.spent:
            seen = SolverState.of(hand.play, kept, (tuple(throw), theirs), starter, (0, 0))
            hand.lay(int(_BOT.choose(seen.project(hand.play.turn))))
        peg = sum(p if s is Seat.PONE else -p for s, p, _ in hand.pegs)
        out.append((peg, *hand.shows()))
    return out


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument('models', nargs='+')
    ask.add_argument('--deals', type=int, default=10_000)
    ask.add_argument('--workers', type=int, default=3)
    got = ask.parse_args()
    names = list(KEEPS)
    for path in got.models:
        began = time.perf_counter()
        with mp.Pool(got.workers, initializer=_install, initargs=(path,)) as pool:
            rows = np.array(pool.map(_one, range(got.deals), chunksize=50), dtype=np.float64)
        # rows: deal x keep x (peg, pone show, dealer show, crib); pone's net = peg+pone-dealer-crib
        net = rows[:, :, 0] + rows[:, :, 1] - rows[:, :, 2] - rows[:, :, 3]
        print(f'\n{path.split("/")[-1]}: {got.deals:,} deals, '
              f'{time.perf_counter() - began:.0f}s (pone net = pegging diff + own show '
              f'- dealer show - crib)')
        for k, name in enumerate(names):
            m = rows[:, k].mean(0)
            print(f'  keep {name}: pegging {m[0]:+.3f}  own show {m[1]:.3f}  dealer show '
                  f'{m[2]:.3f}  crib {m[3]:.3f}  net {net[:, k].mean():+.3f}')
        for j, label in enumerate(('pegging', 'own show', 'dealer show', 'crib')):
            d = rows[:, 0, j] - rows[:, 1, j]
            print(f'  3456 minus 2456, {label:>11}: {d.mean():+.3f} +/- '
                  f'{d.std(ddof=1) / np.sqrt(len(d)):.3f}')
        d = net[:, 0] - net[:, 1]
        print(f'  3456 minus 2456, {"net":>11}: {d.mean():+.3f} +/- '
              f'{d.std(ddof=1) / np.sqrt(len(d)):.3f}', flush=True)


if __name__ == '__main__':
    main()
