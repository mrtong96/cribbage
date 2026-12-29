"""
cribbage_io's bot against this package's, paired games (cribbage_io SCOPE.md §7): the end-to-end
check that the port plays as the model does.

    python version_6/tools/duel_io.py --pairs 2000

The site's bot runs in Node (`cribbage_io/bench/bridge.ts`), one process a worker, and answers
`choose` over a pipe; its opponent is `Solved` on the same artifact. Both are seeded per chair by
`ladder/pairs.py`, so the pairing that cancels the deal is the one every duel here uses. Every unit
of the port already matches this package (its parity suite); this is what catches anything those
units do not cover. Even within error is the pass.

**The control is the port against itself**, which must score exactly 0.5: the two arms are one
game with the labels exchanged, so anything else is the bridge or the seating.
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.solved import Solved  # noqa: E402
from version_6.src.ladder import pairs  # noqa: E402
from version_6.src.model import fitted, solver, window  # noqa: E402
from version_6.src.rules.seats import slot_of  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402
from version_6.src.store import parallel  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parents[1] / 'runs'
MODEL = RUNS / 'standard-removal-r16.npz'
SITE = pathlib.Path.home() / 'src' / 'cribbage_io'
#: bounded by memory: a layout and a model a worker, and a Node process beside each
WORKERS = 6


class Remote:
    """cribbage_io's bot, answering `choose` from a Node process over a pipe."""

    def __init__(self, name: str = 'cribbage_io'):
        self.name = name
        bridge = str(SITE / 'bench' / 'dist' / 'bridge.js')
        self.process = subprocess.Popen(['node', bridge, str(SITE)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, bufsize=1)
        ready = json.loads(self.process.stdout.readline())
        if ready.get('ready') != MODEL.stem:
            raise SystemExit(f'the site serves {ready} and this duel reads {MODEL.stem}')

    def _ask(self, request: dict) -> dict:
        self.process.stdin.write(json.dumps(request) + '\n')
        got = json.loads(self.process.stdout.readline())
        if 'error' in got:
            raise RuntimeError(f'the site\'s bot failed on {request}: {got["error"]}')
        return got

    def reseed(self, value: int) -> None:
        self._ask({'op': 'reseed', 'seed': int(value) & 0xFFFFFFFF})

    def choose(self, state):
        seat = slot_of(state.seat)
        if state.starter is None:
            return tuple(self._ask({'op': 'throw', 'hand': [int(c) for c in state.held],
                                    'seat': seat})['throw'])
        view = {'seat': seat, 'kept': [int(c) for c in state.kept],
                'held': [int(c) for c in state.held], 'thrown': [int(c) for c in state.thrown],
                'starter': int(state.starter), 'laid': [int(r) for r in state.laid],
                'gone': [int(c) for c in state.gone], 'total': int(state.total),
                'opponentCards': int(state.opponent_cards),
                'floors': [int(f) for f in state.floors], 'scores': [int(s) for s in state.scores],
                'public': [[int(a), int(b), int(c)] for a, b, c in state.public]}
        return int(self._ask({'op': 'lay', 'view': view})['card'])


_SEATS = None


def _install() -> None:
    global _SEATS
    layout = solver.Layout(STANDARD, window.PLIES)
    _SEATS = {'site': Remote(), 'version_6': Solved(fitted.load(str(MODEL), STANDARD), layout=layout)}


def _fought(job) -> list:
    first, second, seed, many = job

    def along(at, whole, score):
        print(f'    shard {seed:>8}: {at:,}/{whole:,} pairs, {first} at {score:.4f}', flush=True)

    if first == second:
        mirror = Remote('cribbage_io (2)')
        try:
            got = pairs.observe(_SEATS[first], mirror, STANDARD, pairs=many, seed=seed, report=along)
        finally:
            mirror.process.kill()
    else:
        got = pairs.observe(_SEATS[first], _SEATS[second], STANDARD, pairs=many, seed=seed,
                            report=along)
    return [first, second, list(got.scores)]


def _split(many: int, parts: int) -> list:
    edges = [(many * at) // parts for at in range(parts + 1)]
    return [(edges[at], edges[at + 1]) for at in range(parts) if edges[at + 1] > edges[at]]


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('--pairs', type=int, default=2_000)
    ask.add_argument('--control', type=int, default=100)
    ask.add_argument('--workers', type=int, default=WORKERS)
    ask.add_argument('--seed', type=int, default=500_000)
    got = ask.parse_args()
    count = max(min(parallel.allowed(got.workers), got.pairs), 1)
    began = time.perf_counter()
    print(f'cribbage_io against version_6 ({MODEL.stem}): {got.pairs:,} pairs on {count} '
          f'worker(s), seed {got.seed}', flush=True)
    jobs = [('site', 'version_6', got.seed + lo, hi - lo) for lo, hi in _split(got.pairs, count)]
    jobs += [('site', 'site', got.seed + got.pairs + lo, hi - lo)
             for lo, hi in _split(got.control, count)]
    with parallel.one_thread_each(), mp.Pool(count, initializer=_install) as pool:
        done = pool.map(_fought, jobs, chunksize=1)
    duel = [s for first, second, scores in done if second == 'version_6' for s in scores]
    same = [s for first, second, scores in done if second == 'site' for s in scores]
    score = float(np.mean(duel))
    error = float(np.std(duel, ddof=1) / math.sqrt(len(duel)))
    won, lost = sum(s > 0.5 for s in duel), sum(s < 0.5 for s in duel)
    away = f'{(score - 0.5) / error:+.2f} sigma from even' if error > 0 else 'no decisive pairs'
    print(f'\ncribbage_io scores {score:.4f} +/- {error:.4f} over {len(duel):,} pairs ({away})')
    print(f'  record   {won:,}-{lost:,} in decisive pairs, {len(duel) - won - lost:,} split')
    print(f'  implied  {-400 * math.log10(1.0 / max(score, 1e-9) - 1.0):+.2f} Elo')
    if same:
        print(f'control  cribbage_io against itself scores {float(np.mean(same)):.4f} over '
              f'{len(same):,} pairs, and must be exactly 0.5000')
    print(f'\n{(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
