"""
Run §4.3k's alternation and write each round, which is how a `STANDARD` model gets built (M14).

**It lives outside `src/` because it is a run and not a component.** What it adds to
`model/alternate.py` is the three things a long run needs and a library should not decide: where
the rounds are written, how many processes the sweep may use, and the two environment facts below.

**The thread cap is set before numpy is imported**, which is the only place it can be set for
this process. `store/parallel.one_thread_each` covers the workers, since a spawned child reads
its own environment at its own import; the parent's numpy is already loaded by then and nothing
can change its pool afterwards. §4.3k measures the cap worth 1.3x in one process and 4.8x across
fourteen, so this line is not a detail.

**And the main guard is load-bearing.** A worker is spawned and re-imports the main module; for a
script that means running it again, reaching a pool of its own, and dying -- after which the
parent replaces it and the replacement dies the same way. The run does not fail, it churns.

**`--from` continues a run rather than repeating it**, which is what makes a long run survive
being stopped: a round's artifact holds the blended counts and the number of rounds behind them,
which is everything the blend needs. What it does not hold is the deal sample, only how many deals
it was -- so `--deals` and `--seed` have to be given again and exactly, and the check here can
catch a changed count and not a changed seed.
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

from version_6.src.model import alternate, fitted, sweeping  # noqa: E402
from version_6.src.rules.cards import deck_of  # noqa: E402
from version_6.src.rules.size import CRAMPED, MINI, NARROW, STANDARD, TINY  # noqa: E402

SIZES = {'standard': STANDARD, 'narrow': NARROW, 'cramped': CRAMPED, 'mini': MINI, 'tiny': TINY}


def sampled(size, many: int, seed: int) -> list:
    """
    A fixed sample of deals, drawn without materialising every one of them.

    `STANDARD` deals 20,358,520 six-card hands, so the sample is drawn by rejection rather than
    by indexing an enumeration. The seed is what makes a resumed run the same run: §4.3k holds
    the sample fixed across rounds so that what moves between them is the policy.
    """
    if many <= 0:
        return None
    every = deck_of(size)
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < many:
        hand = tuple(sorted(rng.choice(every, size.dealt, replace=False).tolist()))
        if hand not in seen:
            seen.add(hand)
            out.append(hand)
    return out


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('--size', default='cramped', choices=sorted(SIZES))
    ask.add_argument('--rounds', type=int, default=8)
    ask.add_argument('--steps', type=int, default=60)
    ask.add_argument('--deals', type=int, default=sweeping.SAMPLE,
                     help='deals a seat a round, or 0 for every deal (reduced sizes only)')
    ask.add_argument('--workers', type=int, default=None)
    ask.add_argument('--removal', action='store_true',
                     help='solve the play as one deck deals it, each seat\'s belief conditioned on '
                          'the other\'s cards (DESIGN.md §4.6b); name the run apart with --tag')
    ask.add_argument('--seed', type=int, default=5)
    ask.add_argument('--into', default='runs', help='where each round is written')
    ask.add_argument('--tag', default='', help='goes in each round\'s name, so two runs of one '
                                               'size at different fidelities do not collide')
    ask.add_argument('--from', dest='start', default=None,
                     help='a round artifact to continue from; --rounds stays the round to finish '
                          'at, and --deals and --seed must match what made it')
    got = ask.parse_args()

    size = SIZES[got.size]
    into = pathlib.Path(got.into)
    into.mkdir(parents=True, exist_ok=True)
    hands = sampled(size, got.deals, got.seed)
    began = time.perf_counter()
    print(f'{got.size} at {got.rounds} rounds of {got.steps} steps, '
          f'{"every deal" if hands is None else f"{len(hands):,} deals a seat"}, '
          f'{got.workers or "every"} worker(s)'
          f'{", one deck" if got.removal else ""}', flush=True)

    resume = None
    if got.start is not None:
        was = fitted.load(got.start, size)
        drawn = 0 if hands is None else len(hands)
        if was.swept != drawn:
            raise SystemExit(f'  {got.start} swept {was.swept:,} deals a seat and this draws '
                             f'{drawn:,}: the sample is held fixed across rounds')
        resume = (was.counts, was.rounds)
        note = '' if was.steps == got.steps else f', solved at {was.steps} rather than {got.steps}'
        print(f'  continuing {was.name!r} after {was.rounds} round(s){note}', flush=True)

    def wrote(played: int, done, solve) -> None:
        name = f'{got.size}{got.tag}-r{played:02d}'
        path = fitted.save(fitted.of_round(name, size, done, solve, rounds=played,
                                           steps=got.steps,
                                           swept=0 if hands is None else len(hands)),
                           into / f'{name}.npz')
        print(f'  round {played}: value {done.value:+.4f}, moved {done.moved:.4f}, '
              f'settled {done.settled:.4f}, {time.perf_counter() - began:7.1f}s -> {path}',
              flush=True)

    alternate.alternate(size, rounds=got.rounds, steps=got.steps, hands=hands,
                        workers=got.workers, report=wrote, resume=resume,
                        removal=got.removal)
    print(f'done in {(time.perf_counter() - began) / 3600:.2f} h', flush=True)


if __name__ == '__main__':
    main()
