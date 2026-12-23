"""
Which boards a model's own play reaches, and how often (DESIGN.md §2.3, §7, M16).

**A band is worth its per-visit gain times how often a game goes there**, and version_6 carries
only the first factor. §2.3's `+0.13841` at `(120, 120)` is version_5's number, measured on
version_5's ladder against version_5's EV model, and version_6 has no band to measure its own. The
second factor needs no band: occupancy is a property of the policy that is playing, so it can be
read off self-play now and multiplied by a per-visit gain whenever one exists.

**Entry and visits are different numbers, and the decision wants entry.** A score never decreases,
so `{s_pone + s_dealer >= T}` is entered at most once and the gap read on first entry already
contains every band board downstream of it. Summing a per-visit gain over visits counts one game
twice (version_5 §16.3); that errs in the safe direction, but for a reason unrelated to the bound
it stands in for. Both are reported, because their ratio says how far inward a threshold has moved.

**Every quantity here is symmetric in the two scores**, so the pone/dealer order a record stores
its board in does not enter: a sum, a leader's remaining points, and the corner are each unchanged
by exchanging the seats.

**A second arm is run beside the model and it is not a baseline.** Occupancy is a function of how
fast points arrive, so "is this a property of the game or of the policy" is answered by playing two
policies of different strength and reading whether the curve moves. The cheap arm also buys the
corner, which is one game in several hundred and wants a sample the model cannot afford.
"""
import os

#: before numpy, and therefore before anything that imports it
os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402 -- the cap above has to precede every one of these
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

#: run as a script, this file's own directory is what is importable and the repo root is not
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.simple import Greedy, Uniform  # noqa: E402
from version_6.src.bot.solved import Solved  # noqa: E402
from version_6.src.ladder import pairs  # noqa: E402
from version_6.src.model import fitted, solver, window  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402
from version_6.src.store import parallel  # noqa: E402

WORKERS = 4

#: the rungs that are not artifacts
FIXED = {'uniform': Uniform, 'greedy': Greedy}

#: thresholds on `s_pone + s_dealer`, which is how version_5 §8.1's induction order names a band:
#: 240 is the corner alone, 239 and 231 are the two version_5 §16.3 costed, and the rest walk
#: inward far enough to pass the point where a band is entered about once a game
BANDS = (240, 239, 231, 220, 210, 200, 190, 180, 160, 140, 120, 100)

#: version_5 §2.2 sizes the endgame as this many points before somebody wins, and reports its
#: occupancy as a share of hand boundaries rather than of games
REMAINING = 12

_RUNNING = None


def _install(paths: dict) -> None:
    """
    Each arm as **two** bots, mounted once a worker.

    Self-play through one object would hand both chairs one stream, and `pairs.play_pair` would
    then play the same game twice: it reseeds by chair, so one object ends both arms in the same
    state and on the same deck. Two instances over one loaded artifact share its arrays, so the
    second chair costs a wrapper.
    """
    global _RUNNING
    layout = solver.Layout(STANDARD, window.PLIES)
    held = {name: (make(), make()) for name, make in FIXED.items()}
    for name, path in paths.items():
        got = fitted.load(path, STANDARD)
        if got.name != name:
            raise ValueError(f'{path} calls itself {got.name!r} and is fielded as {name!r}')
        held[name] = (Solved(got, layout=layout, name=name),
                      Solved(got, layout=layout, name=name))
    _RUNNING = held


def _played(job) -> tuple:
    """
    One shard of self-play, as `(name, boards, lengths)`: the board at every hand boundary.

    The boards are kept and nothing is reduced here, because entry, visits, the endgame share and
    the corner are four readings of one sample and a shard that returned counts would have had to
    choose the thresholds before the run.
    """
    name, seed, many = job
    first, second = _RUNNING[name]
    boards, lengths = [], []
    for at in range(many):
        for record in pairs.play_pair(first, second, STANDARD, seed + at):
            boards.extend(tuple(one.board) for one in record.hands)
            lengths.append(record.length)
        if (at + 1) % max(1, many // 10) == 0:
            print(f'    shard {seed:>9}: {at + 1:,}/{many:,} pairs, {name}', flush=True)
    return (name, np.array(boards, dtype=np.int64).reshape(-1, 2),
            np.array(lengths, dtype=np.int64))


def _split(many: int, parts: int) -> list:
    """Where to cut `many` units into `parts`, in order, as evenly as they go."""
    edges = [(many * at) // parts for at in range(parts + 1)]
    return [(edges[at], edges[at + 1]) for at in range(parts)]


def _reading(boards, lengths, size=STANDARD) -> dict:
    """
    Every figure this tool reports, from the boards alone.

    `at` cuts the flat board array back into games, which is `ladder/pairs.py`'s packing and is
    here for its reason: games differ in how many hands they took.
    """
    at = np.concatenate(([0], np.cumsum(lengths)))
    sums = boards.sum(axis=1)
    #: a score never decreases, so a game's largest boundary sum is its last one and a band is
    #: entered exactly when that maximum reaches the threshold
    last = np.maximum.reduceat(sums, at[:-1]) if len(sums) else np.zeros(0)
    corner = size.target - 1
    out = {
        'games': int(len(lengths)),
        'boundaries': int(len(sums)),
        'hands_a_game': float(np.mean(lengths)) if len(lengths) else float('nan'),
        'endgame_share': float(np.mean(size.target - boards.max(axis=1) <= REMAINING))
        if len(sums) else float('nan'),
        'corner_games': int(np.count_nonzero(
            (boards[:, 0] == corner) & (boards[:, 1] == corner))),
    }
    for band in BANDS:
        out[f'entry-{band}'] = float(np.mean(last >= band)) if len(last) else float('nan')
        out[f'visits-{band}'] = (float(np.count_nonzero(sums >= band) / len(lengths))
                                 if len(lengths) else float('nan'))
    return out


def _elo(share: float) -> float:
    """A whole-game win-rate gain as rating points, read at even where the derivative is flat."""
    return share / (np.log(10.0) / 1600.0)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('arms', nargs='+', help='round artifacts, or uniform/greedy')
    ask.add_argument('--pairs', type=int, default=2_000, help='pairs an arm, so two games each')
    ask.add_argument('--cheap', type=int, default=0,
                     help='pairs for uniform/greedy arms instead, where a corner needs a sample')
    ask.add_argument('--gain', type=float, default=0.13841,
                     help='per-visit win rate a band is worth, for the bound (version_5 §9.6)')
    ask.add_argument('--workers', type=int, default=WORKERS)
    ask.add_argument('--seed', type=int, default=0)
    ask.add_argument('--into', default=None, help='where the boards are written')
    got = ask.parse_args()

    paths, named = {}, []
    for one in got.arms:
        if one in FIXED:
            named.append(one)
            continue
        paths[pathlib.Path(one).stem] = str(one)
        named.append(pathlib.Path(one).stem)

    count = max(parallel.allowed(got.workers), 1)
    began = time.perf_counter()
    jobs = []
    for arm in named:
        many = got.cheap if arm in FIXED and got.cheap > 0 else got.pairs
        print(f'{arm}: {many:,} pairs of self-play on {count} worker(s), seed {got.seed}',
              flush=True)
        jobs += [(arm, got.seed + lo, hi - lo) for lo, hi in _split(many, count) if hi > lo]

    with parallel.one_thread_each(), mp.Pool(count, initializer=_install,
                                             initargs=(paths,)) as pool:
        done = pool.map(_played, jobs, chunksize=1)

    merged = {}
    for arm, boards, lengths in done:
        held = merged.setdefault(arm, ([], []))
        held[0].append(boards)
        held[1].append(lengths)
    read = {arm: _reading(np.concatenate(boards), np.concatenate(lengths))
            for arm, (boards, lengths) in merged.items()}

    for arm in named:
        one = read[arm]
        print(f'\n{arm}: {one["games"]:,} games, {one["boundaries"]:,} hand boundaries, '
              f'{one["hands_a_game"]:.2f} hands a game')
        print(f'  endgame share  {one["endgame_share"]:.2%} of hand boundaries are within '
              f'{REMAINING} points of a win (version_5 §2.2 reads 10.5%)')
        hit = one['corner_games']
        print(f'  corner         {hit:,} games through (120, 120), '
              + (f'one in {one["games"] / hit:,.0f}' if hit else 'none seen'))
        print(f'  {"band":>6} {"entry":>9} {"visits":>9} {"bound":>9}')
        for band in BANDS:
            entry = one[f'entry-{band}']
            print(f'  {band:>6} {entry:>8.3%} {one[f"visits-{band}"]:>9.3f} '
                  f'{_elo(entry * got.gain):>8.2f}')

    print(f'\nbound is entry x {got.gain:.5f} win rate, as rating points: what a band at that '
          f'threshold\ncould buy if every board in it were worth the corner, which none are',
          flush=True)
    print(f'\n{(time.perf_counter() - began) / 60:.1f} min', flush=True)

    if got.into is not None:
        np.savez_compressed(got.into, arms=np.array(named, dtype='<U64'),
                            bands=np.array(BANDS, dtype=np.int64),
                            **{f'boards-{arm}': np.concatenate(merged[arm][0]) for arm in named},
                            **{f'lengths-{arm}': np.concatenate(merged[arm][1]) for arm in named})
        print(f'boards -> {got.into}', flush=True)


if __name__ == '__main__':
    main()
