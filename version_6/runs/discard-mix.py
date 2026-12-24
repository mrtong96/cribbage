"""
The discard's training mixture, priced by the model it trained (DESIGN.md §4.3k, §4.6b).

A saved model's discard counts are the `1/t` running mean of every round's sweep, and each sweep
is an argmax. So for one hand the mixture the counts encode is **the share of rounds that chose
each throw** -- and whether a mixed hand mixes because two throws are close, or because early
rounds guessed badly and the mean has not yet washed them out, is invisible in the counts, which
are tallied by rank class over the sample.

This reconstructs it hand by hand. Round `N`'s choice is `discard.choose` under round `N`'s pair
values against the opponent tables saved after round `N - 1` -- the same call the sweep made --
with round one's against the show-only seed sweep the loop opens from. Each hand's sixteen choices
are then priced under the **served** round-16 model (its pairs against its own tables, which is
what `Solved.throws` reads), and the gap is what playing the mixture costs against playing the
served best:

    gap(hand) = max_k v_k - sum_k p_k v_k,   v seat-oriented, p the share of rounds choosing k

**Classified by the rounds that made the gap.** A mixed hand is *stale* where the last `--late`
rounds all chose the served best, so every other throw in its mixture is an early round's; and
*live* where the late rounds still disagree, which is either two throws the model prices close or
an alternation that has not settled. The counterfactual mixtures beside it -- the last eight
rounds, the last four, round sixteen alone -- price what a different schedule would serve, at the
same model; whether it would *reach* a different model is a second question this cannot answer.

The hands are the first `--hands` of the training sample (`tools/fit.py --seed 5`), and the check
is the per-round keep distribution: `N c_N - (N - 1) c_(N-1)` from the files against this sample's.

**Every `--block` hands the whole report is printed again, cumulative**, so an estimate is readable
long before the end. Seventeen pricings a hand -- sixteen rounds and the served model -- are held
by seventeen workers, one each, because a pricing is 136 MB of pairs and tables and every worker
holding all of them would be 28 GB.
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402
import itertools  # noqa: E402
import multiprocessing as mp  # noqa: E402
import queue  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.jit import indexing  # noqa: E402
from version_6.src.model import discard, fitted, sweeping  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402
from version_6.src.store import parallel  # noqa: E402
from version_6.tools.fit import sampled  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parent
TAG = 'standard-removal-r{:02d}.npz'
ROUNDS = 16
SAMPLE, SEED = 200_000, 5
SEATS = {PONE: 'pone', DEALER: 'dealer'}

_began = time.perf_counter()


def say(line: str) -> None:
    print(f'{line}   {time.perf_counter() - _began:.0f}s', flush=True)


def _worker(config, jobs, done) -> None:
    """One pricing, held for the run: `(at, hands)` in, `(at, [hand, seat, throw])` out."""
    index, pairs, axes, tables = config
    room = discard.counting_room(STANDARD)
    while True:
        job = jobs.get()
        if job is None:
            return
        at, hands = job
        out = np.zeros((len(hands), 2, 15), dtype=np.float64)
        for row, hand in enumerate(hands):
            for seat in (PONE, DEALER):
                got = discard.split_values(STANDARD, hand, seat, pairs, axes, room=room,
                                           tables=tables[1 - seat])
                by_throw = {tuple(sorted(throw)): value for (_, throw), value in got.items()}
                out[row, seat] = [by_throw[throw] for throw in itertools.combinations(hand, 2)]
        done.put((index, at, out))


def _keep_classes(hands) -> np.ndarray:
    """`[hand, throw]`: the `PEGGING` class of the four kept when that throw goes."""
    out = np.zeros((len(hands), 15), dtype=np.int64)
    for at, hand in enumerate(hands):
        for k, throw in enumerate(itertools.combinations(hand, 2)):
            keep = tuple(card for card in hand if card not in throw)
            out[at, k] = indexing.index_of(STANDARD, indexing.PEGGING, keep)
    return out


def _configs(every, workers):
    """
    The seventeen pricings: round `N`'s pairs against the tables saved after `N - 1` (round one's
    against the seed sweep), then the served model's own. Also each round's own keep distribution.
    """
    seeded = sweeping.swept(STANDARD, sweeping.Keeper(STANDARD, PONE), every, workers)
    before = {seat: seeded.tables() for seat in (PONE, DEALER)}
    say('seed sweep done: round one\'s opponent tables')
    configs, fresh, last = [], [], None
    for rnd in range(1, ROUNDS + 1):
        model = fitted.load(str(RUNS / TAG.format(rnd)), STANDARD)
        configs.append((rnd - 1, model.pairs, model.axes, before))
        #: the round's own sweep, out of the running mean the file holds
        fresh.append({seat: model.counts[seat].keeps * rnd
                      - (0 if last is None else last[seat] * (rnd - 1)) for seat in (PONE, DEALER)})
        last = {seat: model.counts[seat].keeps for seat in (PONE, DEALER)}
        before = model.tables
        if rnd == ROUNDS:
            configs.append((ROUNDS, model.pairs, model.axes, model.tables))
        del model
    return configs, fresh


def report(values, classes, fresh, late, close) -> dict:
    """Everything printed, from however many hands are priced so far."""
    n = values.shape[1]
    choice = values[:ROUNDS].argmax(axis=3)               # [round, hand, seat]
    served = values[ROUNDS]                                # [hand, seat, throw]
    best = served.max(axis=2)
    rows = np.arange(n)
    print('  check, this sample\'s keeps a round against the file\'s own sweep (total variation, '
          'and a draw of as many from the file\'s distribution): '
          + ', '.join('r{} {} {:.3f} vs {:.3f}'.format(rnd, SEATS[seat],
                                                       *_apart(classes, choice, fresh, rnd, seat))
                      for rnd in (1, 16) for seat in (PONE, DEALER)), flush=True)
    out = {}
    for seat in (PONE, DEALER):
        picks = choice[:, :, seat].T                       # [hand, round]
        v = served[:, seat, :]
        share = np.zeros((n, 15))
        for rnd in range(ROUNDS):
            share[rows, picks[:, rnd]] += 1.0 / ROUNDS
        gap = best[:, seat] - (share * v).sum(axis=1)
        top = v.argmax(axis=1)
        mixed = share.max(axis=1) < 1.0 - 1e-9
        tail = picks[:, -late:]
        stale = mixed & (tail == top[:, None]).all(axis=1)
        live = mixed & ~stale
        near = live & ((best[:, seat][:, None] - v[rows[:, None], tail]).max(axis=1) <= close)
        r16 = best[:, seat] - v[rows, picks[:, -1]]
        changed = (picks[:, 1:] != picks[:, :-1]).mean(axis=0)
        last_off = np.where(picks != top[:, None], np.arange(1, ROUNDS + 1)[None, :], 0).max(1)

        def window(rounds):
            mix = np.zeros((n, 15))
            for rnd in rounds:
                mix[rows, picks[:, rnd - 1]] += 1.0 / len(rounds)
            return float((best[:, seat] - (mix * v).sum(axis=1)).mean())

        per_mixed = gap[mixed].mean() if mixed.any() else 0.0
        print(f'  {SEATS[seat]}: mixed {mixed.mean():.2%}; gap {gap.mean():.5f} '
              f'+/- {gap.std(ddof=1) / np.sqrt(n):.5f} a hand, {per_mixed:.4f} a mixed hand',
              flush=True)
        print(f'    stale (rounds {ROUNDS - late + 1}-{ROUNDS} all on the served best) '
              f'{stale.mean():.2%} of hands, {gap[stale].sum() / n:.5f} of the gap; '
              f'live {live.mean():.2%}, {gap[live].sum() / n:.5f}, of which every late pick '
              f'within {close}: {near.mean():.2%}, {gap[near].sum() / n:.5f}', flush=True)
        print(f'    round 16 alone off the served best on {(r16 > 1e-12).mean():.2%}, costing '
              f'{r16.mean():.5f}; mixing rounds 9-16 {window(range(9, 17)):.5f}, '
              f'13-16 {window(range(13, 17)):.5f}', flush=True)
        print('    changed from the round before, rounds 2-16: '
              + ' '.join(f'{x:.3f}' for x in changed), flush=True)
        print('    last round off the served best, share of hands at or before round '
              + ', '.join(f'{upto}: {((last_off > 0) & (last_off <= upto)).mean():.1%}'
                          for upto in (1, 2, 4, 8, 12, 15, 16)), flush=True)
        out[seat] = dict(gap=gap, mixed=mixed, stale=stale, live=live, near=near, picks=picks,
                         values=v, last_off=last_off)
    return out


def _apart(classes, choice, fresh, rnd, seat) -> tuple:
    """
    `(this sample's distance, a same-size draw's)`: with 1,820 keep classes a few thousand hands
    sit far from any distribution, so the reconstruction is right where the two match.
    """
    n = classes.shape[0]
    mine = np.bincount(classes[np.arange(n), choice[rnd - 1, :, seat]],
                       minlength=len(fresh[rnd - 1][seat]))
    theirs = np.clip(fresh[rnd - 1][seat], 0.0, None)
    theirs = theirs / theirs.sum()
    drawn = np.random.default_rng(rnd * 2 + seat).multinomial(n, theirs)
    return (0.5 * float(np.abs(mine / n - theirs).sum()),
            0.5 * float(np.abs(drawn / n - theirs).sum()))


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('--hands', type=int, default=12_000)
    ask.add_argument('--block', type=int, default=1_000, help='hands between cumulative reports')
    ask.add_argument('--chunk', type=int, default=50, help='hands a worker prices at a time')
    ask.add_argument('--late', type=int, default=4, help='rounds that must agree for "stale"')
    ask.add_argument('--close', type=float, default=0.05, help='points a hand that count as close')
    ask.add_argument('--into', default=str(RUNS / 'discard-mix.npz'))
    got = ask.parse_args()

    every = sampled(STANDARD, SAMPLE, SEED)
    hands = every[:got.hands]
    say(f'{len(every):,} training hands regenerated; pricing the first {len(hands):,} a seat, '
        f'reporting every {got.block:,}')
    configs, fresh = _configs(every, max(parallel.allowed(12), 1))
    classes = _keep_classes(hands)

    spawn = mp.get_context('spawn')
    done = spawn.Queue()
    feeds, procs = [], []
    with parallel.one_thread_each():
        for config in configs:
            jobs = spawn.Queue()
            proc = spawn.Process(target=_worker, args=(config, jobs, done), daemon=True)
            proc.start()
            feeds.append(jobs)
            procs.append(proc)
    del configs
    say(f'{len(procs)} pricing workers started')

    values = np.zeros((ROUNDS + 1, len(hands), 2, 15))
    out = {}
    try:
        for lo in range(0, len(hands), got.block):
            hi = min(lo + got.block, len(hands))
            pending = 0
            for start in range(lo, hi, got.chunk):
                piece = hands[start:min(start + got.chunk, hi)]
                for jobs in feeds:
                    jobs.put((start, piece))
                    pending += 1
            while pending:
                try:
                    index, start, priced = done.get(timeout=1800)
                except queue.Empty:
                    raise SystemExit('a pricing worker went silent for 30 minutes')
                values[index, start:start + len(priced)] = priced
                pending -= 1
            say(f'{hi:,} hands priced, cumulative:')
            out = report(values[:, :hi], classes[:hi], fresh, got.late, got.close)
            np.savez_compressed(got.into, hands=np.array(hands[:hi]), values=values[:, :hi],
                                classes=classes[:hi],
                                **{f'{SEATS[s]}_{k}': v for s, d in out.items()
                                   for k, v in d.items()})
    finally:
        for jobs in feeds:
            jobs.put(None)
        for proc in procs:
            proc.join(timeout=30)
    say(f'rows -> {got.into}')


if __name__ == '__main__':
    main()
