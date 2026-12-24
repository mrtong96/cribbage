"""
Two questions about the pegging model, answered on its own self-play (DESIGN.md §4.6b).

1. **What is the cut worth to the window?** The head's mixture is keyed by the public history,
   the count, the seat and the held ranks, and not by the starter. At each window decision with a
   real choice, every legal card is priced by `trainer/rollout.values` (the review's paired,
   Bayes-weighted rollouts, both seats then playing the model). Two one-step deviations from the
   head are chosen on one set of worlds and scored on an independent one, so the max over noisy
   prices does not inflate either:

   * `aware`, the best card priced at the real starter;
   * `blind`, the best card priced over starters drawn from what the hero cannot see -- what a
     player who ignores the cut but prices perfectly would lay.

   `aware - blind` is the cut's worth for one decision; `blind - head` is what is left inside the
   abstraction at that decision. Both are lower bounds on a re-solve, which deviates everywhere.

2. **What is the tail leaving?** Past the window (`TAIL` cards left) the model prices lays off
   `belief.deck`, the unseen cards with no posterior. The same machinery prices each card under
   the posterior, and `best - tail` scored the same way is the tail's one-step loss.

**And scored a second time against the opponent's real cards.** Both choices above are picked
and scored inside the review's belief, so a belief that was wrong would make a gain that exists
only in it. Self-play knows the hidden hand, so every card is also played out against it,
`--truth` continuations each: one world, but the right one, and unbiased in the real game.

Everything is in points to the seat laying, at nil-nil, the EV model's unit. Per hand figures are
sums over the decisions of the sampled hands divided by the hands, so they read in §4.3k's 101
Elo a point.
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.bot.serving import Mixture  # noqa: E402
from version_6.src.bot.solved import Solved  # noqa: E402
from version_6.src.game import driver  # noqa: E402
from version_6.src.game.view import Player  # noqa: E402
from version_6.src.model import fitted  # noqa: E402
from version_6.src.rules.cards import ranks_in  # noqa: E402
from version_6.src.rules.seats import Seat, slot_of  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402
from version_6.src.trainer import rollout  # noqa: E402

MODEL = 'version_6/runs/standard-removal-r16.npz'
#: 101 Elo a point a hand (§4.3k)
ELO = 101.0

_rung = None


class Recorder(Solved):
    """The model, keeping every decision it was asked that had two ranks to choose between."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.asked = []

    def choose(self, state):
        if state.starter is not None:
            legal = state.legal()
            if len(set(ranks_in(tuple(legal), state.size))) > 1:
                self.asked.append(state)
        return super().choose(state)


def _load():
    global _rung
    if _rung is None:
        _rung = Solved(fitted.load(MODEL, STANDARD), name='r16')
    return _rung


def _best(sampled: dict) -> int:
    return max(sampled, key=lambda card: float(np.mean(sampled[card])))


def _blind(state, rung, worlds: int, cuts: int, seed: int) -> dict:
    """Each legal card's mean over `cuts` starters drawn from what the hero cannot see."""
    pool = tuple(state.unseen()) + (state.starter,)
    rng = np.random.default_rng(seed)
    total = {}
    for at, cut in enumerate(rng.choice(len(pool), cuts, replace=False)):
        moved = dataclasses.replace(state, starter=int(pool[int(cut)]))
        try:
            got = rollout.values(moved, rung, max(1, worlds // cuts), seed * 7919 + at)
        except rollout.Inconsistent:
            continue
        for card, outcome in got.items():
            total.setdefault(card, []).append(float(np.mean(outcome)))
    return {card: np.array(means) for card, means in total.items()}


def _truth(state, record, base, reps: int, seed: int) -> dict:
    """Each legal card played out against the opponent's real cards, `reps` continuations."""
    theirs = slot_of(state.seat.other)
    six = record.pone if state.seat.other is Seat.PONE else record.dealer
    thrown = tuple(int(c) for c in record.thrown[theirs])
    held = tuple(int(c) for c in six if c not in thrown and c not in state.gone)
    runner = Solved(base.got, layout=base.head.layout, name=base.name)
    out = {}
    for card in state.legal():
        got = np.empty(reps)
        for at in range(reps):
            runner.reseed(seed * 1_000_003 + at)
            points, _ = rollout.play_out(state, card, held, thrown, runner)
            got[at] = points if state.seat is Seat.PONE else -points
        out[int(card)] = float(got.mean())
    return out


def _hand(job) -> list:
    """Play one self-play hand and price every decision in it."""
    index, worlds, cuts, reps, seed = job
    base = _load()
    seats = {who: Recorder(base.got, layout=base.head.layout, name=f'r16-{who}',
                           seed=seed * 2 + n) for n, who in enumerate((Player.FIRST,
                                                                        Player.SECOND))}
    record, _ = driver.play_hand(seats, Player.FIRST if index % 2 else Player.SECOND, STANDARD,
                                 driver.nil(STANDARD), seed=seed)
    rows = []
    for state in sum((one.asked for one in seats.values()), []):
        published = base.lays(state)
        served = base.serve(published, state)
        window = isinstance(published, Mixture)
        key = seed * 1009 + len(rows)
        try:
            pick = rollout.values(state, base, worlds, key)
            score = rollout.values(state, base, worlds, key ^ 0x5DEECE66D)
        except rollout.Inconsistent:
            rows.append((index, window, None))
            continue
        means = {card: float(np.mean(got)) for card, got in score.items()}
        real = _truth(state, record, base, reps, key ^ 0x9E3779B9)
        chosen = [_best(pick), None]
        if window and cuts:
            priced = _blind(state, base, worlds, cuts, key ^ 0x2545F491)
            if priced:
                chosen[1] = _best(priced)
        got = []
        for table in (means, real):
            model = sum(float(w) * table[int(card)] for card, w in served.items())
            got += [model, table[chosen[0]],
                    table[chosen[1]] if chosen[1] is not None else float('nan')]
        rows.append((index, window, tuple(got) + (len(state.gone),
                                                  int(ranks_in((state.starter,), STANDARD)[0]))))
    return index, rows


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('--hands', type=int, default=1000)
    ask.add_argument('--worlds', type=int, default=200)
    ask.add_argument('--cuts', type=int, default=20)
    ask.add_argument('--truth', type=int, default=16,
                     help='continuations a card against the opponent\'s real hand')
    ask.add_argument('--workers', type=int, default=6)
    ask.add_argument('--into', default='version_6/runs/cut-tail-rows.npz')
    ask.add_argument('--seed', type=int, default=1)
    got = ask.parse_args()

    jobs = [(at, got.worlds, got.cuts, got.truth, got.seed * 1_000_000 + at)
            for at in range(got.hands)]
    began, rows, finished = time.perf_counter(), [], []
    with mp.get_context('spawn').Pool(got.workers) as pool:
        for done, (index, one) in enumerate(pool.imap_unordered(_hand, jobs, chunksize=1), 1):
            rows.extend(one)
            finished.append(index)
            if done % max(1, got.hands // 20) == 0 or done == got.hands:
                print(f'  {done:,} hands, {len(rows):,} decisions, '
                      f'{(time.perf_counter() - began) / 60:.1f} min', flush=True)
                report(rows, finished)
                save(rows, finished, got.into)


#: a row's numbers: belief-scored then truth-scored, each (head, aware, blind); ply; cut rank
COLUMNS = ('head_b', 'aware_b', 'blind_b', 'head_t', 'aware_t', 'blind_t', 'ply', 'cut')


def save(rows, finished, into: str) -> None:
    kept = [(index, window) + got for index, window, got in rows if got is not None]
    declined = sum(1 for *_, got in rows if got is None)
    np.savez(into, hands=np.array(sorted(finished)), declined=declined,
             rows=np.array(kept, dtype=float).reshape(-1, 2 + len(COLUMNS)),
             columns=np.array(('hand', 'window') + COLUMNS))


def report(rows, finished) -> None:
    """Per-hand sums with errors from the spread of hand totals, in both scorings."""
    failed = sum(1 for *_, got in rows if got is None)
    lines = (('window: best at the real cut over the head', True, 1, 0),
             ('window: best over cuts over the head', True, 2, 0),
             ('window: the cut itself (aware - blind)', True, 1, 2),
             ('tail: best under the posterior over it', False, 1, 0))
    windows = sum(1 for _, w, g in rows if w and g is not None)
    tails = sum(1 for _, w, g in rows if not w and g is not None)
    print(f'    {windows:,} window and {tails:,} tail decisions priced, {failed} declined')
    for offset, unit in ((0, 'belief'), (3, 'truth')):
        for name, window, a, b in lines:
            at = {index: n for n, index in enumerate(finished)}
            hands = len(finished)
            totals = np.zeros(hands)
            for index, w, got in rows:
                if got is None or w != window:
                    continue
                diff = got[offset + a] - got[offset + b]
                if diff == diff:
                    totals[at[index]] += diff
            mean = totals.mean()
            error = totals.std(ddof=1) / np.sqrt(hands) if hands > 1 else float('nan')
            print(f'    {unit:<6} {name:<44} {mean:+.4f} +/- {error:.4f} a hand  '
                  f'({mean * ELO:+.2f} +/- {error * ELO:.2f} Elo)', flush=True)


if __name__ == '__main__':
    main()
