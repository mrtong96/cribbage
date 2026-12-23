"""
What §4.3e's and §4.3f's approximations cost against a **converged** policy (M14, §7).

§7 records the figures in those sections as provisional in a specific way: every one was taken
against §4.2's placeholder, "keep the four that count most", because the comparison needs both
estimates to read one policy and a real one did not exist. The three terms depend on it
differently -- the show's suit conditional is the only rung that reads suits, the crib's tables
are indexed by actual cards rather than by class, and the belief is derived from the same sweep --
so none is safe to assume transfers. M14 produces the policy and this is the re-measurement.

**Three arms, because two would confound the policy with the sweep.** The published figures used
the placeholder swept over 20,000 deals; a converged model's tables come from the 200,000 its
alternation swept, and §4.3e measures the show's error *falling with sweep size* and gone by 200k.
Comparing those two directly would report one change as the other. So the placeholder is run at
both sweeps and the converged model at its own, and the step between the first two is the sweep
while the step between the last two is the policy.

**`ladder/audit.py` does not discharge this and this does not replace it** (§4.3o). The audit asks
what a model was *paid* over played hands, end to end and with the game's own noise in it; this
asks what one term is worth against an exactly averaged starter and a sampled opponent six, which
resolves finer and localises better. They are independent and agreeing is worth more than either.

**The hero's seat is a real axis here and was not before.** A placeholder discards alike in both
chairs; a converged model does not, and every quantity on this page describes the *opponent* -- the
belief, the opponent's show, the crib's throw table. So an arm names the hero's seat, reads the
other seat's tables, and draws opponent sixes from the other seat's policy.

**Each hero hand carries its own stream**, so the measurement shards across workers and reproduces
from `(seed, hand index)` rather than from how many hands ran before it. That differs from
`tests/model/test_budget.py`, which draws one sequential stream and cannot be split; the arms here
are compared with each other and all of them share this convention.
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

from version_6.src.jit import show as kernel  # noqa: E402
from version_6.src.model import discard, fitted  # noqa: E402
from version_6.src.oracle import score  # noqa: E402
from version_6.src.rules.cards import deck_of  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD as S  # noqa: E402
from version_6.src.store import parallel  # noqa: E402

#: matched to `tests/model/test_budget.py`, so the arms are read on the scale the ceilings there
#: were set on. `SMALL` is the sweep the published figures used and `WIDE` the alternation's
SEED, HANDS, DRAWS, SMALL, WIDE = 11, 50, 1_500, 20_000, 200_000

POINTS = np.arange(discard.CRIB_SLOTS, dtype=np.float64)

_RUNNING = None


def _bare(tables):
    """The same tables with nothing thrown back into the starter pool: §4.3e before its repair."""
    return discard.PolicyTables(S, tables.cond, np.zeros_like(tables.tossed), tables.reps,
                                tables.pair, tables.kept, tables.keeps, tables.from_six)


def _sweeps(wide: int) -> tuple:
    """
    Which placeholder sweeps an arm set covers: the published one, and the model's where it
    differs.

    **A tuple and not two statements, because the names are built from the sweep sizes.** Running
    `--wide` at the published sweep once produced two arms called `placeholder-20k`, and a dict
    keyed by name silently kept one of them -- a run that reported three arms where four were
    asked for, with nothing to say which had gone.
    """
    return (SMALL,) if wide == SMALL else (SMALL, wide)


def _install(path: str, wide: int, draws: int) -> None:
    """Every arm's policy and tables, built once a worker. The placeholder sweeps are cheap."""
    global _RUNNING
    room = discard.counting_room(S)
    rng = np.random.default_rng(SEED)
    deck = list(deck_of(S))
    sample = [tuple(sorted(int(c) for c in rng.choice(deck, S.dealt, replace=False)))
              for _ in range(wide)]
    plain = discard.best_show_keeper(S, room)

    arms = {f'placeholder-{many // 1000}k':
            (plain, discard.sweep_tables(S, plain, room, sample[:many])) for many in _sweeps(wide)}
    got = fitted.load(path, S)
    for seat, name in ((PONE, 'pone'), (DEALER, 'dealer')):
        #: the hero sits in `seat`, so every quantity here describes the **other** chair: its
        #: policy draws the sixes and its tables are what the hero reads
        other = 1 - seat
        held = got.tables[other]

        def pick(hand, other=other, held_by_them=got.tables[seat]):
            keep, _ = discard.choose(S, hand, other, got.pairs, got.axes, room=room,
                                     tables=held_by_them)
            return keep

        arms[f'converged-{name}-hero'] = (pick, held)
    _RUNNING = (room, arms, draws)


def _hero(at: int) -> tuple:
    """One hero hand, priced under every arm. `at` is both the hand's index and its stream."""
    room, arms, draws_each = _RUNNING
    rules, counts, ranks, row, five = room
    rng = np.random.default_rng(SEED + 1 + at)
    deck = list(deck_of(S))
    hero = tuple(sorted(int(c) for c in rng.choice(deck, S.dealt, replace=False)))
    _, throw = discard.splits(hero, S)[0]
    pool = np.array([c for c in deck_of(S) if c not in set(hero)], dtype=np.int64)

    out = {}
    for label, (pick, tables) in sorted(arms.items()):
        draws = np.random.default_rng(SEED + 7919 * (at + 1))
        belief = discard.keep_belief(S, hero, tables=tables)
        said = {'show': discard.opponent_show(S, hero, tables, belief),
                'crib': float(discard.crib_spread(S, throw, hero, room, tables) @ POINTS)}
        #: each term's own defect, priced off the same draws: no starter-pool repair for the
        #: show, and a uniform throw with four cards left in the pool for the crib
        off = {'show': discard.opponent_show(S, hero, _bare(tables), belief),
               'crib': float(discard.crib_spread(S, throw, hero, room, None) @ POINTS)}
        seen = {'show': np.empty(draws_each), 'crib': np.empty(draws_each)}
        for one in range(draws_each):
            six = tuple(sorted(int(c) for c in draws.choice(pool, S.dealt, replace=False)))
            kept = pick(six)
            gone = set(six) | set(hero)

            kernel.against_every_starter(np.asarray(kept, dtype=np.int64), S.kept,
                                         rules, counts, ranks, False, row)
            seen['show'][one] = np.mean([row[c] for c in range(S.deck) if c not in gone])

            loose = sorted(c for c in six if c not in set(kept))
            five[0], five[1], five[2], five[3] = throw[0], throw[1], loose[0], loose[1]
            total = many = 0
            for cut in range(S.deck):
                if cut not in gone:
                    total += kernel.score(five, 4, cut, rules, counts, ranks, True)
                    many += 1
            seen['crib'][one] = total / many

        out[label] = {term: (said[term], off[term], float(seen[term].mean()),
                             float(seen[term].var(ddof=1)), draws_each)
                      for term in ('show', 'crib')}
    return at, out


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('model', help='the converged round artifact')
    ask.add_argument('--hands', type=int, default=HANDS)
    ask.add_argument('--draws', type=int, default=DRAWS, help='opponent sixes a hero hand')
    ask.add_argument('--wide', type=int, default=WIDE, help="the alternation's sweep, to match")
    ask.add_argument('--workers', type=int, default=2)
    got = ask.parse_args()

    count = max(min(parallel.allowed(got.workers), got.hands), 1)
    began = time.perf_counter()
    print(f'{got.hands} hero hands x {got.draws:,} opponent draws, 4 arms, '
          f'on {count} worker(s)', flush=True)

    with parallel.one_thread_each(), mp.Pool(count, initializer=_install,
                                             initargs=(got.model, got.wide, got.draws)) as pool:
        done = pool.map(_hero, range(got.hands), chunksize=1)

    rows = {}
    for _, out in done:
        for label, terms in out.items():
            for term, (said, off, mean, var, many) in terms.items():
                rows.setdefault((label, term), ([], []))
                rows[(label, term)][0].append((said, mean, var, many))
                rows[(label, term)][1].append((off, mean, var, many))

    print(f'\n{"arm":<22}{"term":<7}{"rms":>9}{"interval":>18}{"uncorrected":>13}{"ratio":>8}')
    for (label, term), (on, without) in sorted(rows.items()):
        kept, raw = score.budget_of(on), score.budget_of(without)
        low, high = kept.interval
        print(f'{label:<22}{term:<7}{kept.rms:>9.4f}{f"[{low:.4f}, {high:.4f}]":>18}'
              f'{raw.rms:>13.4f}{kept.rms / raw.rms if raw.rms else float("nan"):>8.2f}')
    print(f'\n{(time.perf_counter() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
