"""
The export cribbage_io serves from (`~/src/cribbage_io/SCOPE.md`): the served EV model as data a
browser can read without numba.

    python version_6/tools/export_io.py classes            # the 962,988 hand classes, once
    python version_6/tools/export_io.py discard            # every class priced, resumable
    python version_6/tools/export_io.py check              # what the table claims, tested

**The discard table is one row per hand class, not per hand.** The EV model reads no suit except
through flushes and nobs, and both are symmetric in the suits, so two hands that differ by a suit
relabelling have the same fifteen values throw for throw. A class is keyed by its suits' rank masks,
13 bits each, sorted descending and packed into 52 bits -- a JavaScript number holds it exactly, so
the browser canonicalizes a dealt hand with the same arithmetic and binary-searches the key.

**The canonical hand** is `discard.suit_canonical`'s, which `Solved.throws` also prices, so the
served bot and this table agree exactly on every dealt hand. It lays the `j`th mask in suit `j`,
and its fifteen throws are `itertools.combinations` of its cards sorted. A dealt hand maps onto it
by the suit permutation that sorts its masks. Where two masks tie the permutation is not unique,
and either choice reads the same values, because the tied suits are interchangeable in that hand.

**Raw values, not the shipped encoding.** `discard` writes each seat's fifteen values as `float32`
(what `Solved.throws` prices: `discard.split_values` under the model's pairs against the opponent
seat's tables, oriented to the seat throwing). How they are quantized for the site is a later,
cheap step, so the six hours are spent once.

**Shards are random samples.** Classes are dealt into shards by a fixed permutation, so any shard
finished is a uniform sample of the classes, and a later step can be built and tested against
whatever has finished while the rest runs.
"""
import os

os.environ.update({name: '1' for name in (
    'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})

import argparse  # noqa: E402
import itertools  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from version_6.src.model import discard, fitted  # noqa: E402
from version_6.src.rules.seats import DEALER, PONE  # noqa: E402
from version_6.src.rules.size import STANDARD  # noqa: E402
from version_6.src.store import parallel  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parents[1] / 'runs'
MODEL = RUNS / 'standard-removal-r16.npz'
INTO = RUNS / 'io-export'
SUITS, RANKS = STANDARD.suits, STANDARD.ranks
BITS = 13
#: the permutation that deals classes into shards; fixed, so a resumed run deals the same shards
DEAL_SEED = 20261224

_began = time.perf_counter()
_RUNNING = None


def say(line: str) -> None:
    print(f'{line}   {time.perf_counter() - _began:.0f}s', flush=True)


def masks_of(hand) -> list:
    """Each suit's rank mask, in suit order."""
    out = [0] * SUITS
    for card in hand:
        out[card % SUITS] |= 1 << (card // SUITS)
    return out


def key_of(hand) -> int:
    """The class key: the suits' rank masks sorted descending, packed 13 bits each, high first."""
    key = 0
    for mask in sorted(masks_of(hand), reverse=True):
        key = (key << BITS) | mask
    return key


def canonical(key: int) -> tuple:
    """The class's canonical hand: the `j`th mask laid in suit `j`, cards sorted."""
    cards = []
    for slot in range(SUITS):
        mask = (key >> (BITS * (SUITS - 1 - slot))) & ((1 << BITS) - 1)
        cards.extend(rank * SUITS + slot for rank in range(RANKS) if mask >> rank & 1)
    return tuple(sorted(cards))


def to_canonical(hand) -> dict:
    """
    `{card: its card in the canonical hand}`: `discard.suit_canonical`, the one definition the
    served bot prices by, so the table and `Solved.throws` cannot canonicalize differently.
    """
    return discard.suit_canonical(hand, STANDARD)[1]


def classes() -> None:
    """Every class key, sorted, with how many dealt hands each stands for."""
    INTO.mkdir(parents=True, exist_ok=True)
    count = {}
    for hand in itertools.combinations(range(STANDARD.deck), STANDARD.dealt):
        key = key_of(hand)
        count[key] = count.get(key, 0) + 1
    keys = np.array(sorted(count), dtype=np.int64)
    hands = np.array([count[int(key)] for key in keys], dtype=np.int64)
    np.savez(INTO / 'classes.npz', keys=keys, hands=hands)
    say(f'{len(keys):,} classes over {int(hands.sum()):,} hands -> {INTO / "classes.npz"}')


def _install(path: str) -> None:
    global _RUNNING
    got = fitted.load(path, STANDARD)
    _RUNNING = (got.pairs, got.axes, got.tables, discard.counting_room(STANDARD))


def _values(hand) -> np.ndarray:
    """`[seat, throw]`: what each throw is worth to the seat throwing, throws in canonical order."""
    pairs, axes, tables, room = _RUNNING
    out = np.zeros((2, 15), dtype=np.float32)
    for seat in (PONE, DEALER):
        got = discard.split_values(STANDARD, hand, seat, pairs, axes, room=room,
                                   tables=tables[1 - seat])
        by_throw = {tuple(sorted(throw)): value for (_, throw), value in got.items()}
        out[seat] = [by_throw[throw] for throw in itertools.combinations(hand, 2)]
    return out


def _shard(job) -> tuple:
    at, rows, keys = job
    path = INTO / 'discard' / f'shard_{at:04d}.npz'
    started = time.perf_counter()
    values = np.stack([_values(canonical(int(key))) for key in keys])
    np.savez(path.with_suffix('.tmp.npz'), rows=rows, values=values)
    path.with_suffix('.tmp.npz').rename(path)
    return at, len(keys), time.perf_counter() - started


def _shards(size: int) -> list:
    keys = np.load(INTO / 'classes.npz')['keys']
    order = np.random.default_rng(DEAL_SEED).permutation(len(keys))
    return [(at, np.sort(order[lo:lo + size]), None)
            for at, lo in enumerate(range(0, len(keys), size))], keys


def run_discard(size: int, workers: int, limit: int) -> None:
    (INTO / 'discard').mkdir(parents=True, exist_ok=True)
    shards, keys = _shards(size)
    todo = [(at, rows, keys[rows]) for at, rows, _ in shards
            if not (INTO / 'discard' / f'shard_{at:04d}.npz').exists()]
    if limit:
        todo = todo[:limit]
    done_before = len(shards) - len([1 for at, _, _ in shards
                                     if not (INTO / 'discard' / f'shard_{at:04d}.npz').exists()])
    count = max(min(parallel.allowed(workers), workers, len(todo)), 1)
    say(f'{len(keys):,} classes in {len(shards)} shards of {size:,}: {done_before} done, '
        f'{len(todo)} to price on {count} worker(s), model {MODEL.name}')
    if not todo:
        return
    finished, classes_done, began = 0, 0, time.perf_counter()
    with parallel.one_thread_each(), mp.Pool(count, initializer=_install,
                                             initargs=(str(MODEL),)) as pool:
        for at, many, took in pool.imap_unordered(_shard, todo, chunksize=1):
            finished += 1
            classes_done += many
            rate = classes_done / (time.perf_counter() - began)
            left = sum(len(rows) for _, rows, _ in todo) - classes_done
            say(f'  shard {at:>4} ({many:,} classes, {took:.0f}s): {done_before + finished}/'
                f'{len(shards)} shards, {rate:.1f} classes/s, about {left / rate / 3600:.1f} h left')


def check(samples: int, seed: int) -> None:
    """
    What the table claims, on real deals: a dealt hand's throws, mapped onto its class's canonical
    hand, read exactly what the served bot prices for that hand (`Solved.throws`, oriented back to
    the seat throwing). Beside it, for the record, how far pricing the dealt hand itself would have
    been -- the sampled tables' suit noise, which the bot no longer reads.
    """
    from version_6.src.bot.serving import pone_side
    from version_6.src.bot.solved import Solved
    from version_6.src.rules.seats import SEAT_SLOTS
    from version_6.src.state.solver import SolverState

    _install(str(MODEL))
    bot = Solved(fitted.load(str(MODEL), STANDARD))
    rng = np.random.default_rng(seed)
    worst_noise, worst_bot = 0.0, 0.0
    for _ in range(samples):
        hand = tuple(sorted(int(card) for card in rng.choice(STANDARD.deck, 6, replace=False)))
        mapping = to_canonical(hand)
        canon = canonical(key_of(hand))
        assert tuple(sorted(mapping.values())) == canon, (hand, canon)
        table = _values(canon)
        throws = list(itertools.combinations(canon, 2))
        rows = [throws.index(tuple(sorted(mapping[card] for card in throw)))
                for throw in itertools.combinations(hand, 2)]
        worst_noise = max(worst_noise, float(np.abs(_values(hand) - table[:, rows]).max()))
        other = tuple(sorted(int(card) for card in rng.choice(
            [c for c in range(STANDARD.deck) if c not in hand], 6, replace=False)))
        for seat in (PONE, DEALER):
            pair = (hand, other) if seat == PONE else (other, hand)
            state = SolverState.at_discard(STANDARD, *pair, (0, 0)).project(SEAT_SLOTS[seat])
            served = bot.throws(state)
            for k, throw in enumerate(itertools.combinations(hand, 2)):
                value = pone_side(served[tuple(throw)], SEAT_SLOTS[seat])
                worst_bot = max(worst_bot, abs(float(value) - float(table[seat, rows[k]])))
    say(f'{samples} hands: the served bot agrees with the table to {worst_bot:.2e} (float32 '
        f'rounding, about 1e-6); pricing the dealt hand instead would differ by up to '
        f'{worst_noise:.3f}, the tables\' suit noise')


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('what', choices=('classes', 'discard', 'check'))
    ask.add_argument('--shard', type=int, default=2_000, help='classes a shard')
    ask.add_argument('--workers', type=int, default=12)
    ask.add_argument('--limit', type=int, default=0, help='price at most this many shards')
    ask.add_argument('--samples', type=int, default=40)
    ask.add_argument('--seed', type=int, default=1)
    got = ask.parse_args()
    if got.what == 'classes':
        classes()
    elif got.what == 'discard':
        run_discard(got.shard, got.workers, got.limit)
    else:
        check(got.samples, got.seed)


if __name__ == '__main__':
    main()
