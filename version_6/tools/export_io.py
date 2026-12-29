"""
The export cribbage_io serves from (`~/src/cribbage_io/SCOPE.md`): the served EV model as data a
browser can read without numba.

    python version_6/tools/export_io.py classes            # the 962,988 hand classes, once
    python version_6/tools/export_io.py discard            # every class priced, resumable
    python version_6/tools/export_io.py check              # what the table claims, tested
    python version_6/tools/export_io.py pack               # the site's discard and its fixtures
    python version_6/tools/export_io.py head               # the window's head and its fixtures
    python version_6/tools/export_io.py rules              # fixtures for the site's rules engine
    python version_6/tools/export_io.py tail               # the opponent model, tail fixtures
    python version_6/tools/export_io.py review             # fixtures for the site's review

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
import datetime  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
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
#: where cribbage_io reads its model and its fixtures
SITE = pathlib.Path.home() / 'src' / 'cribbage_io'
#: **the shipped cost code**: 0 is a throw exactly level with the best (the best itself, or a suit
#: swap's twin), and code `c >= 1` is `A * (exp(B * (c - 1)) - 1)` points behind it -- about 0.002
#: of resolution near zero, 0.02 near a point, 24 points at code 255
A, B = 0.0909, 0.022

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


def encode(cost) -> np.ndarray:
    """Costs behind the best, as the shipped `uint8` codes (`A`, `B`); exact ties are 0."""
    cost = np.asarray(cost, dtype=np.float64)
    code = 1 + np.rint(np.log1p(cost / A) / B)
    return np.where(cost == 0.0, 0, np.clip(code, 1, 255)).astype(np.uint8)


def decode(code) -> np.ndarray:
    """The shipped codes back to points behind the best."""
    code = np.asarray(code, dtype=np.float64)
    return np.where(code == 0, 0.0, A * np.expm1(B * (code - 1)))


def _gz(path: pathlib.Path, array: np.ndarray) -> int:
    """One little-endian array, gzipped: the browser's `DecompressionStream` reads it back."""
    data = np.ascontiguousarray(array).astype(array.dtype.newbyteorder('<')).tobytes()
    path.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
    return path.stat().st_size


def _manifest(part: str, entry: dict, sizes: dict) -> None:
    """
    Record one part of the export in `manifest.json`, keeping the parts other subcommands wrote.

    The header (model, its hash, the commit) is rewritten every time, so a manifest whose parts
    came from two different models says so by the hash changing under the part written first --
    which is why each part also carries the hash it was made from.
    """
    path = SITE / 'public' / 'model' / 'manifest.json'
    got = json.loads(path.read_text()) if path.exists() else {}
    commit = subprocess.run(['git', '-C', str(RUNS.parents[1]), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True).stdout.strip() or None
    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    got.update({'format': 1, 'made': datetime.date.today().isoformat(), 'model': MODEL.stem,
                'model_sha256': digest, 'source': 'https://github.com/mrtong96/cribbage',
                'source_commit': commit,
                'cards': 'rank * 4 + suit; ranks A..K as 0..12, suits C D H S as 0..3'})
    got[part] = dict(entry, model_sha256=digest)
    got['sizes'] = {**{name: size for name, size in got.get('sizes', {}).items()
                       if not name.startswith(part + '-')}, **sizes}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(got, indent=2) + '\n')


def pack(fixtures: int, seed: int) -> None:
    """
    The discard table as the site serves it, and fixtures for its parity tests.

    Three gzipped arrays in `public/model/`: the class keys (`float64`, sorted, so the browser
    binary-searches them), each class's fifteen cost codes for each seat (`uint8`, throws in the
    canonical hand's `itertools.combinations` order), and each seat's best value (`int16`,
    centipoints). `manifest.json` says how to read them and which model and commit made them.
    """
    from version_6.src.bot.serving import pone_side
    from version_6.src.bot.solved import Solved
    from version_6.src.rules.seats import SEAT_SLOTS
    from version_6.src.state.solver import SolverState

    held = np.load(INTO / 'classes.npz')
    keys = held['keys']
    values = np.full((len(keys), 2, 15), np.nan, dtype=np.float32)
    for path in sorted((INTO / 'discard').glob('shard_*.npz')):
        got = np.load(path)
        values[got['rows']] = got['values']
    if np.isnan(values).any():
        raise SystemExit(f'{int(np.isnan(values[:, 0, 0]).sum()):,} classes are not priced yet')
    best = values.max(axis=2)
    cost = best[..., None].astype(np.float64) - values.astype(np.float64)
    codes = encode(cost)
    back = decode(codes)
    small = cost < 1.0
    print(f'quantization: largest error {np.abs(back - cost).max():.4f} points; under a point '
          f'{np.abs(back - cost)[small].max():.4f} at most, {np.abs(back - cost)[small].mean():.5f} '
          f'on average; {int((codes == 255).sum()):,} costs saturate at {decode(255):.1f}', flush=True)

    out = SITE / 'public' / 'model'
    out.mkdir(parents=True, exist_ok=True)
    sizes = {'discard-keys.f64.gz': _gz(out / 'discard-keys.f64.gz', keys.astype(np.float64)),
             'discard-codes.u8.gz': _gz(out / 'discard-codes.u8.gz', codes.reshape(-1)),
             'discard-best.i16.gz': _gz(out / 'discard-best.i16.gz',
                                        np.rint(best * 100).astype(np.int16).reshape(-1))}
    _manifest('discard', {
        'classes': int(len(keys)), 'hands': int(held['hands'].sum()),
        'key': 'the four suits\' 13-bit rank masks, sorted descending, packed high first',
        'throws': 'itertools.combinations of the canonical hand\'s cards, sorted ascending; '
                  'the canonical hand lays the j-th mask in suit j',
        'codes': {'file': 'discard-codes.u8.gz', 'shape': [int(len(keys)), 2, 15],
                  'seats': ['pone', 'dealer'], 'zero': 'exactly level with the best',
                  'cost': 'A * (exp(B * (code - 1)) - 1)', 'A': A, 'B': B},
        'best': {'file': 'discard-best.i16.gz', 'shape': [int(len(keys)), 2],
                 'unit': 'centipoints, to the seat throwing'},
        'keys': {'file': 'discard-keys.f64.gz'}}, sizes)
    print('assets: ' + ', '.join(f'{name} {size / 1e6:.1f} MB' for name, size in sizes.items()),
          flush=True)

    bot = Solved(fitted.load(str(MODEL), STANDARD))
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(fixtures):
        cards = rng.permutation(STANDARD.deck)[:12]
        pone, dealer = tuple(sorted(map(int, cards[:6]))), tuple(sorted(map(int, cards[6:])))
        before = SolverState.at_discard(STANDARD, pone, dealer, (0, 0))
        for slot, hand in ((PONE, pone), (DEALER, dealer)):
            state = before.project(SEAT_SLOTS[slot])
            served = bot.throws(state)
            cases.append({'hand': list(hand), 'seat': ['pone', 'dealer'][slot],
                          'throws': [[list(map(int, throw)), pone_side(value, SEAT_SLOTS[slot])]
                                     for throw, value in served.items()]})
    target = SITE / 'tests' / 'fixtures'
    target.mkdir(parents=True, exist_ok=True)
    (target / 'discard.json').write_text(json.dumps({'model': MODEL.stem, 'cases': cases}) + '\n')
    say(f'{len(cases)} fixture decisions -> {target / "discard.json"}')


#: the shipped weight code: a weight `w` is `round(-ln(w) / STEP)` as a `uint16`, so it is held to
#: a relative error of `STEP / 2` (under 1e-4) down to `exp(-65535 * STEP)`, far below the head's
#: smallest nonzero weight (3.5e-4). Logarithmic because the review multiplies weights into a reach
#: and reads its order of magnitude (`trainer/review.CONFIDENT`), where a linear code would be
#: coarsest exactly where the tiers are decided
STEP = 1.5e-4


def weigh(weights) -> np.ndarray:
    """Weights in (0, 1] as the shipped codes."""
    return np.clip(np.rint(-np.log(np.asarray(weights, dtype=np.float64)) / STEP),
                   0, 65535).astype(np.uint16)


def unweigh(codes) -> np.ndarray:
    """And back."""
    return np.exp(-STEP * np.asarray(codes, dtype=np.float64))


def head(fixtures: int, seed: int) -> None:
    """
    The window's head as the site serves it, and fixtures for its parity tests.

    **Only the nodes that act.** A leaf answers nothing (`Mounted.by_rank` returns `{}` there, as it
    does past the window), so every edge into one is written as `-1`, the same as leaving, and the
    graph shrinks from 752,070 nodes to the 79,649 a lookup can stop at, kept in `window.build`'s
    order with the root first.

    Per node, `info` packs the acts as a 13-bit rank mask, the count, the seat to act and how many
    cards it has laid. Its kids follow in rank order, then its pass and reset edges. Its support is a
    bit per `PEGGING` class of the mover's holding, and a supported class's row is its position
    among the set bits. Per row, `counts` says how many ranks it lays with weight; `ranks` lists
    them, the largest weight last; `weights` codes all but that last, which is one minus the rest.
    A row with no ranks is a holding that cannot lay here, and reads `{}`.
    """
    from version_6.src.model import solver, window
    from version_6.src.rules.play import Play

    got = fitted.load(str(MODEL), STANDARD)
    layout = solver.Layout(STANDARD)
    mounted = fitted.Mounted(got, layout)
    nodes = layout.nodes
    acting = [at for at, node in enumerate(nodes) if not node.leaf and node.acts]
    if acting[0] != layout.root:
        raise SystemExit(f'the root is node {layout.root} and the first acting node {acting[0]}')
    renumber = np.full(len(nodes), -1, dtype=np.int64)
    renumber[acting] = np.arange(len(acting))

    def to(edge: int) -> int:
        return -1 if edge == window.BEYOND else int(renumber[edge])

    info = np.zeros(len(acting), dtype=np.uint32)
    kids, goes, support, counts, ranks, weights = [], [], [], [], [], []
    worst = 0.0
    for new, at in enumerate(acting):
        node = nodes[at]
        if sorted(node.acts) != node.acts or len(set(node.acts)) != len(node.acts):
            raise SystemExit(f'node {at} lists its acts out of rank order: {node.acts}')
        laid = len(node.laid[node.turn])
        info[new] = (sum(1 << rank for rank in node.acts) | node.count << 13 | node.turn << 18
                     | laid << 19)
        kids.extend(to(kid) for kid in node.kids)
        goes.extend((to(node.pass_to), to(node.reset_to)))
        mask = layout.keep[at][node.turn]
        bits = np.pad(mask, (0, -len(mask) % 32)).reshape(-1, 32).astype(np.uint64)
        support.append((bits << np.arange(32, dtype=np.uint64)).sum(axis=1))
        width = int(layout.width[at, node.turn])
        block = got.sigma[layout.block(at)].reshape(width, len(node.acts))
        for row in block:
            live = [(node.acts[j], float(row[j])) for j in np.flatnonzero(row > 0.0)]
            counts.append(len(live))
            if not live:
                continue
            top = max(range(len(live)), key=lambda j: live[j][1])
            rest = live[:top] + live[top + 1:]
            ranks.extend([rank for rank, _ in rest] + [live[top][0]])
            coded = weigh([weight for _, weight in rest])
            weights.extend(coded)
            if rest:
                back = unweigh(coded)
                worst = max(worst, float(np.abs(back - [w for _, w in rest]).max()),
                            abs((1.0 - back.sum()) - live[top][1]))
    support = np.concatenate(support).astype(np.uint32)
    print(f'{len(acting):,} nodes, {len(kids):,} kids, {len(counts):,} rows, {len(ranks):,} '
          f'entries, {len(weights):,} coded weights; largest weight error {worst:.2e}', flush=True)

    out = SITE / 'public' / 'model'
    arrays = {'head-info.u32.gz': info,
              'head-kids.i32.gz': np.asarray(kids, dtype=np.int32),
              'head-goes.i32.gz': np.asarray(goes, dtype=np.int32),
              'head-support.u32.gz': support,
              'head-counts.u8.gz': np.asarray(counts, dtype=np.uint8),
              'head-ranks.u8.gz': np.asarray(ranks, dtype=np.uint8),
              'head-weights.u16.gz': np.asarray(weights, dtype=np.uint16)}
    sizes = {name: _gz(out / name, array) for name, array in arrays.items()}
    _manifest('head', {
        'nodes': len(acting), 'rows': len(counts), 'entries': len(ranks), 'plies': layout.plies,
        'window_digest': window.digest(STANDARD), 'kept': STANDARD.kept, 'limit': STANDARD.limit,
        'info': 'acts mask (bits 0-12) | count << 13 | seat to act << 18 | cards it has laid << 19',
        'kids': 'per node, one per act in rank order; -1 leaves the window',
        'goes': 'per node, the pass edge then the reset edge; -1 where there is none',
        'support': 'per node, ceil(classes / 32) words, class c at bit c % 32 of word c / 32; '
                   'classes are PEGGING multiset ranks of the mover\'s holding',
        'weights': {'code': 'w = exp(-STEP * code)', 'STEP': STEP,
                    'implicit': 'each row\'s last rank takes one minus the others'},
        'files': list(arrays)}, sizes)
    print('assets: ' + ', '.join(f'{name} {size / 1e6:.2f} MB' for name, size in sizes.items()),
          flush=True)

    rng = np.random.default_rng(seed)
    suits = STANDARD.suits
    cases = []

    def ask(public, slot, total, held):
        mixed = mounted.by_rank(public, slot, total, held)
        cases.append({'public': [list(map(int, lay)) for lay in public], 'slot': int(slot),
                      'total': int(total),
                      'held': sorted(int(card) // suits for card in held),
                      'mixed': {str(rank): weight for rank, weight in sorted(mixed.items())}})
        return mixed

    for hand in range(fixtures):
        cards = [int(card) for card in rng.permutation(STANDARD.deck)[:8]]
        play = Play(tuple(cards[:4]), tuple(cards[4:]), STANDARD)
        wander = hand % 2 == 1
        while not play.spent:
            seat = play.turn
            slot = 0 if seat.name == 'PONE' else 1
            held = play.held(seat)
            legal = play.legal(seat)
            mixed = ask(play.public, slot, play.total, held)
            if len(play.public) < window.PLIES:
                other = tuple(int(card) for card in rng.choice(STANDARD.deck, len(held),
                                                                replace=False))
                ask(play.public, slot, play.total, other)
            by = {int(card) // suits: int(card) for card in legal}
            pick = {rank: weight for rank, weight in mixed.items() if rank in by}
            if pick and not wander:
                choices = list(pick)
                chance = np.asarray([pick[rank] for rank in choices])
                card = by[choices[int(rng.choice(len(choices), p=chance / chance.sum()))]]
            else:
                card = int(legal[int(rng.integers(len(legal)))])
            play.lay(card)
    target = SITE / 'tests' / 'fixtures'
    (target / 'head.json').write_text(json.dumps({'model': MODEL.stem, 'STEP': STEP,
                                                  'cases': cases}) + '\n')
    say(f'{len(cases)} fixture lookups ({sum(bool(case["mixed"]) for case in cases)} with a '
        f'mixture) -> {target / "head.json"}')


def rules(fixtures: int, seed: int) -> None:
    """
    Fixtures for cribbage_io's rules engine: whole hands played at random through version_6's own
    `rules.hand.Hand`, exactly as `game/driver.play_hand` drives one.

    Each hand records the deal, the throws, the starter, every lay with what it pegged and the
    gos it forced (`driver._passes`), the three shows itemised (`show.breakdown`), and where
    `Hand.resolve` says it ended from its board. A third of the boards sit near the target, so
    hands that end mid-play -- on a peg, on a pending go, on the heels -- are covered, and the
    driver's rule that nobody lays after the game is over is what decides how many lays there are.
    """
    from version_6.src.game import driver
    from version_6.src.rules import show
    from version_6.src.rules.hand import Deal, Hand
    from version_6.src.rules.seats import SEAT_SLOTS, slot_of

    rng = np.random.default_rng(seed)
    size, cases = STANDARD, []
    for at in range(fixtures):
        cards = [int(card) for card in rng.permutation(size.deck)[:13]]
        deal = Deal(tuple(cards[:6]), tuple(cards[6:12]))
        starter = cards[12]
        target = size.target
        board = ((int(rng.integers(target - 30, target)), int(rng.integers(target - 30, target)))
                 if at % 3 == 0 else (int(rng.integers(0, 100)), int(rng.integers(0, 100))))
        hand = Hand(deal, size, board=board)
        thrown = []
        for seat in SEAT_SLOTS:
            held = deal.of(seat)
            pick = sorted(int(one) for one in rng.choice(6, 2, replace=False))
            thrown.append([held[pick[0]], held[pick[1]]])
            hand.discard(seat, thrown[-1])
        hand.turn_starter(starter)
        lays = []
        while not hand.play.spent and not hand.over():
            seat = hand.play.turn
            legal = hand.play.legal(seat)
            card = int(legal[int(rng.integers(len(legal)))])
            onto = hand.play.total
            got = hand.lay(card)
            lays.append({'seat': slot_of(seat), 'card': card, 'onto': onto,
                         'awards': [[slot_of(one.seat), one.points, one.reason] for one in got]})
            if not hand.over():
                said = []
                driver._passes(hand.play, seat, onto + size.value(card // size.suits), size,
                               lambda who, count, said=said: said.append([slot_of(who), count]))
                lays[-1]['passes'] = said
        shows = {name: show.breakdown(kept, starter, size, is_crib=name == 'crib')
                 for name, kept in (('pone', hand.kept(SEAT_SLOTS[0])),
                                    ('dealer', hand.kept(SEAT_SLOTS[1])), ('crib', hand.crib))}
        end = hand.resolve()
        cases.append({
            'pone': list(deal.pone), 'dealer': list(deal.dealer), 'thrown': thrown,
            'starter': starter, 'board': list(board), 'lays': lays,
            'heels': [[slot_of(seat), points, reason] for seat, points, reason in hand.heels],
            'pegs': [[slot_of(seat), points, reason] for seat, points, reason in hand.pegs],
            'shows': shows,
            'end': {'pone': end['pone'], 'dealer': end['dealer'], 'stopped': end['stopped'],
                    'winner': None if end['winner'] is None else slot_of(end['winner'])}})
    target = SITE / 'tests' / 'fixtures'
    (target / 'rules.json').write_text(json.dumps({'cases': cases}) + '\n')
    say(f'{len(cases)} hands ({sum(case["end"]["winner"] is not None for case in cases)} ending '
        f'the game) -> {target / "rules.json"}')


def tail(fixtures: int, seed: int) -> None:
    """
    The opponent model's tables as the site serves them, and fixtures for the tail, the posterior
    and the confidence number.

    **Two arrays a seat** in `public/model/`: `keeps`, how often the seat's discard arrives at the
    play holding each `PEGGING` class of four (`Solved.own`'s prior), and `from_six`, the row-
    normalised CSR from each six-card class to the keeps the policy made from it (what
    `discard.keep_belief` contracts the opponent's chance six against). Everything else the tail
    reads -- the head, the rules -- is already shipped.

    The fixtures are hands the served bot plays against itself, a quarter of the lays replaced by a
    random legal card so the line leaves the trained paths and the posterior meets lays it gives no
    weight; a third of the boards near the target, where the tail's walk stops at a crossing. Each
    decision records the seat's view, `own`, `line`, and either the head's weights or, past the
    window, `_mass`, what `Solved.lays` serves, and the values under the deck belief it falls back
    to where no keep survives (which inside the window never happens: no head weight is zero).
    """
    from version_6.src.bot.solved import Solved
    from version_6.src.model import belief, decision
    from version_6.src.rules.hand import Deal, Hand
    from version_6.src.rules.seats import SEAT_SLOTS, slot_of
    from version_6.src.state.solver import SolverState

    got = fitted.load(str(MODEL), STANDARD)
    out = SITE / 'public' / 'model'
    arrays = {}
    for slot, seat in ((PONE, 'pone'), (DEALER, 'dealer')):
        tables = got.tables[slot]
        six = tables.from_six.tocsr()
        six.sort_indices()
        arrays.update({f'posterior-{seat}-keeps.f64.gz': np.asarray(tables.keeps, np.float64),
                       f'posterior-{seat}-indptr.u32.gz': six.indptr.astype(np.uint32),
                       f'posterior-{seat}-indices.u16.gz': six.indices.astype(np.uint16),
                       f'posterior-{seat}-data.f64.gz': six.data.astype(np.float64)})
    sizes = {name: _gz(out / name, array) for name, array in arrays.items()}
    _manifest('posterior', {
        'keeps': 'per seat, how often its discard keeps each PEGGING class of 4 (sums to one)',
        'from_six': 'per seat, CSR rows = PEGGING classes of 6, columns = classes of 4, each '
                    'row a distribution (empty where the sweep never dealt that six)',
        'files': list(arrays)}, sizes)
    print('assets: ' + ', '.join(f'{name} {size / 1e3:.0f} kB' for name, size in sizes.items()),
          flush=True)

    bot = Solved(got, seed=seed)
    size = STANDARD
    rng = np.random.default_rng(seed)
    cases, kinds = [], {'window': 0, 'tail': 0, 'fallback': 0}
    for at in range(fixtures):
        cards = [int(card) for card in rng.permutation(size.deck)[:13]]
        deal = Deal(tuple(cards[:6]), tuple(cards[6:12]))
        starter = cards[12]
        board = ((int(rng.integers(95, 121)), int(rng.integers(95, 121))) if at % 3 == 0
                 else (int(rng.integers(0, 90)), int(rng.integers(0, 90))))
        hand = Hand(deal, size, board=board)
        before = SolverState.at_discard(size, deal.pone, deal.dealer, board)
        thrown = tuple(tuple(int(one) for one in bot.choose(before.project(seat)))
                       for seat in SEAT_SLOTS)
        for seat in SEAT_SLOTS:
            hand.discard(seat, thrown[slot_of(seat)])
        hand.turn_starter(starter)
        kept = tuple(hand.kept(seat) for seat in SEAT_SLOTS)
        while not hand.play.spent and not hand.over():
            seat = hand.play.turn
            state = SolverState.of(hand.play, kept, thrown, starter, board).project(seat)
            case = {'seat': slot_of(seat), 'kept': list(state.kept), 'held': list(state.held),
                    'thrown': list(state.thrown), 'starter': int(state.starter),
                    'laid': list(state.laid), 'gone': list(state.gone), 'total': int(state.total),
                    'opponentCards': int(state.opponent_cards), 'floors': list(state.floors),
                    'scores': list(state.scores), 'public': [list(one) for one in state.public],
                    'legal': [int(card) for card in state.legal()],
                    'own': bot.own(state), 'line': bot.line(state)}
            weights = bot.head.weights(state)
            if weights:
                case['weights'] = {str(card): weight for card, weight in weights.items()}
                kinds['window'] += 1
            else:
                mass = bot._mass(state)
                values = bot.lays(state)
                deck = decision.action_values(state, bot.tail,
                                              belief.deck(state, state.opponent_cards))
                case['mass'] = [[list(ranks), weight] for ranks, weight in mass.items()]
                case['values'] = {str(card): value for card, value in values.items()}
                case['deckValues'] = {str(card): value for card, value in deck.items()}
                kinds['tail'] += 1
                kinds['fallback'] += not mass
            cases.append(case)
            if rng.random() < 0.25:
                legal = state.legal()
                card = int(legal[int(rng.integers(len(legal)))])
            else:
                card = int(bot.choose(state))
            hand.lay(card)
    target = SITE / 'tests' / 'fixtures'
    (target / 'tail.json').write_text(json.dumps({'model': MODEL.stem, 'cases': cases}) + '\n')
    say(f'{len(cases)} decisions ({kinds}) -> {target / "tail.json"}')


def review(fixtures: int, seed: int) -> None:
    """
    Fixtures for cribbage_io's review: version_6's own rollout prices of lays from self-play hands
    (`trainer/rollout.values`, `preferred`, `costs`) over 1,000 worlds each, with the posterior the
    worlds are drawn from (`rollout.posterior`). The site's streams differ from numpy's, so its
    test is statistical: each card's cost within the two estimates' combined error.
    """
    from version_6.src.bot.solved import Solved
    from version_6.src.rules.hand import Deal, Hand
    from version_6.src.rules.seats import SEAT_SLOTS, slot_of
    from version_6.src.state.solver import SolverState
    from version_6.src.trainer import rollout

    got = fitted.load(str(MODEL), STANDARD)
    bot = Solved(got, seed=seed)
    size, rng, cases = STANDARD, np.random.default_rng(seed), []
    while len(cases) < fixtures:
        cards = [int(card) for card in rng.permutation(size.deck)[:13]]
        deal = Deal(tuple(cards[:6]), tuple(cards[6:12]))
        hand = Hand(deal, size, board=(0, 0))
        before = SolverState.at_discard(size, deal.pone, deal.dealer, (0, 0))
        thrown = tuple(tuple(int(one) for one in bot.choose(before.project(seat)))
                       for seat in SEAT_SLOTS)
        for seat in SEAT_SLOTS:
            hand.discard(seat, thrown[slot_of(seat)])
        hand.turn_starter(cards[12])
        kept = tuple(hand.kept(seat) for seat in SEAT_SLOTS)
        pick = int(rng.integers(0, 7))
        while not hand.play.spent:
            seat = hand.play.turn
            state = SolverState.of(hand.play, kept, thrown, cards[12], (0, 0)).project(seat)
            if len(state.public) >= pick and len({card // 4 for card in state.legal()}) > 1:
                sampled = rollout.values(state, bot, 1000, seed + len(cases))
                mine = rollout.preferred(bot, state, sampled)
                _, priced = rollout.costs(sampled, mine)
                believed = rollout.posterior(state, bot, seed=seed)
                cases.append({
                    'seat': slot_of(seat), 'kept': list(state.kept), 'held': list(state.held),
                    'thrown': list(state.thrown), 'starter': int(state.starter),
                    'laid': list(state.laid), 'gone': list(state.gone),
                    'total': int(state.total), 'opponentCards': int(state.opponent_cards),
                    'floors': list(state.floors), 'scores': list(state.scores),
                    'public': [list(one) for one in state.public],
                    'legal': [int(card) for card in state.legal()], 'reference': int(mine),
                    'costs': {str(card): list(cost) for card, cost in priced.items()},
                    'ranks': list(believed.ranks),
                    'likely': [[list(key), weight] for key, weight in believed.likely]})
                say(f'{len(cases)} of {fixtures}')
                break
            hand.lay(int(bot.choose(state)))
    target = SITE / 'tests' / 'fixtures'
    (target / 'review.json').write_text(json.dumps({'model': MODEL.stem, 'worlds': 1000,
                                                    'cases': cases}) + '\n')
    say(f'{len(cases)} reviewed lays -> {target / "review.json"}')


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ask.add_argument('what', choices=('classes', 'discard', 'check', 'pack', 'head', 'rules', 'tail',
                                      'review'))
    ask.add_argument('--fixtures', type=int, default=250, help='deals priced for the parity test')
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
    elif got.what == 'pack':
        pack(got.fixtures, got.seed)
    elif got.what == 'head':
        head(got.fixtures, got.seed)
    elif got.what == 'rules':
        rules(got.fixtures, got.seed)
    elif got.what == 'tail':
        tail(got.fixtures, got.seed)
    elif got.what == 'review':
        review(got.fixtures, got.seed)
    else:
        check(got.samples, got.seed)


if __name__ == '__main__':
    main()
