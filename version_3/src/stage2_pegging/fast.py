"""
A compiled episode player over a flat table (DESIGN.md §10.2, §6.8.4).

The tabular trainer's profile is flat — `play_episode` 8%, the blend 24%, the rules 21%, hashing
7% — because the cost is interpreter overhead spread evenly, not a hot spot. Every structural
fix measured small: batching 0.9x, grouping by keep 1.04x, belief vectorization 0.3x. The only
way past a flat interpreter profile is to stop interpreting.

Two pieces make that possible.

**A layout numba can reach.** `dict[InfoKey -> ndarray]` cannot be touched from compiled code.
An open-addressed table over the int64 key `encode_key` already produces can: `keys`, `totals`
and `counts` as flat arrays, linear probing on a multiplicative hash. It is also far smaller —
40 bytes a slot against roughly 488 a key — which matters because §6.8.0's sweep ran out of
memory before it ran out of patience, and because at half a million episodes a second memory is
now the binding constraint rather than time.

**The rules in the kernel too.** Replacing only the lookup is capped at 1.4x by Amdahl, since the
decision path is 31% of training. Legality, scoring, gos and resets are plain integer logic.

**This is a second implementation of the rules, which is the thing this project has been bitten
by most.** `test_fast_kernel.py` therefore checks it against `PeggingHand` and `TabularPolicy`
move by move, not just on final scores: the same deals must produce the same plays, the same
points, the same decisions and the same returns.
"""
import numpy as np

from version_3.src.core import cards, pairs, pegging
from version_3.src.core.seats import DEALER, NON_DEALER
from version_3.src.stage2_pegging.policy import InfoKey, PILE_TAIL, encode_key

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:                                   # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        def wrap(function):
            return function
        return wrap(args[0]) if args and callable(args[0]) else wrap

NUM_RANKS = cards.NUM_RANKS
MAX_COUNT = pegging.MAX_COUNT
VALUES = np.asarray(cards.VALUES, dtype=np.int64)
FIVE = cards.RANKS.index('5')

#: Knuth's multiplicative constant, as a signed int64
GOLDEN = np.int64(-7046029254386353131)
#: an empty slot. Keys are stored as `encode_key(...) + 1` so zero can mean empty.
EMPTY = 0
#: the two counts a ten-card punishes (`policy.DANGER_COUNTS`)
DANGER_A, DANGER_B = 5, 21

#: columns of statistics per slot. A hand is four cards, so at most four ranks can be legal
#: from any information set -- see `_column_of`, which maps rank to column from the key alone.
NUM_ACTIONS = 4

#: cards in a hand, for turning "ranks still held" into "which of our four cards this is"
MOVE_CARDS = 4

#: most decisions a hand can record — four plays a side, less the forced ones. Sizes both the
#: output buffers and the uniform stream a block needs.
MAX_DECISIONS = 8


@njit(cache=True, inline='always')
def _probe(keys, key, mask):
    """Open addressing with linear probing. Returns (slot, found)."""
    index = (key * GOLDEN) & mask
    while True:
        here = keys[index]
        if here == key:
            return index, True
        if here == EMPTY:
            return index, False
        index = (index + 1) & mask




@njit(cache=True)
def _blend_values(base_keys, base_totals, base_counts, base_mask,
                  keys, totals, counts, mask, key, legal, n_legal, prior, strength, out):
    """
    `TabularPolicy._values` against flat arrays, for one decision.

    One compiled call per decision rather than per rank: crossing into the JIT costs about a
    microsecond, which is fine once for a four-way decision and ruinous four times.
    """
    slot, found = _probe(keys, key, mask)
    base_slot, base_found = _probe(base_keys, key, base_mask)
    for index in range(n_legal):
        value = prior[index]
        if found or base_found:
            column = _column_of(key, legal[index])
            summed = 0.0
            seen = 0.0
            if found:
                summed += totals[slot, column]
                seen += counts[slot, column]
            if base_found:
                summed += base_totals[base_slot, column]
                seen += base_counts[base_slot, column]
            value = (summed + value * strength) / (seen + strength)
        out[index] = value


@njit(cache=True)
def _rehash(old_keys, old_totals, old_counts, keys, totals, counts, mask):
    """
    Move every live slot into a bigger table.

    Compiled because it is not a rare event: a run that ends with half a million information
    sets rehashes about a million keys on the way there, and as a Python loop that cost more
    than all the pegging put together — 445,000 episodes a second in a block, 181,000 across a
    run that grew.
    """
    for source in range(len(old_keys)):
        key = old_keys[source]
        if key == EMPTY:
            continue
        index, _ = _probe(keys, key, mask)
        keys[index] = key
        totals[index] = old_totals[source]
        counts[index] = old_counts[source]



@njit(cache=True)
def _merge_into(keys, totals, counts, mask, other_keys, other_totals, other_counts,
                used, limit, start):
    """
    Add another table's sums into this one, from `start`. Returns where it stopped, or -1.

    Compiled for the same reason `_rehash` is: merging eight workers' tables is millions of
    probes, and a Python loop over them costs more than the training it is pooling.
    """
    for source in range(start, len(other_keys)):
        key = other_keys[source]
        if key == EMPTY:
            continue
        slot, _, full = _probe_insert(keys, key, mask, used, limit)
        if full:
            return source                  # nothing was added for this row; resume here
        for rank in range(totals.shape[1]):
            totals[slot, rank] += other_totals[source, rank]
            counts[slot, rank] += other_counts[source, rank]
    return -1


@njit(cache=True, inline='always')
def _score_play(pile, length, count):
    """Points for the card just played. Mirrors `pegging.score_play` exactly."""
    score = 0
    if count == 15:
        score += 2
    if count == MAX_COUNT:
        score += 2

    last = pile[length - 1]
    same = 1
    while same < length and pile[length - 1 - same] == last:
        same += 1
    if same == 2:
        score += 2
    elif same == 3:
        score += 6
    elif same == 4:
        score += 12

    size = length if length < 7 else 7
    while size >= 3:
        low = 99
        high = -1
        duplicate = False
        seen = np.zeros(NUM_RANKS, dtype=np.int64)
        for offset in range(size):
            rank = pile[length - 1 - offset]
            if seen[rank] == 1:
                duplicate = True
                break
            seen[rank] = 1
            if rank < low:
                low = rank
            if rank > high:
                high = rank
        if not duplicate and high - low == size - 1:
            score += size
            break
        size -= 1
    return score


@njit(cache=True, inline='always')
def _prior_simple(pile, length, count, rank):
    """One rank's `preferences_simple` score. Mirrors `policy.preferences_simple`."""
    value = VALUES[rank]
    after = count + value
    pile[length] = rank
    preference = float(_score_play(pile, length + 1, after))

    if after == MAX_COUNT:
        preference += 0.5
    elif after == DANGER_A or after == DANGER_B:
        preference -= 1.5
    elif after > 26:
        preference += 0.4

    if count == 0:
        if value <= 4:
            preference += 0.25
        if rank == FIVE:
            preference -= 1.0
    else:
        preference += 0.05 * (value - 5) / 5.0
    return preference


@njit(cache=True, inline='always')
def _pack_ranks(ranks, length):
    """`policy._pack_ranks`: four bits a rank, low first, `0xF` for an absent slot."""
    packed = 0
    for index in range(4):
        nibble = ranks[index] if index < length else 0xF
        packed |= nibble << (4 * index)
    return packed


@njit(cache=True, inline='always')
def _info_key(seat, count, own, own_length, tail, tail_length, opp_left, opp_go, flush):
    """`policy.encode_key(policy.info_key(...))`, without building either object."""
    return (
        (seat & 0x1)
        | (count & 0x1F) << 1
        | _pack_ranks(own, own_length) << 6
        | _pack_ranks(tail, tail_length) << 22
        | (opp_left & 0x7) << 38
        | (opp_go & 0x1) << 41
        | (flush & 0xF) << 42
    ) + 1



@njit(cache=True, inline='always')
def _column_of(key, rank):
    """
    Which of the four columns holds this rank's statistics, for this information set.

    A slot does not need thirteen columns. The acting player holds at most four cards, so at
    most four ranks can ever be legal, and **`own_ranks` is already in the key** — so the
    mapping from rank to column is a pure function of the key and costs nothing to store. The
    column is the rank's position among the distinct ranks still held, ascending.

    `own` is built in rank order at every producer (`play_batch` walks ranks upward,
    `policy.info_key` sorts), so duplicates are adjacent and one pass suffices.

    Returns -1 for a rank the hand does not hold, which is a caller bug rather than a state.
    """
    packed = (key - 1) >> 6
    column = -1
    previous = -1
    for slot in range(4):
        nibble = (packed >> (slot * 4)) & 0xF
        if nibble == 0xF:
            break
        if nibble != previous:
            column += 1
            previous = nibble
        if nibble == rank:
            return column
    return -1


@njit(cache=True, inline='always')
def _probe_insert(keys, key, mask, used, limit):
    """
    Slot for a key, inserting it if there is room. Returns (slot, inserted, full).

    Growing a table cannot happen inside the kernel — the arrays are fixed — so instead the
    kernel refuses to insert past `limit` and reports it. The caller grows and replays the
    block, which is rare because capacity doubles.
    """
    index = (key * GOLDEN) & mask
    while True:
        here = keys[index]
        if here == key:
            return index, False, False
        if here == EMPTY:
            if used[0] >= limit:
                return -1, False, True
            keys[index] = key
            used[0] += 1
            return index, True, False
        index = (index + 1) & mask


@njit(cache=True)
def play_batch(base_keys, base_totals, base_counts, base_mask,
               keys, totals, counts, mask, dealer_hands, pone_hands, flush_flags,
               draws, strength, temperature,
               out_points, out_keys, out_actions, out_seats, out_returns, out_lengths,
               used, limit, learn):
    # `temperature` is a (2, MOVE_CARDS) grid indexed [seat, own card index], not a scalar:
    # §6.9.7 measured the best sharpness rising through the hand and differing by seat, and
    # train/serve mismatch is expensive (§6.9.2), so training has to be able to match it.
    """
    Play a batch of hands, sampling from the table exactly as `TabularPolicy` does.

    Everything the interpreter used to do per decision — build the key, hash it, look up two
    arrays, blend the prior, exponentiate, walk the CDF — happens here without leaving compiled
    code. Decisions and their suffix returns come back in flat arrays for the learner.

    **Two tables: a read-only `base` and a writable one.** Reads pool both, writes touch only
    the second. That is what lets many processes share one large table without copying it —
    each attaches the base read-only (a memory map, so one physical copy) and accumulates its
    own round of experience in a small private table the parent merges afterwards. Pooling on
    read is exactly right rather than an approximation: every-visit Monte Carlo stores a sum and
    a count, so adding both before the prior blend gives the same value a single table holding
    all of it would. Pass a one-slot empty base to train against nothing.
    """
    batch = len(dealer_hands)
    draw_index = 0
    slot_of = np.empty(8, dtype=np.int64)
    prefs = np.empty(NUM_RANKS, dtype=np.float64)
    legal = np.empty(NUM_RANKS, dtype=np.int64)
    own = np.empty(4, dtype=np.int64)

    for game in range(batch):
        hands = np.zeros((2, NUM_RANKS), dtype=np.int64)
        left = np.zeros(2, dtype=np.int64)
        for i in range(4):
            hands[DEALER, dealer_hands[game, i]] += 1
            hands[NON_DEALER, pone_hands[game, i]] += 1
        left[DEALER] = 4
        left[NON_DEALER] = 4

        pile = np.zeros(9, dtype=np.int64)
        length = 0
        count = 0
        turn = NON_DEALER               # the non-dealer leads
        last_player = -1
        said_go = np.zeros(2, dtype=np.int64)
        points = np.zeros(2, dtype=np.int64)

        # event log, so returns can be computed as suffix sums exactly as §6.4 defines them
        event_seat = np.empty(32, dtype=np.int64)
        event_points = np.empty(32, dtype=np.int64)
        events = 0

        base = game * 8
        recorded = 0

        while left[0] + left[1] > 0:
            legal_count = 0
            for rank in range(NUM_RANKS):
                if hands[turn, rank] > 0 and count + VALUES[rank] <= MAX_COUNT:
                    legal[legal_count] = rank
                    legal_count += 1

            if legal_count == 0:
                said_go[turn] = 1
                other = 1 - turn
                other_can = False
                for rank in range(NUM_RANKS):
                    if hands[other, rank] > 0 and count + VALUES[rank] <= MAX_COUNT:
                        other_can = True
                        break
                if other_can:
                    turn = other
                    continue
                if last_player >= 0:
                    points[last_player] += 1
                    event_seat[events] = last_player
                    event_points[events] = 1
                    events += 1
                    turn = 1 - last_player
                count = 0
                length = 0
                last_player = -1
                said_go[0] = 0
                said_go[1] = 0
                continue

            if legal_count == 1:
                action = legal[0]
            else:
                own_length = 0
                for rank in range(NUM_RANKS):
                    for _ in range(hands[turn, rank]):
                        if own_length < 4:
                            own[own_length] = rank
                            own_length += 1
                tail_start = length - PILE_TAIL
                if tail_start < 0:
                    tail_start = 0
                tail_length = length - tail_start
                key = _info_key(turn, count, own, own_length,
                                pile[tail_start:tail_start + 4], tail_length,
                                left[1 - turn], said_go[1 - turn], flush_flags[game, turn])
                slot, found = _probe(keys, key, mask)
                base_slot, base_found = _probe(base_keys, key, base_mask)

                best = -1.0e18
                for j in range(legal_count):
                    rank = legal[j]
                    value = _prior_simple(pile, length, count, rank)
                    if found or base_found:
                        column = _column_of(key, rank)
                        summed = 0.0
                        seen = 0.0
                        if found:
                            summed += totals[slot, column]
                            seen += counts[slot, column]
                        if base_found:
                            summed += base_totals[base_slot, column]
                            seen += base_counts[base_slot, column]
                        value = (summed + value * strength) / (seen + strength)
                    prefs[j] = value
                    if value > best:
                        best = value

                sharpness = temperature[turn, MOVE_CARDS - own_length]
                total = 0.0
                for j in range(legal_count):
                    prefs[j] = np.exp((prefs[j] - best) * sharpness)
                    total += prefs[j]

                # `%` is a guard, not a design: a stream shorter than the block's decisions
                # would silently reuse uniforms and shrink the effective sample size. Callers
                # size it at `block * MAX_DECISIONS`; see `train_table`.
                target = draws[draw_index % len(draws)] * total
                draw_index += 1
                cumulative = 0.0
                action = legal[legal_count - 1]
                for j in range(legal_count):
                    cumulative += prefs[j]
                    if target < cumulative:
                        action = legal[j]
                        break

                out_keys[base + recorded] = key
                out_actions[base + recorded] = action
                out_seats[base + recorded] = turn
                slot_of[recorded] = events        # event index *before* this play
                recorded += 1

            hands[turn, action] -= 1
            left[turn] -= 1
            count += VALUES[action]
            pile[length] = action
            length += 1
            gained = _score_play(pile, length, count)
            if gained > 0:
                points[turn] += gained
                event_seat[events] = turn
                event_points[events] = gained
                events += 1
            last_player = turn

            if count == MAX_COUNT:
                count = 0
                length = 0
                last_player = -1
                said_go[0] = 0
                said_go[1] = 0
            turn = 1 - turn

        if last_player >= 0:
            points[last_player] += 1
            event_seat[events] = last_player
            event_points[events] = 1
            events += 1

        # suffix sums over the event log, per seat
        suffix = np.zeros((events + 1, 2), dtype=np.float64)
        for index in range(events - 1, -1, -1):
            suffix[index, 0] = suffix[index + 1, 0]
            suffix[index, 1] = suffix[index + 1, 1]
            suffix[index, event_seat[index]] += event_points[index]

        for i in range(recorded):
            seat = out_seats[base + i]
            at = slot_of[i]
            value = suffix[at, seat] - suffix[at, 1 - seat]
            out_returns[base + i] = value
            if learn:
                slot, _, full = _probe_insert(keys, out_keys[base + i], mask, used, limit)
                if full:
                    out_lengths[game] = -1        # the caller must grow and replay
                    return
                column = _column_of(out_keys[base + i], out_actions[base + i])
                totals[slot, column] = np.float32(totals[slot, column] + value)
                counts[slot, column] = counts[slot, column] + np.uint32(1)

        out_lengths[game] = recorded
        out_points[game, 0] = points[0]
        out_points[game, 1] = points[1]




@njit(cache=True)
def sample_deals(cdf, discard_cdf, models_discards, combo_counts, class_counts, combos,
                 p_flush, uniforms, dealer_out, pone_out, flush_out):
    """
    A block of deals drawn in compiled code — the same prior as `DealSampler.sample_arrays`.

    Written because `sample_arrays` is memory-bound rather than compute-bound: drawing a
    discard vectorized means gathering the conditional CDF for every deal, a `(block, 169)`
    block of doubles, when all that is wanted from each row is one binary search. The kernel
    searches the row in place and touches about eight of its entries instead of all 169.

    Rejection is per deal, not per block, which is the other saving — a numpy round redraws
    both seats for the failures and rechecks the whole survivor set.
    """
    count = len(dealer_out)
    chosen = np.zeros(2, dtype=np.int64)
    chosen_discard = np.zeros(2, dtype=np.int64)
    at = 0
    limit = len(uniforms) - 8
    for game in range(count):
        while True:
            if at > limit:
                # Recycling here would be a bug, not a compromise: the same uniforms redraw the
                # same deals, so the block keeps its size while its *effective* sample size
                # collapses. Measured, that shifted the rank marginals by 0.027. The caller
                # sizes the stream and retries on -1.
                return -1
            ok = True
            for seat in range(2):
                combo = np.searchsorted(cdf[:, seat], uniforms[at])
                at += 1
                if models_discards:
                    row = discard_cdf[combo, :, seat]
                    total = row[len(row) - 1]
                    if total <= 0.0:
                        ok = False                       # a keep with no conditional discard
                        break
                    discard = np.searchsorted(row, uniforms[at] * total)
                    at += 1
                else:
                    discard = -1
                chosen[seat] = combo
                chosen_discard[seat] = discard
            if not ok:
                continue

            feasible = True
            for rank in range(class_counts.shape[1]):
                total = combo_counts[chosen[0], rank] + combo_counts[chosen[1], rank]
                if models_discards:
                    total += (class_counts[chosen_discard[0], rank]
                              + class_counts[chosen_discard[1], rank])
                if total > 4:
                    feasible = False
                    break
            if feasible:
                break

        # `chosen` is indexed by *seat*; the outputs are named by *role*, and DEALER is seat 1.
        # Writing seat 0 into `dealer_out` is the same confusion that has produced six earlier
        # bugs here, and it is invisible downstream — the hands are still legal, they are just
        # drawn from each other's distribution.
        for card in range(4):
            dealer_out[game, card] = combos[chosen[DEALER], card]
            pone_out[game, card] = combos[chosen[NON_DEALER], card]
        for seat in range(2):
            flush_out[game, seat] = 1 if uniforms[at] < p_flush[chosen[seat], seat] else 0
            at += 1
    return at





def _train_shard(job):
    """
    One worker's share of one round. Module-level and picklable, because macOS starts processes
    with **spawn**, not fork — the worker re-imports this module rather than inheriting the
    parent's memory, so nothing here may close over parent state.

    The base table arrives as a path, not as data. Every worker memory-maps the same three
    files, so the pooled table exists once in the page cache however many workers there are;
    sending it through the pool would have cost a gigabyte per worker per round.
    """
    import os

    os.environ.setdefault('OMP_NUM_THREADS', '1')      # no nested threading; we own the cores
    (keep_dist, p_flush, keep_discard_dist, episodes, seed, path, temperature,
     base_path) = job

    from version_3.src.stage2_pegging.env import DealSampler

    base = None
    if base_path is not None:
        base = _MappedBase(base_path)

    sampler = DealSampler(keep_dist, p_flush, keep_discard_dist=keep_discard_dist)
    table = train_table(sampler, episodes, rng=np.random.default_rng(seed),
                        temperature=temperature, base=base)
    live = np.flatnonzero(table.keys)
    np.savez(path, keys=table.keys[live], totals=table.totals[live],
             counts=table.counts[live])
    return path, len(live)


class _MappedBase:
    """
    A read-only table backed by memory-mapped files.

    `np.asarray` on a memmap is a view, not a copy, so the kernel reads straight out of the
    page cache — which is what makes one physical copy serve every worker.
    """

    def __init__(self, stem):
        self.keys = np.asarray(np.load(f'{stem}_keys.npy', mmap_mode='r'))
        self.totals = np.asarray(np.load(f'{stem}_totals.npy', mmap_mode='r'))
        self.counts = np.asarray(np.load(f'{stem}_counts.npy', mmap_mode='r'))
        self.mask = np.int64(len(self.keys) - 1)


def _write_base(table, stem) -> str:
    """The whole table, as three .npy files a worker can map. Capacity-sized, so the mask holds."""
    np.save(f'{stem}_keys.npy', table.keys)
    np.save(f'{stem}_totals.npy', table.totals)
    np.save(f'{stem}_counts.npy', table.counts)
    return stem


def train_table_parallel(solution, episodes: int, workers: int = 8, rounds: int = 1,
                         seed: int = 0, temperature=1.0, table=None,
                         verbose: bool = False):
    """
    Self-play across processes, pooled by summation (DESIGN.md §6.4, §10.2).

    **Sharded by seed, not by starting hand.** Both are exact to merge — the counts add either
    way — but they are not equally unbiased. Pinning each worker to a slice of the dealer's
    starting hands means that worker's *opponent* is a table trained only against those hands,
    so it learns a counter-strategy to a dealer that does not exist, and the returns it records
    are against that strawman. Measured at four million episodes across eight shards, that cost
    nothing detectable (δ₂ +0.792 ± 0.040 against +0.776 ± 0.037 sequential) — but seed sharding
    is simpler and carries no such argument, so there is no reason to take the risk.

    **Rounds bound staleness.** With `rounds=1` every worker explores for the whole run against
    its own share of the data and the results are pooled once at the end. That is the cheapest
    arrangement and the most stale: at a billion episodes a worker would spend a hundred million
    hands acting on a tenth of what had been learned. Splitting into rounds pools between them,
    so each round starts from everything every worker found in the last. The cost is one write
    of the pooled table per round and a merge; the read side is free, because workers map the
    same files rather than each holding a copy.

    Within a round a worker reads `base + its own new experience` and writes only the latter,
    which `play_batch` supports directly — pooling two tables on read is exact, not an
    approximation, because a sum and a count add.

    What this does **not** solve is memory. The merged table is the same size as a sequential
    one, and information sets grow like the square root of episodes; see `estimate_capacity`.
    """
    import concurrent.futures as futures
    import multiprocessing
    import tempfile
    import time
    from pathlib import Path

    merged = FlatTable(estimate_capacity(episodes)) if table is None else table
    context = multiprocessing.get_context('spawn')

    with tempfile.TemporaryDirectory() as directory:
        room = Path(directory)
        for index in range(rounds):
            started = time.perf_counter()
            budget = episodes // rounds + (1 if index < episodes % rounds else 0)
            share = budget // workers
            shares = [share + (1 if which < budget - share * workers else 0)
                      for which in range(workers)]

            base_stem = None
            if len(merged):
                # keyed on the table having content, not on the round number: a call that
                # continues an existing table must share it from its very first round, or the
                # continuation silently throws away everything learned so far
                base_stem = _write_base(merged, str(room / f'base{index}'))

            jobs = [(solution['keep_dist'], solution['p_flush'],
                     solution.get('keep_discard_dist'), count,
                     seed + index * workers + which,
                     str(room / f'shard{index}_{which}.npz'), temperature, base_stem)
                    for which, count in enumerate(shares) if count]

            # spawn explicitly: it is already the default on macOS, and fork with a JIT-loaded
            # parent is the kind of thing that works until it does not
            with futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
                produced = list(pool.map(_train_shard, jobs))

            for path, _ in produced:
                with np.load(path) as data:
                    merged.merge(_Loaded(data['keys'], data['totals'], data['counts']))
                Path(path).unlink()
            if base_stem is not None:
                for suffix in ('keys', 'totals', 'counts'):
                    Path(f'{base_stem}_{suffix}.npy').unlink()
            if verbose:
                print(f'  round {index + 1}/{rounds}  {budget:,} episodes  '
                      f'{len(merged):,} keys  {merged.nbytes() / 1e9:.2f} GB  '
                      f'{time.perf_counter() - started:.1f}s', flush=True)
    merged.episodes += episodes            # the workers' own counts stay in the workers
    return merged


class _Loaded:
    """A shard read back from disk: just the live slots, in the shape `merge` reads."""

    def __init__(self, keys, totals, counts):
        self.keys = keys
        self.totals = totals
        self.counts = counts

    def __len__(self) -> int:
        return len(self.keys)






@njit(cache=True)
def _mixed_census(keys, totals, counts, temperature, strength, thresholds, out, tops):
    """
    For every stored decision, how confident the served softmax is about its best move.

    A node whose top probability is close to 1 is one where the strategy has effectively already
    decided, and §6.9.2 measured most of them to be like that. If the share is large enough, an
    equilibrium solver can freeze those and carry only the genuinely undecided remainder — which
    is the question this exists to price.

    `out[t]` counts nodes with top probability **below** `1 - thresholds[t]`; `tops` receives the
    probability itself, so the distribution can be examined rather than only its tail counts.

    Returns `(decisions, written)` — **both**, because they differ. `tops` is a bounded sample
    while `out` counts every decision, and returning only the sample size once made every share
    below a count divided by a cap.
    """
    decisions = 0
    written = 0
    prefs = np.empty(NUM_RANKS, dtype=np.float64)
    legal = np.empty(NUM_RANKS, dtype=np.int64)
    pile = np.zeros(9, dtype=np.int64)
    own = np.empty(4, dtype=np.int64)

    for slot in range(len(keys)):
        key = keys[slot]
        if key == EMPTY:
            continue
        packed = key - 1
        seat = packed & 0x1
        count = (packed >> 1) & 0x1F

        own_length = 0
        for index in range(4):
            nibble = (packed >> (6 + 4 * index)) & 0xF
            if nibble != 0xF:
                own[own_length] = nibble
                own_length += 1

        tail_length = 0
        for index in range(4):
            nibble = (packed >> (22 + 4 * index)) & 0xF
            if nibble != 0xF:
                pile[tail_length] = nibble
                tail_length += 1

        # distinct ranks still held that do not bust the count
        legal_count = 0
        previous = -1
        for index in range(own_length):
            rank = own[index]
            if rank != previous and count + VALUES[rank] <= MAX_COUNT:
                legal[legal_count] = rank
                legal_count += 1
            previous = rank
        if legal_count < 2:
            continue                       # a forced play is not a decision

        best = -1.0e18
        for j in range(legal_count):
            rank = legal[j]
            value = _prior_simple(pile, tail_length, count, rank)
            column = _column_of(key, rank)
            value = ((totals[slot, column] + value * strength)
                     / (counts[slot, column] + strength))
            prefs[j] = value
            if value > best:
                best = value

        sharpness = temperature[seat, MOVE_CARDS - own_length]
        total = 0.0
        for j in range(legal_count):
            prefs[j] = np.exp((prefs[j] - best) * sharpness)
            total += prefs[j]
        top = 0.0
        for j in range(legal_count):
            share = prefs[j] / total
            if share > top:
                top = share

        decisions += 1
        for index in range(len(thresholds)):
            if top < 1.0 - thresholds[index]:
                out[index] += 1
        if written < len(tops):
            tops[written] = top
            written += 1
    return decisions, written


def mixed_census(table, temperature, thresholds, prior_strength: float = None,
                 sample: int = 2_000_000) -> dict:
    """
    Count the stored decisions that are still genuinely undecided, at several thresholds.

    A node counts as *potentially mixed* at α when the served probability of its best move is
    below `1 - α`. Small α is a strict test — at 1e-4 almost anything that is not numerically
    pure counts — so the sequence says how the mass of "obvious" decisions thins out.
    """
    from version_3.src.stage2_pegging.policy import TabularPolicy

    strength = TabularPolicy.prior_strength if prior_strength is None else prior_strength
    grid = (np.full((2, NUM_ACTIONS), float(temperature)) if np.isscalar(temperature)
            else np.asarray(temperature, dtype=np.float64))
    thresholds = np.asarray(thresholds, dtype=np.float64)
    counts_out = np.zeros(len(thresholds), dtype=np.int64)
    tops = np.zeros(min(sample, table.capacity), dtype=np.float64)

    decisions, written = _mixed_census(table.keys, table.totals, table.counts, grid,
                                       float(strength), thresholds, counts_out, tops)
    return {'decisions': int(decisions), 'sampled': int(written), 'counts': counts_out,
            'tops': tops[:written]}


#: a trained table on disk, beside `policy.CACHE_NAME`
TABLE_NAME = 'peg_table.npz'


def save_table(table, path) -> None:
    """
    Store the live slots, not the whole table.

    A billion-episode table is 5.8M keys in 16.8M slots; writing the empty ones would triple the
    file for nothing, and the capacity is rebuilt on load anyway. Compressed to match
    `policy.save_policy`, which this sits beside.
    """
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    live = np.flatnonzero(table.keys)
    np.savez_compressed(path, keys=table.keys[live], totals=table.totals[live],
                        counts=table.counts[live],
                        episodes=np.array(table.episodes, dtype=np.int64))


def load_table(path):
    """Rebuild a table from its live slots, sized for what it actually holds."""
    with np.load(path, allow_pickle=False) as data:
        keys, totals, counts = data['keys'], data['totals'], data['counts']
        episodes = int(data['episodes']) if 'episodes' in data else 0
    wanted = max(int(len(keys) * 2.2), 1 << 12)
    table = FlatTable(1 << int(np.ceil(np.log2(wanted))))
    table.merge(_Loaded(keys, totals, counts))
    table.episodes = episodes
    return table


class FlatPolicy:
    """
    `TabularPolicy`'s serving interface over a `FlatTable`, without materializing the dict.

    `to_policy` is fine for a million information sets and impossible for twenty-three: at
    roughly 500 bytes an entry, a billion-episode table would need about 11 GB as a python dict
    to answer questions it can already answer from 900 MB of arrays. Since `best_response` only
    ever calls `distribution`, the whole surface needed is small.

    The values are identical to `TabularPolicy`'s by construction — same prior, same blend, same
    `(totals + prior * strength) / (counts + strength)` — and `test_fast_kernel.py` asserts that
    against the dict version rather than trusting it.
    """

    def __init__(self, table, temperature=1.0, prior_strength: float = None,
                 heuristic: str = None):
        """
        `temperature` is a scalar, or a `(2, 4)` array indexed `[seat, own card index]`.

        The per-card form exists because §6.9 found the seats disagreeing about the best
        sharpness — the dealer's optimum near 5, the non-dealer's near 15 — which is already
        evidence that one global scalar is the wrong shape. The card index is recoverable from
        the key (`4 - len(own_ranks)`), so a per-card temperature costs a lookup and no extra
        state.
        """
        from version_3.src.stage2_pegging.policy import DEFAULT_HEURISTIC, TabularPolicy

        self.table = table
        self.temperature = (float(temperature) if np.isscalar(temperature)
                            else np.asarray(temperature, dtype=np.float64))
        self.prior_strength = (TabularPolicy.prior_strength if prior_strength is None
                               else prior_strength)
        self.heuristic = DEFAULT_HEURISTIC if heuristic is None else heuristic
        self._base = no_base()
        self._out = np.zeros(NUM_RANKS, dtype=np.float64)
        self._legal = np.zeros(NUM_RANKS, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.table)

    def _packed(self, key) -> np.int64:
        from version_3.src.stage2_pegging.policy import encode_key

        return np.int64(encode_key(key) + 1)

    def _values(self, key, hand, legal) -> np.ndarray:
        from version_3.src.stage2_pegging.policy import heuristic_preferences

        prior = heuristic_preferences(hand, legal, self.heuristic)
        size = len(legal)
        self._legal[:size] = legal
        _blend_values(*self._base, self.table.keys, self.table.totals, self.table.counts,
                      self.table.mask, self._packed(key), self._legal, size,
                      np.ascontiguousarray(prior, dtype=np.float64),
                      float(self.prior_strength), self._out)
        # a copy, because callers cache what they get back and the buffer is reused
        return self._out[:size].copy()

    def action_values(self, key, hand, legal) -> np.ndarray:
        return self._values(key, hand, legal)

    def temperature_for(self, key) -> float:
        """The sharpness this information set is served at."""
        if np.isscalar(self.temperature):
            return self.temperature
        card = NUM_ACTIONS - len(key.own_ranks)
        return float(self.temperature[key.seat, min(max(card, 0), NUM_ACTIONS - 1)])

    def distribution(self, key, hand, legal) -> np.ndarray:
        values = self._values(key, hand, legal)
        weights = np.exp((values - values.max()) * self.temperature_for(key))
        return weights / weights.sum()

    def sample(self, key, hand, legal, rng) -> int:
        cumulative = np.cumsum(self.distribution(key, hand, legal))
        return int(legal[int(np.searchsorted(cumulative, rng.random()))])

    def best(self, key, hand, legal) -> int:
        return int(legal[int(np.argmax(self._values(key, hand, legal)))])

    def support(self, key, legal) -> np.ndarray:
        """Real visits behind each value — the prior's pseudo-counts are never stored."""
        slot = self.table.slot(int(self._packed(key)))
        if slot < 0:
            return np.zeros(len(legal))
        packed = self._packed(key)
        return np.array([float(self.table.counts[slot, _column_of(packed, int(rank))])
                         for rank in legal])


class _EmptyBase:
    """
    A base table that is permanently empty, for training against nothing.

    One slot, never written. Probing it terminates immediately because slot zero always reads
    `EMPTY` — which is also exactly why nothing may ever insert into it.
    """

    def __init__(self):
        self.keys = np.zeros(1, dtype=np.int64)
        self.totals = np.zeros((1, NUM_ACTIONS), dtype=np.float32)
        self.counts = np.zeros((1, NUM_ACTIONS), dtype=np.uint32)
        self.mask = np.int64(0)


def no_base():
    """`(keys, totals, counts, mask)` for an empty base, ready to splat into `play_batch`."""
    empty = _EmptyBase()
    return empty.keys, empty.totals, empty.counts, empty.mask


def estimate_capacity(episodes: int) -> int:
    """
    A starting capacity for a run of `episodes` hands.

    Distinct information sets do **not** grow like the square root of episodes except early on.
    Measured across three and a half orders of magnitude:

        episodes      keys        episodes      keys
           500,000     463,000      67,108,864   3,610,235
         4,000,000   1,339,518     268,435,456   4,769,660
        32,000,000   2,894,582   1,073,741,824   5,763,966

    The last quadrupling added 21% more keys, not 100%: the reachable set of `InfoKey`s is
    finite and a billion-episode run has enumerated most of it. A `700 * sqrt(n)` rule fits the
    left of that table and is four times too large at the right — it asked for 2.68 GB where
    460 MB of keys turned up — so the estimate is the smaller of the two regimes.

    Growth covers an underestimate cheaply now that rehashing is compiled, so the bias here is
    deliberately toward the tighter guess.
    """
    n = max(float(episodes), 1.0)
    early = 700.0 * np.sqrt(n)             # fits below ~30M episodes
    late = 171_400.0 * n ** 0.169          # fits the saturating tail
    wanted = max(1 << 12, int(np.ceil(min(early, late) * 2.2)))
    return 1 << int(np.ceil(np.log2(wanted)))


class KernelSampler:
    """
    A `DealSampler` packed into the flat arrays `sample_deals` wants.

    The packing is done once, at construction: the CDFs and the rank-count tables are stage-1
    output and do not change during a run, and gathering them per block would cost more than
    the kernel saves.
    """

    #: uniforms per deal. Six are used — two per seat, two for the flushes — and the rest is
    #: headroom for rejection, which at these distributions almost never fires.
    STREAM_PER_DEAL = 16

    def __init__(self, sampler):
        self.sampler = sampler
        self.cdf = np.ascontiguousarray(sampler._cdf)
        self.p_flush = np.ascontiguousarray(sampler.p_flush)
        self.models_discards = sampler.models_discards
        self.discard_cdf = (np.ascontiguousarray(sampler._discard_cdf)
                            if self.models_discards
                            else np.zeros((len(self.cdf), 1, 2), dtype=np.float64))
        self.combos = np.asarray(cards.RANK_COMBOS, dtype=np.int64)
        self.combo_counts = np.asarray(cards.RANK_COMBO_COUNTS, dtype=np.int64)
        self.class_counts = np.asarray(pairs.PAIR_CLASS_RANK_COUNTS, dtype=np.int64)

    def fill(self, rng, dealer, pone, flush) -> None:
        """Draw `len(dealer)` deals into the given arrays, growing the stream if it runs out."""
        per_deal = self.STREAM_PER_DEAL
        while True:
            used = sample_deals(self.cdf, self.discard_cdf, self.models_discards,
                                self.combo_counts, self.class_counts, self.combos,
                                self.p_flush, rng.random(len(dealer) * per_deal),
                                dealer, pone, flush)
            if used > 0:
                return
            per_deal *= 2          # a degenerate distribution rejecting far more than expected


class Buffers:
    """
    Scratch for one block, allocated once and reused.

    A hand records at most eight decisions — four plays a side, minus the forced ones — so the
    flat arrays are sized `block * 8` and `out_lengths` says how much of each hand's slice is
    real. Reusing them matters: at 1.7 microseconds a hand, allocating six arrays per block
    would be a visible fraction of the run.
    """

    def __init__(self, block: int):
        self.block = int(block)
        self.points = np.zeros((block, 2), dtype=np.int64)
        self.keys = np.zeros(block * MAX_DECISIONS, dtype=np.int64)
        self.actions = np.zeros(block * MAX_DECISIONS, dtype=np.int64)
        self.seats = np.zeros(block * MAX_DECISIONS, dtype=np.int64)
        self.returns = np.zeros(block * MAX_DECISIONS, dtype=np.float64)
        self.lengths = np.zeros(block, dtype=np.int64)


def train_table(sampler, episodes: int, table=None, rng=None, block: int = 8192,
                strength: float = None, temperature=1.0, base=None):
    """
    Self-play Monte Carlo entirely in compiled code (DESIGN.md §6.4, §10.2).

    Same algorithm as `learner.train` on a `TabularPolicy` — every-visit Monte Carlo, suffix
    differentials, softmax over blended prior and data — and `test_fast_kernel.py` compares the
    two tables cell by cell after a thousand interleaved hands.

    Two things the kernel cannot do for itself, handled here:

    * **Growth.** The arrays are fixed for the duration of a call, so when the table reaches its
      load limit the kernel writes `-1` into that hand's length and returns. The block is then
      replayed against a doubled table. Replay is safe because a block's updates all land inside
      the same call, so a refused block has written a prefix that the replay reproduces exactly
      -- and it is rare, since capacity doubles.
    * **Deals.** They come from `DealSampler.sample_arrays`, which draws a whole block in numpy.
      A `Deal` object per hand costs about fourteen microseconds, which was nothing beside
      interpreted play and would be 93% of the run beside compiled play.
    """
    rng = np.random.default_rng() if rng is None else rng
    if strength is None:
        from version_3.src.stage2_pegging.policy import TabularPolicy
        strength = TabularPolicy.prior_strength
    if table is None:
        table = FlatTable(estimate_capacity(episodes))
    buffers = Buffers(block)
    # a scalar is the flat grid; anything else is taken as [seat, own card index] (§6.9.7)
    grid = (np.full((2, MOVE_CARDS), float(temperature)) if np.isscalar(temperature)
            else np.ascontiguousarray(temperature, dtype=np.float64))
    base = _EmptyBase() if base is None else base
    deals = KernelSampler(sampler)
    dealer = np.zeros((block, 4), dtype=np.int64)
    pone = np.zeros((block, 4), dtype=np.int64)
    flush = np.zeros((block, 2), dtype=np.int64)

    played = 0
    while played < episodes:
        size = min(block, episodes - played)
        deals.fill(rng, dealer[:size], pone[:size], flush[:size])

        while True:
            play_batch(base.keys, base.totals, base.counts, base.mask,
                       table.keys, table.totals, table.counts, table.mask,
                       dealer[:size], pone[:size], flush[:size],
                       rng.random(size * MAX_DECISIONS),
                       strength, grid,
                       buffers.points, buffers.keys, buffers.actions, buffers.seats,
                       buffers.returns, buffers.lengths[:size],
                       table.used, table.limit, True)
            if buffers.lengths[:size].min() >= 0:
                break
            table.grow()                       # and replay the block against the bigger table
        played += size
    table.episodes += episodes
    return table


class FlatTable:
    """
    The tabular policy's storage, as flat arrays a kernel can reach.

    Keys are `encode_key(...) + 1`, so zero means an empty slot. Capacity is a power of two and
    grows by rehashing when the table passes half full — beyond that, linear probing degrades.

    **Four columns, not thirteen.** A rank-indexed row wastes most of itself: measured on a
    four-million-episode table, 79% of every slot held ranks the key says are not in hand, and
    only 3.5% of a live key's 677 bytes carried a learned value. Since `own_ranks` is *in* the
    key, at most four ranks can ever be legal and the rank-to-column map is a pure function of
    the key — so the compaction costs no storage and no lookup (`_column_of`).

    **float32 totals, uint32 counts.** Summed returns reach a few tens of thousands against
    single-digit increments, so float32's rounding is orders of magnitude below the sampling
    noise of the estimate itself; uint32 is needed rather than uint16 because visits per key
    grow like the square root of episodes and would overflow 65,535 well before a billion hands.

    Together: 216 bytes a slot to 40, with δ₂ unchanged at +0.776 ± 0.037.
    """

    def __init__(self, capacity: int = 1 << 16):
        self.capacity = int(capacity)
        self.keys = np.zeros(self.capacity, dtype=np.int64)
        self.totals = np.zeros((self.capacity, NUM_ACTIONS), dtype=np.float32)
        self.counts = np.zeros((self.capacity, NUM_ACTIONS), dtype=np.uint32)
        #: a one-element array rather than an int, because the kernel has to increment it and
        #: nothing in nopython mode can write back to a Python attribute
        self.used = np.zeros(1, dtype=np.int64)
        #: episodes this table was trained on, carried so a saved table can say what it is
        self.episodes = 0

    @property
    def mask(self) -> np.int64:
        return np.int64(self.capacity - 1)

    def slot(self, key: int, insert: bool = False) -> int:
        """The slot for a packed key, inserting it if asked. Returns -1 when absent."""
        index, found = _probe(self.keys, np.int64(key), self.mask)
        if found:
            return int(index)
        if not insert:
            return -1
        if self.used[0] + 1 > self.limit:
            self.grow()
            index, _ = _probe(self.keys, np.int64(key), self.mask)
        self.keys[index] = key
        self.used[0] += 1
        return int(index)

    def grow(self) -> None:
        """Double the capacity, rehashing. Public because the kernel cannot do it itself."""
        old_keys, old_totals, old_counts = self.keys, self.totals, self.counts
        self.capacity *= 2
        self.keys = np.zeros(self.capacity, dtype=np.int64)
        self.totals = np.zeros((self.capacity, NUM_ACTIONS), dtype=np.float32)
        self.counts = np.zeros((self.capacity, NUM_ACTIONS), dtype=np.uint32)
        _rehash(old_keys, old_totals, old_counts,
                self.keys, self.totals, self.counts, self.mask)

    @property
    def limit(self) -> int:
        """Keys allowed before a grow. Linear probing degrades badly past half full."""
        return self.capacity // 2

    def __len__(self) -> int:
        return int(self.used[0])

    def merge(self, other) -> None:
        """
        Pool another table's experience into this one.

        Exact, and that is worth being precise about: every-visit Monte Carlo stores a sum of
        returns and a count, so adding both is the pooled average over the union of the
        episodes — not an approximation of it. The prior is blended at *read* time, never
        stored, so it is not double-counted by a merge.

        What a merge cannot fix is *which* episodes were generated. Two workers exploring with
        their own half-trained tables produce a different sample than one worker would have; the
        arithmetic of pooling is exact, the sampling distribution is what shifts.
        """
        while (len(self) + len(other)) > self.limit:
            self.grow()                    # the worst case, so the common case merges in one pass
        at = 0
        while at >= 0:
            at = _merge_into(self.keys, self.totals, self.counts, self.mask,
                             other.keys, other.totals, other.counts,
                             self.used, self.limit, at)
            if at >= 0:
                self.grow()

    def to_policy(self, temperature: float = 1.0):
        """
        The table as a `TabularPolicy`, so everything downstream can read it.

        `best_response`, the bake-off and §12's advisor all take a `Policy`; none of them needs
        to know the training ran in a kernel. The conversion is one pass over the live slots.
        """
        from version_3.src.stage2_pegging.policy import TabularPolicy, decode_key

        policy = TabularPolicy(temperature=temperature)
        for slot in np.flatnonzero(self.keys):
            key = decode_key(int(self.keys[slot]) - 1)          # keys are stored offset by one
            totals = np.zeros(NUM_RANKS, dtype=np.float64)
            counts = np.zeros(NUM_RANKS, dtype=np.float64)
            # the inverse of `_column_of`: distinct held ranks, ascending, are columns 0..3
            for column, rank in enumerate(sorted(set(key.own_ranks))):
                totals[rank] = self.totals[slot, column]
                counts[rank] = self.counts[slot, column]
            policy.totals[key] = totals
            policy.counts[key] = counts
        return policy

    @classmethod
    def from_policy(cls, policy, capacity: int = None):
        """
        The inverse: a `TabularPolicy` compacted into flat arrays.

        Raises rather than truncates if the policy holds data for a rank the key says is not in
        hand. That cannot happen from `learner.train` — actions are drawn from the legal plays,
        which are a subset of the hand — but compaction is exactly the kind of change that turns
        an impossible state into silent data loss, so it is checked rather than assumed.
        """
        from version_3.src.stage2_pegging.policy import encode_key

        table = cls(capacity or estimate_capacity(max(len(policy.totals) ** 2 // 490_000, 1)))
        for key, totals in policy.totals.items():
            counts = policy.counts[key]
            held = sorted(set(key.own_ranks))
            spilled = [rank for rank in range(NUM_RANKS)
                       if rank not in held and (totals[rank] or counts[rank])]
            if spilled:
                raise ValueError(f'{key} holds data for ranks {spilled} not in own_ranks')
            slot = table.slot(encode_key(key) + 1, insert=True)
            for column, rank in enumerate(held):
                table.totals[slot, column] = totals[rank]
                table.counts[slot, column] = counts[rank]
        return table

    def nbytes(self) -> int:
        return self.keys.nbytes + self.totals.nbytes + self.counts.nbytes
