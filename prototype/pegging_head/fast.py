"""
The compiled tail walk (Sec 7.4's exception, guarded the way Sec 7.4 requires).

`table4.build` describes the same computation in Python and runs at 9.2 us a cell -- 75 minutes for
the 4-ply table. This runs at 0.072 us a cell, 35 seconds, and exists for that reason alone. It is a
*third* description of the pegging rules, after `rules/pegging.py` and `pegging/kernel.py`, so
`test_fast.py` holds it against `tail.expected` cell for cell on a sample weighted toward the states
the go rule produces. That test is the only thing standing between a fast table and a fast wrong one,
and it has already earned its place: the first version called `kernel.score_lay` without adding the
thirty-one, which `play_hand` awards separately (`kernel.py:322`), and was two points light on every
reset -- worst error exactly 2.0000 on 12% of cells, while running 4.1x faster.

**The policy is not re-derived.** `kernel.pack`, `kernel.probe` and `kernel.score_lay` are already
njit, so `solved+pegging` is the same machine code here as in the interpreted walk. What changed is
everything around it:

* **hands are int64.** Three nibbles, sorted, nibble 15 for absent, so dropping a card is a shift
  and a mask rather than a copy and a sort -- two heap allocations a branch, gone.
* **the memo is a flat open-addressed table.** Keys, values and a generation stamp in preallocated
  arrays, sized per value key; a new key bumps the generation instead of clearing, so the reset is
  O(1). It is also sliced to about twice what the key needs, because the median key wants 23,000
  entries and the widest 114,000, and a one-size table leaves every thread walking six megabytes.
* **the policy table is compacted from 671 MB to 67 MB.** The walk needs *which* action wins, not
  the values it won by, and the key is 43 bits -- so a tie mask per legal-action count rides above
  it in the same int64. One array, one random access a node.
* **`typed.List` reads are hoisted out of the inner loops.** Each one bumps an atomic refcount on an
  object every thread shares: one cache line, written from every core. This was worth more than all
  the rest -- it took scaling from 0.4x (anti-scaling) to 8.0x.

**Parallelism.** `sweep_many` splits one table build with `prange` (5.2x on twelve threads);
`sweep_range` is `nogil` and single-threaded, so N of them run as N independent solvers (8.0x on
fourteen). Independent instances win because value keys hold between 5,836 and 28,561 reachable
cells, so static chunking leaves threads idle. The live set at fourteen instances is 89 MB -- 67 MB
of shared read-only policy table plus about 1.6 MB of private memo apiece -- so core count binds,
not cache.
"""
import time

import numpy as np
from numba import get_thread_id, njit, prange, set_num_threads
from numba.typed import List

from prototype.endgame import baseline
from prototype.pegging_head import states, table4
from version_4.src.pegging import kernel

MAX_COUNT = kernel.MAX_COUNT
PIPS = np.array([min(order + 1, 10) for order in range(13)], dtype=np.int64)
EMPTY = np.int64(15)
SLOTS = 3                      # a seat holds at most three cards once four are down
PER_GO = 1
MEMO_BITS = 18       # 262,144 slots: the widest key needs ~114k entries, so 43% loaded
MIX = np.int64(-7046029254386353131)


@njit(inline='always')
def _nib(hand, slot):
    return (hand >> (4 * slot)) & 0xF


@njit(inline='always')
def _held(hand):
    got = 0
    for slot in range(SLOTS):
        if _nib(hand, slot) != EMPTY:
            got += 1
    return got


@njit(inline='always')
def _drop(hand, rank):
    """Remove one card of `rank`, keeping the nibbles sorted with absent cards at the top."""
    for slot in range(SLOTS):
        if _nib(hand, slot) == rank:
            low = hand & ((np.int64(1) << (4 * slot)) - 1)
            high = (hand >> (4 * (slot + 1))) << (4 * slot)
            keep = (low | high) & ((np.int64(1) << (4 * (SLOTS - 1))) - 1)
            return keep | (EMPTY << (4 * (SLOTS - 1)))
    return hand


@njit(inline='always')
def _encode(mine, theirs, series, series_n, turn, last, said_go, flush0, flush1):
    packed = mine | (theirs << 12)
    for slot in range(8):
        rank = series[slot] if slot < series_n else EMPTY
        packed |= (rank & 0xF) << (24 + 4 * slot)
    packed |= np.int64(turn & 1) << 56
    packed |= np.int64((last + 1) & 3) << 57
    packed |= np.int64(said_go & 1) << 59
    packed |= np.int64(flush0 & 1) << 60
    packed |= np.int64(flush1 & 1) << 61
    return packed


@njit(inline='always')
def _lookup(ctable, key, legal_n):
    """The tie mask for `key`, or every legal action when the trainer never visited it."""
    mask = len(ctable) - 1
    mixed = key * MIX
    slot = (mixed ^ (mixed >> 29)) & mask
    want = key + 1
    for _ in range(len(ctable)):
        got = ctable[slot]
        if got == 0:
            return (1 << legal_n) - 1               # absent reads as unknown: spread the weight
        if (got & 0xFFFFFFFFFFF) == want:
            return (got >> (44 + 4 * (legal_n - 1))) & 0xF
        slot = (slot + 1) & mask
    return (1 << legal_n) - 1


@njit(inline='always')
def _find(mkeys, mstamps, generation, key):
    """Slot for `key`: non-negative if present, `~slot` of the free slot if not."""
    mask = len(mkeys) - 1
    mixed = key * MIX
    slot = (mixed ^ (mixed >> 29)) & mask
    for _ in range(len(mkeys)):
        if mstamps[slot] != generation:
            return ~slot
        if mkeys[slot] == key:
            return slot
        slot = (slot + 1) & mask
    return ~slot                        # a full table would otherwise spin with no diagnostic


@njit
def _walk(mine, theirs, stack, depth, series_n, count, turn, last, said_go, flush0, flush1,
          ctable, mkeys, mvals, mstamps, generation, own):
    series = stack[depth]
    key = _encode(mine, theirs, series, series_n, turn, last, said_go, flush0, flush1)
    at = _find(mkeys, mstamps, generation, key)
    if at >= 0:
        return mvals[at]
    free = ~at

    mine_n = _held(mine)
    theirs_n = _held(theirs)
    if mine_n == 0 and theirs_n == 0:
        out = 0.0 if last < 0 else (PER_GO if last == 0 else -PER_GO)
        mkeys[free] = key
        mvals[free] = out
        mstamps[free] = generation
        return out

    acting = mine if turn == 0 else theirs
    other = theirs if turn == 0 else mine
    acting_n = mine_n if turn == 0 else theirs_n
    other_n = theirs_n if turn == 0 else mine_n

    playable = 0
    for slot in range(SLOTS):
        rank = _nib(acting, slot)
        if rank != EMPTY and count + PIPS[rank] <= MAX_COUNT:
            playable += 1

    if playable == 0:
        theirs_playable = 0
        for slot in range(SLOTS):
            rank = _nib(other, slot)
            if rank != EMPTY and count + PIPS[rank] <= MAX_COUNT:
                theirs_playable += 1
        if theirs_playable > 0:
            out = _walk(mine, theirs, stack, depth, series_n, count, 1 - turn, last, 1,
                        flush0, flush1, ctable, mkeys, mvals, mstamps,
                        generation, own)
        else:
            award = 0.0 if last < 0 else (PER_GO if last == 0 else -PER_GO)
            nxt = turn if last < 0 else (1 - last if (mine_n if last == 1 else theirs_n) > 0
                                         else last)
            out = award + _walk(mine, theirs, stack, depth + 1, 0, 0, nxt, -1, 0,
                                flush0, flush1, ctable, mkeys, mvals, mstamps,
                                generation, own)
        # the recursion may have reused this slot for a different key, so look it up again
        at = _find(mkeys, mstamps, generation, key)
        free = at if at >= 0 else ~at
        mkeys[free] = key
        mvals[free] = out
        mstamps[free] = generation
        return out

    for slot in range(acting_n):
        own[depth, slot] = _nib(acting, slot)
    packed = kernel.pack(np.int64(turn), np.int64(count), own[depth], np.int64(acting_n),
                         series, np.int64(series_n), np.int64(other_n), np.int64(said_go),
                         np.int64(flush0 if turn == 0 else flush1))

    legal0 = np.int64(-1)
    legal1 = np.int64(-1)
    legal2 = np.int64(-1)
    legal_n = 0
    for slot in range(SLOTS):
        rank = _nib(acting, slot)
        if rank == EMPTY or count + PIPS[rank] > MAX_COUNT:
            continue
        if rank == legal0 or rank == legal1 or rank == legal2:
            continue
        if legal_n == 0:
            legal0 = rank
        elif legal_n == 1:
            legal1 = rank
        else:
            legal2 = rank
        legal_n += 1

    w0 = w1 = w2 = 0.0
    if legal_n == 1:
        w0 = 1.0
    else:
        picked = _lookup(ctable, packed, legal_n)
        share = 0
        for index in range(legal_n):
            if (picked >> index) & 1:
                share += 1
        even = 1.0 / share
        w0 = even if (picked & 1) else 0.0
        w1 = even if ((picked >> 1) & 1) else 0.0
        w2 = even if ((picked >> 2) & 1) else 0.0

    out = 0.0
    for index in range(legal_n):
        if index == 0:
            chance, rank = w0, legal0
        elif index == 1:
            chance, rank = w1, legal1
        else:
            chance, rank = w2, legal2
        if chance <= 0.0:
            continue
        series[series_n] = rank
        total = count + PIPS[rank]
        # `score_lay` leaves the thirty-one to its caller (kernel.py:322)
        scored = kernel.score_lay(series, series_n + 1, total)
        if total == MAX_COUNT:
            scored += 2
        signed = scored if turn == 0 else -scored

        nxt_mine = _drop(mine, rank) if turn == 0 else mine
        nxt_theirs = theirs if turn == 0 else _drop(theirs, rank)

        if total == MAX_COUNT:
            left_mine = _held(nxt_mine)
            left_theirs = _held(nxt_theirs)
            if left_mine == 0 and left_theirs == 0:
                rest = 0.0
            else:
                nxt = 1 - turn if (left_theirs if turn == 0 else left_mine) > 0 else turn
                rest = _walk(nxt_mine, nxt_theirs, stack, depth + 1, 0, 0, nxt, -1, 0,
                             flush0, flush1, ctable, mkeys, mvals, mstamps,
                             generation, own)
        else:
            for slot in range(series_n + 1):
                stack[depth + 1, slot] = series[slot]
            rest = _walk(nxt_mine, nxt_theirs, stack, depth + 1, series_n + 1, total,
                         1 - turn, turn, said_go, flush0, flush1, ctable,
                         mkeys, mvals, mstamps, generation, own)
        out += chance * (signed + rest)

    at = _find(mkeys, mstamps, generation, key)
    free = at if at >= 0 else ~at
    mkeys[free] = key
    mvals[free] = out
    mstamps[free] = generation
    return out


@njit(parallel=True)
def sweep_many(starts, hands_m, hands_t, flush_m, flush_t, masks, base, base_n, count, turn,
               last, said_go, ctable, out, mkeys, mvals, mstamps, stacks, owns, era, caps):
    """
    Every value key, wide.

    The lane is `get_thread_id()`, not `k % threads`: prange hands out contiguous chunks, so keying
    the memo off the loop index lets two threads share one table and quietly corrupt each other.

    `era` makes the generation stamps unique across *calls* as well as keys. Without it a second
    call would find its own stale entries still stamped valid, since the arrays are now allocated
    once outside and reused.

    `caps` sizes each key's slice of the lane. The median key needs about 23,000 memo entries and
    the widest about 114,000, so a one-size table would keep every thread randomly walking six
    megabytes and thrashing a shared L3. Slicing to twice what the key needs keeps most of them
    inside cache.
    """
    for k in prange(len(starts)):
        lane = get_thread_id()
        stack = stacks[lane]
        generation = era + np.int64(k) + 1
        cap = caps[k]
        lane_keys = mkeys[lane][:cap]
        lane_vals = mvals[lane][:cap]
        lane_stamps = mstamps[lane][:cap]
        mk = masks[k]
        hm = hands_m[k]
        ht = hands_t[k]
        fm = flush_m[k]
        ft = flush_t[k]
        row = base[k]
        n_base = base_n[k]
        k_count = count[k]
        k_turn = turn[k]
        k_last = last[k]
        k_go = said_go[k]
        rows, cols = mk.shape
        at = starts[k]
        for i in range(rows):
            mine = hm[i]
            mine_flush = fm[i]
            for j in range(cols):
                if not mk[i, j]:
                    continue
                for slot in range(8):
                    stack[0, slot] = row[slot] if slot < n_base else EMPTY
                out[at] = _walk(mine, ht[j], stack, 0, n_base, k_count, k_turn, k_last, k_go,
                                mine_flush, ft[j], ctable, lane_keys, lane_vals, lane_stamps,
                                generation, owns[lane])
                at += 1


@njit(nogil=True)
def sweep_range(lo, hi, starts, hands_m, hands_t, flush_m, flush_t, masks, base, base_n, count,
                turn, last, said_go, ctable, out, mkeys, mvals, mstamps, stack, own, era, caps):
    """One solver's worth of work on one thread. njit releases the GIL, so N of these run wide."""
    for k in range(lo, hi):
        generation = era + np.int64(k) + 1
        cap = caps[k]
        lane_keys = mkeys[:cap]
        lane_vals = mvals[:cap]
        lane_stamps = mstamps[:cap]
        # every `masks[k]` inside the loops is a typed.List getitem, and each one bumps a refcount
        # on an object all the threads share -- one cache line, atomically written from every core.
        # Hoisting them is the difference between scaling and anti-scaling.
        mk = masks[k]
        hm = hands_m[k]
        ht = hands_t[k]
        fm = flush_m[k]
        ft = flush_t[k]
        row = base[k]
        n_base = base_n[k]
        k_count = count[k]
        k_turn = turn[k]
        k_last = last[k]
        k_go = said_go[k]
        rows, cols = mk.shape
        at = starts[k]
        for slot in range(8):
            stack[0, slot] = row[slot] if slot < n_base else EMPTY
        for i in range(rows):
            mine = hm[i]
            mine_flush = fm[i]
            for j in range(cols):
                if not mk[i, j]:
                    continue
                for slot in range(8):
                    stack[0, slot] = row[slot] if slot < n_base else EMPTY
                out[at] = _walk(mine, ht[j], stack, 0, n_base, k_count, k_turn, k_last, k_go,
                                mine_flush, ft[j], ctable, lane_keys, lane_vals, lane_stamps,
                                generation, own)
                at += 1


def compact(bits=23):
    """
    The trained table as one int64 array: key plus a tie mask for each legal-action count.

    Reproduces `baseline._weights` term for term -- an action with no visits reads as value zero,
    not as absent, and the maximum is taken over the first `legal_n` columns only.
    """
    held = baseline.table()
    live = np.flatnonzero(held.keys != -1)
    capacity = 1 << bits
    table = np.zeros(capacity, np.int64)

    values = held.values[live].astype(np.float64)
    counts = held.counts[live]
    weights = np.where(counts > 0, values / np.maximum(counts, 1), 0.0)
    masks = np.zeros(len(live), np.int64)
    for legal_n in range(1, 5):
        head = weights[:, :legal_n]
        best = head.max(axis=1, keepdims=True)
        tied = (head >= best - 1e-12).astype(np.int64)
        nibble = np.zeros(len(live), np.int64)
        for index in range(legal_n):
            nibble |= tied[:, index] << index
        masks |= nibble << (4 * (legal_n - 1))

    mix = np.int64(MIX)
    for row, slot_key in enumerate(held.keys[live]):
        # the wraparound is the hash, not an accident -- it has to match what numba computes
        with np.errstate(over='ignore'):
            mixed = np.int64(slot_key) * mix
        slot = int((mixed ^ (mixed >> 29)) & (capacity - 1))
        while table[slot] != 0:
            slot = (slot + 1) & (capacity - 1)
        table[slot] = np.int64(slot_key + 1) | (masks[row] << 44)
    return table


def as_hands(left):
    """Every holding for `left` cards, packed into an int64, plus its flush bit."""
    got = states.holdings(left)
    packed = np.zeros(len(got), np.int64)
    flush = np.zeros(len(got), np.int64)
    for index, (ranks, flag) in enumerate(got):
        hand = np.int64(0)
        ordered = sorted(ranks) + [int(EMPTY)] * (SLOTS - len(ranks))
        for slot, rank in enumerate(ordered):
            hand |= np.int64(rank) << (4 * slot)
        packed[index] = hand
        flush[index] = flag
    return packed, flush




def build(batch: int = 4_000, lanes: int = 16, threads: int = 12, verbose: bool = True):
    """
    The variant-F table, in the ragged reachable-cell layout `table4.load` expects.

    Batched over value keys, because the masks are what cost memory: packed they are 150 MB, but the
    kernel needs them unpacked and 43,763 blocks of 169x169 booleans is 1.25 GB.
    """
    keys, packed, offsets = table4.plan(verbose=verbose)
    total = int(offsets[-1])
    ctable = compact()
    if verbose:
        print(f'policy table {ctable.nbytes / 1e6:.0f} MB', flush=True)

    shapes: dict = {}

    def hands(left):
        if left not in shapes:
            shapes[left] = as_hands(left)
        return shapes[left]

    values = np.empty(total, np.float32)
    capacity = 1 << MEMO_BITS
    memo = (np.zeros((lanes, capacity), np.int64), np.zeros((lanes, capacity), np.float64),
            np.zeros((lanes, capacity), np.int64),
            np.full((lanes, 10, 8), EMPTY, np.int64), np.zeros((lanes, 10, 4), np.int64))
    set_num_threads(threads)
    era = np.int64(0)
    started = time.perf_counter()

    for lo in range(0, len(keys), batch):
        hi = min(lo + batch, len(keys))
        hands_m, hands_t, flush_m, flush_t, masks, base = [], [], [], [], [], []
        base_n, count, turn, last, said_go, starts = [], [], [], [], [], []
        for index in range(lo, hi):
            value = keys[index]
            hm, fm = hands(value.left[0])
            ht, ft = hands(value.left[1])
            row = np.full(8, EMPTY, np.int64)
            for slot, rank in enumerate(value.series):
                row[slot] = rank
            hands_m.append(hm); hands_t.append(ht); flush_m.append(fm); flush_t.append(ft)
            masks.append(table4.unpack(value, packed[index]))
            base.append(row); base_n.append(len(value.series))
            count.append(value.count); turn.append(value.turn); last.append(value.last)
            said_go.append(value.said_go)
            starts.append(int(offsets[index] - offsets[lo]))
        span = int(offsets[hi] - offsets[lo])
        caps = np.array([max(1 << 12, min(1 << 18, 1 << int(np.ceil(np.log2(8.4 * n + 2)))))
                         for n in np.diff(np.append(starts, span))], dtype=np.int64)
        out = np.empty(span, np.float32)
        era += (hi - lo) + 1
        sweep_many(np.array(starts), List(hands_m), List(hands_t), List(flush_m), List(flush_t),
                   List(masks), List(base), np.array(base_n), np.array(count), np.array(turn),
                   np.array(last), np.array(said_go), ctable, out, *memo, era, caps)
        values[offsets[lo]:offsets[hi]] = out
        if verbose:
            done = time.perf_counter() - started
            share = float(offsets[hi]) / total
            print(f'  {hi:>6,}/{len(keys):,}  {done:>6.0f}s (eta {done / share - done:>5.0f}s)',
                  flush=True)
    return keys, packed, offsets, values


def save(keys, packed, offsets, values):
    np.save(table4.VALUES, values)
    np.savez(table4.LAYOUT, offsets=offsets,
             keys=np.array([value.key() for value in keys], dtype=object),
             masks=np.array(packed, dtype=object))


if __name__ == '__main__':
    started = time.perf_counter()
    got = build()
    save(*got)
    values = got[3]
    print(f'\nbuilt and saved in {time.perf_counter() - started:.0f}s')
    print(f'{values.size:,} cells, {np.isfinite(values).mean():.2%} finite, '
          f'range {values.min():+.2f} to {values.max():+.2f}, mean {values.mean():+.4f}')
