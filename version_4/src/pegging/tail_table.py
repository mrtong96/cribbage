"""
The compiled build of the tail table (DESIGN.md §18.5 V2, §15).

`tail.py` describes the same computation in Python and runs at about 17.5 microseconds a cell, which
is two and a half hours for the 490 million cells the table holds. This does the same work in tens
of seconds. It exists for that reason alone, and it is a **third** description of the play after
`rules/pegging.py` and `kernel.py`, so `tests/pegging/test_tail_table.py` holds it against
`tail.expected` cell for cell -- weighted toward the positions the go rule produces, because those
are the ones a transcription gets wrong.

**What makes it fast is memory layout, not cleverness.**

* **hands are int64.** Three nibbles, sorted, nibble 15 for absent, so dropping a card is a shift
  and a mask rather than a copy and a sort. That was two heap allocations on every branch.
* **the memo is a flat open-addressed table.** Keys, values and a generation stamp in preallocated
  arrays, sized per position; a new position bumps the generation instead of clearing, so the reset
  is O(1). The count is not stored in the key at all -- it is the pip sum of the series, and stays
  so across a reset because both go to zero together.
* **the policy table is compacted from its served form.** A walk needs *which card wins*, not what
  it won by, and the served key is 43 bits -- so a four-bit tie mask rides above it in the same
  int64. One array, one random access a node.
* **no `typed.List` is touched in the inner loop.** Every read of one bumps an atomic refcount on an
  object all threads share, which serialises them on a single cache line; the rows are passed as
  plain arrays with offsets instead.

**`kernel.score_lay` does not award the thirty-one.** `play_hand` adds `PER_THIRTY_ONE` itself, so a
walk that only called `score_lay` is two points light on every reset. That is not hypothetical: the
first version of this kernel ran 4.1x faster than the interpreted walk and was wrong by exactly two
points on 12% of cells, which is the kind of error a timing comparison never notices.
"""
from __future__ import annotations

import time

import numpy as np
from numba import get_thread_id, njit, prange, set_num_threads

from version_4.src.pegging import kernel, tail, window
from version_4.src.pegging.key import ABSENT, PILE_TAIL, _COUNT, _OWN
from version_4.src.rules.cards import RANKS
from version_4.src.rules.pegging import MAX_COUNT, PER_GO, PER_THIRTY_ONE

#: nibble marking an absent card, matching `key.ABSENT`
EMPTY = np.int64(ABSENT)

#: `tail.NEVER` as it sits in a nibble: the pone did not reach that many points on this line
NIBBLE_NEVER = 15

#: a seat holds at most three cards once the opening window is over. The memo key packs two hands,
#: eight series nibbles and six flag bits into 62 bits, and a fourth card a side would not fit.
SLOTS = 3

#: capacity of one lane's memo, a power of two. The widest position needs about 114,000 entries.
MEMO_BITS = 18

MIX = np.int64(-7046029254386353131)
PIPS = np.array(window.PIPS, dtype=np.int64)


# ------------------------------------------------------------------ the compacted policy table

def compact(table, bits: int = 23) -> np.ndarray:
    """
    The served table as one int64 array: key plus a four-bit tie mask over its legal cards.

    Reproduces `tail.served` term for term, and the two details that are easy to get wrong are the
    reason this is precomputed in Python rather than decoded in the kernel:

    * **the action index is the position among the distinct ranks *held*, ascending** -- not among
      the legal ones, so a hand that cannot play its lowest card still indexes past it;
    * an action the trainer never visited reads as value zero, not as absent, and ties split evenly.

    Both the hand and the count are already in the key, so the legal set is recoverable and the mask
    can be stored positionally over it.
    """
    live = np.flatnonzero(table.keys != -1)
    capacity = 1 << bits
    out = np.zeros(capacity, np.int64)
    mask_of_rank = int(np.int64(0xF))

    for row in live:
        packed = int(table.keys[row])
        count = (packed >> _COUNT) & 0x1F
        own = []
        for slot in range(4):
            rank = (packed >> (_OWN + 4 * slot)) & mask_of_rank
            if rank != ABSENT:
                own.append(rank)
        held = sorted(set(own))
        legal = [rank for rank in held if count + window.PIPS[rank] <= MAX_COUNT]
        if len(legal) < 2:
            continue                      # not a decision; the walk never asks

        learned = table.action_values(row)
        values = np.array([learned[held.index(rank)] for rank in legal])
        best = values >= values.max() - 1e-12
        tie = 0
        for index, flag in enumerate(best):
            if flag:
                tie |= 1 << index

        with np.errstate(over='ignore'):
            mixed = np.int64(packed) * MIX      # the wraparound is the hash, not an accident
        slot = int((mixed ^ (mixed >> 29)) & (capacity - 1))
        while out[slot] != 0:
            slot = (slot + 1) & (capacity - 1)
        out[slot] = np.int64(packed + 1) | (np.int64(tie) << 44)
    return out


@njit(cache=True, inline='always')
def _lookup(policy, key, legal_n):
    """The tie mask for `key`, or every legal card where the trainer never went (§2.3's 44%)."""
    mask = len(policy) - 1
    mixed = key * MIX
    slot = (mixed ^ (mixed >> 29)) & mask
    want = key + 1
    for _ in range(len(policy)):
        got = policy[slot]
        if got == 0:
            return (1 << legal_n) - 1
        if (got & 0xFFFFFFFFFFF) == want:
            return (got >> 44) & 0xF
        slot = (slot + 1) & mask
    return (1 << legal_n) - 1


# ------------------------------------------------------------------ int64 hands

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
    """Remove one card of `rank`, keeping absent cards at the top."""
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
def _find(mkeys, mstamps, generation, key):
    """Slot for `key`: non-negative if present, `~slot` of a free one if not."""
    mask = len(mkeys) - 1
    mixed = key * MIX
    slot = (mixed ^ (mixed >> 29)) & mask
    for _ in range(len(mkeys)):
        if mstamps[slot] != generation:
            return ~slot
        if mkeys[slot] == key:
            return slot
        slot = (slot + 1) & mask
    return ~slot                       # a full table would otherwise spin with no diagnostic


# ------------------------------------------------------------------ the walk

@njit
def _walk(mine, theirs, stack, depth, series_n, count, turn, last, said_go, flush0, flush1,
          policy, mkeys, mvals, mstamps, generation, own, totalling):
    series = stack[depth]
    key = _encode(mine, theirs, series, series_n, turn, last, said_go, flush0, flush1)
    at = _find(mkeys, mstamps, generation, key)
    if at >= 0:
        return mvals[at]

    mine_n = _held(mine)
    theirs_n = _held(theirs)
    if mine_n == 0 and theirs_n == 0:
        out = 0.0 if last < 0 else (PER_GO if (totalling or last == 0) else -PER_GO)
        _store(mkeys, mvals, mstamps, generation, key, out)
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
                        flush0, flush1, policy, mkeys, mvals, mstamps, generation, own, totalling)
        else:
            award = 0.0 if last < 0 else (PER_GO if (totalling or last == 0) else -PER_GO)
            opener = turn if last < 0 else (1 - last if (mine_n if last == 1 else theirs_n) > 0
                                            else last)
            out = award + _walk(mine, theirs, stack, depth + 1, 0, 0, opener, -1, 0,
                                flush0, flush1, policy, mkeys, mvals, mstamps, generation, own, totalling)
        _store(mkeys, mvals, mstamps, generation, key, out)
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

    if legal_n == 1:
        w0, w1, w2 = 1.0, 0.0, 0.0
    else:
        picked = _lookup(policy, packed, legal_n)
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
        scored = kernel.score_lay(series, series_n + 1, total)
        if total == MAX_COUNT:
            scored += PER_THIRTY_ONE          # `score_lay` leaves this to its caller
        # the only difference between the two tables: one seat's points count against the
        # other's, or both count together (§18.6 W3)
        signed = scored if (totalling or turn == 0) else -scored

        nxt_mine = _drop(mine, rank) if turn == 0 else mine
        nxt_theirs = theirs if turn == 0 else _drop(theirs, rank)

        if total == MAX_COUNT:
            left_mine = _held(nxt_mine)
            left_theirs = _held(nxt_theirs)
            if left_mine == 0 and left_theirs == 0:
                rest = 0.0
            else:
                opener = 1 - turn if (left_theirs if turn == 0 else left_mine) > 0 else turn
                rest = _walk(nxt_mine, nxt_theirs, stack, depth + 1, 0, 0, opener, -1, 0,
                             flush0, flush1, policy, mkeys, mvals, mstamps, generation, own, totalling)
        else:
            for slot in range(series_n + 1):
                stack[depth + 1, slot] = series[slot]
            rest = _walk(nxt_mine, nxt_theirs, stack, depth + 1, series_n + 1, total,
                         1 - turn, turn, said_go, flush0, flush1, policy,
                         mkeys, mvals, mstamps, generation, own, totalling)
        out += chance * (signed + rest)

    _store(mkeys, mvals, mstamps, generation, key, out)
    return out


@njit(inline='always')
def _store(mkeys, mvals, mstamps, generation, key, value):
    """Write after the recursion, which may have reused the slot the lookup found."""
    at = _find(mkeys, mstamps, generation, key)
    slot = at if at >= 0 else ~at
    mkeys[slot] = key
    mvals[slot] = value
    mstamps[slot] = generation


@njit(parallel=True)
def sweep(starts, hands_m, hands_t, flush_m, flush_t, masks, base, base_n, count, turn,
          last, said_go, policy, out, mkeys, mvals, mstamps, stacks, owns, era, caps,
          totalling):
    """
    Every position in the batch, wide.

    The lane is `get_thread_id()`, never the loop index: `prange` hands out contiguous chunks, so
    keying a per-thread memo off the iteration would let two threads share one table.
    """
    for k in prange(len(starts)):
        lane = get_thread_id()
        stack = stacks[lane]
        generation = era + np.int64(k) + 1
        cap = caps[k]
        lane_keys = mkeys[lane][:cap]
        lane_vals = mvals[lane][:cap]
        lane_stamps = mstamps[lane][:cap]
        # hoisted: every read of one of these inside the loops is a refcount on a shared object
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
        rows = np.int64(mk.shape[0])
        cols = np.int64(mk.shape[1])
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
                                mine_flush, ft[j], policy, lane_keys, lane_vals, lane_stamps,
                                generation, owns[lane], totalling)
                at += 1


def as_hands(left: int):
    """`window.holdings(left)` packed into int64s, with the flush bit alongside."""
    got = window.holdings(left)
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


def build(layout: tail.Layout, table, batch: int = 4_000, lanes: int = 16, threads: int = 12,
          verbose: bool = True, totalling: bool = False) -> np.ndarray:
    """
    Fill `layout` from the served `table`.

    Batched over positions because the masks are what cost memory: packed they are 150 MB, but the
    kernel needs them unpacked and 43,763 blocks of 169 by 169 booleans is 1.25 GB.

    Args:
        totalling: sum both seats' points instead of differencing them (§18.6 W3). The differential
            answers "how far ahead did the pone come out", which is all an EV objective needs; `W`
            needs the pair, and `(total + differential) / 2` is the pone's half of it. Two passes
            rather than one array of pairs, so **the differential table is unchanged** and the
            identity that checks the second one is free.
    """
    from numba.typed import List

    assert all(max(value.left) <= SLOTS for value in layout.values), \
        'a seat holds more than the memo key packs; the window is too shallow for this kernel'

    policy = compact(table)
    if verbose:
        print(f'policy table {policy.nbytes / 1e6:.0f} MB, '
              f'{int((policy != 0).sum()):,} decisions', flush=True)

    shapes: dict = {}

    def hands(left):
        if left not in shapes:
            shapes[left] = as_hands(left)
        return shapes[left]

    values = np.empty(layout.total, np.float32)
    capacity = 1 << MEMO_BITS
    memo = (np.zeros((lanes, capacity), np.int64), np.zeros((lanes, capacity), np.float64),
            np.zeros((lanes, capacity), np.int64),
            np.full((lanes, 10, 8), EMPTY, np.int64), np.zeros((lanes, 10, 4), np.int64))
    set_num_threads(threads)
    era = np.int64(0)
    started = time.perf_counter()

    for lo in range(0, len(layout), batch):
        hi = min(lo + batch, len(layout))
        hands_m, hands_t, flush_m, flush_t, masks, base = [], [], [], [], [], []
        base_n, count, turn, last, said_go, starts = [], [], [], [], [], []
        for index in range(lo, hi):
            value = layout.values[index]
            hm, fm = hands(value.left[0])
            ht, ft = hands(value.left[1])
            row = np.full(8, EMPTY, np.int64)
            for slot, rank in enumerate(value.series):
                row[slot] = rank
            hands_m.append(hm); hands_t.append(ht); flush_m.append(fm); flush_t.append(ft)
            masks.append(layout.mask(index))
            base.append(row); base_n.append(len(value.series))
            count.append(value.count); turn.append(value.turn); last.append(value.last)
            said_go.append(value.said_go)
            starts.append(int(layout.offsets[index] - layout.offsets[lo]))
        span = int(layout.offsets[hi] - layout.offsets[lo])
        # about 4.2 memo entries a cell, measured; twice that keeps open addressing under half load
        caps = np.array([max(1 << 12, min(capacity, 1 << int(np.ceil(np.log2(8.4 * n + 2)))))
                         for n in np.diff(np.append(starts, span))], dtype=np.int64)
        out = np.empty(span, np.float32)
        era += (hi - lo) + 1
        sweep(np.array(starts), List(hands_m), List(hands_t), List(flush_m), List(flush_t),
              List(masks), List(base), np.array(base_n), np.array(count), np.array(turn),
              np.array(last), np.array(said_go), policy, out, *memo, era, caps, totalling)
        values[layout.offsets[lo]:layout.offsets[hi]] = out
        if verbose:
            done = time.perf_counter() - started
            share = float(layout.offsets[hi]) / layout.total
            print(f'  {hi:>6,}/{len(layout):,}  {done:>6.0f}s (eta {done / share - done:>5.0f}s)',
                  flush=True)
    return values


@njit(cache=True)
def _line(mine, theirs, series, base_n, count, turn, last, said_go, flush0, flush1,
          policy, own, reach):
    """
    Follow one cell's modal line and pack `f(1..reach)` into a `uint16`, four bits each.

    No memo and no recursion, unlike `_walk`: a line is one path of at most eight awards, so there
    are no subgames to share. What it costs is a short loop a cell rather than a tree a row.

    Ties take the lowest rank. A tail cell branches only where the served table ties (1.04 outcomes
    a cell), so this is a tie-break rather than a choice -- named in `tail.schedule`, and the same
    approximation the pair already makes.
    """
    pone = 0
    dealer = 0
    out = np.int64(0)
    for slot in range(reach):
        out |= np.int64(NIBBLE_NEVER) << np.int64(4 * slot)

    series_n = base_n
    for _step in range(24):
        mine_n = _held(mine)
        theirs_n = _held(theirs)
        if mine_n == 0 and theirs_n == 0:
            if last == 0:
                was = pone
                pone += PER_GO
                out = _mark(out, was, pone, dealer, reach)
            elif last == 1:
                dealer += PER_GO
            break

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
                turn = 1 - turn
                said_go = 1
                continue
            if last == 0:
                was = pone
                pone += PER_GO
                out = _mark(out, was, pone, dealer, reach)
            elif last == 1:
                dealer += PER_GO
            if mine_n == 0 and theirs_n == 0:
                break
            if last >= 0 and (theirs_n if last == 0 else mine_n) > 0:
                turn = 1 - last
            series_n = 0
            count = 0
            last = -1
            said_go = 0
            continue

        for slot in range(acting_n):
            own[slot] = _nib(acting, slot)
        packed = kernel.pack(np.int64(turn), np.int64(count), own, np.int64(acting_n),
                             series, np.int64(series_n), np.int64(other_n), np.int64(said_go),
                             np.int64(flush0 if turn == 0 else flush1))

        chosen = np.int64(-1)
        legal_n = 0
        seen0 = np.int64(-1)
        seen1 = np.int64(-1)
        seen2 = np.int64(-1)
        for slot in range(SLOTS):
            rank = _nib(acting, slot)
            if rank == EMPTY or count + PIPS[rank] > MAX_COUNT:
                continue
            if rank == seen0 or rank == seen1 or rank == seen2:
                continue
            if legal_n == 0:
                seen0 = rank
            elif legal_n == 1:
                seen1 = rank
            else:
                seen2 = rank
            legal_n += 1
        if legal_n == 1:
            chosen = seen0
        else:
            picked = _lookup(policy, packed, legal_n)
            for index in range(legal_n):
                if (picked >> index) & 1:
                    chosen = seen0 if index == 0 else (seen1 if index == 1 else seen2)
                    break
            if chosen < 0:
                chosen = seen0

        series[series_n] = chosen
        total = count + PIPS[chosen]
        scored = kernel.score_lay(series, series_n + 1, total)
        if total == MAX_COUNT:
            scored += PER_THIRTY_ONE
        if turn == 0:
            was = pone
            pone += scored
            out = _mark(out, was, pone, dealer, reach)
        else:
            dealer += scored

        if turn == 0:
            mine = _drop(mine, chosen)
        else:
            theirs = _drop(theirs, chosen)

        if total == MAX_COUNT:
            if _held(mine) == 0 and _held(theirs) == 0:
                break
            if (_held(theirs) if turn == 0 else _held(mine)) > 0:
                turn = 1 - turn
            series_n = 0
            count = 0
            last = -1
            said_go = 0
        else:
            series_n += 1
            count = total
            last = turn
            turn = 1 - turn
    return out


@njit(inline='always')
def _mark(out, was, now, dealer, reach):
    """Record the dealer's total at each pone threshold this award just carried past."""
    high = now if now < reach else reach
    for got in range(was + 1, high + 1):
        shift = np.int64(4 * (got - 1))
        if ((out >> shift) & np.int64(0xF)) == np.int64(NIBBLE_NEVER):
            keep = dealer if dealer < NIBBLE_NEVER else NIBBLE_NEVER - 1
            out &= ~(np.int64(0xF) << shift)
            out |= np.int64(keep) << shift
    return out


@njit(parallel=True)
def order_sweep(starts, hands_m, hands_t, flush_m, flush_t, masks, base, base_n, count, turn,
                last, said_go, policy, out, stacks, owns, reach):
    """Every cell in the batch, walked once for its ordering (§18.6 W8)."""
    for k in prange(len(starts)):
        lane = get_thread_id()
        series = stacks[lane]
        own = owns[lane]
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
        rows = np.int64(mk.shape[0])
        cols = np.int64(mk.shape[1])
        at = starts[k]
        for i in range(rows):
            mine = hm[i]
            mine_flush = fm[i]
            for j in range(cols):
                if not mk[i, j]:
                    continue
                for slot in range(8):
                    series[slot] = row[slot] if slot < n_base else EMPTY
                out[at] = _line(mine, ht[j], series, n_base, k_count, k_turn, k_last, k_go,
                                mine_flush, ft[j], policy, own, reach)
                at += 1


def build_order(layout: tail.Layout, table, batch: int = 4_000, lanes: int = 16,
                threads: int = 12, verbose: bool = True, reach: int = None) -> np.ndarray:
    """
    The ordering companion: `f(1..reach)` a cell, four bits each, in a `uint16`.

    Third and last of the tail's tables. The differential answers "how far ahead"; the total turns
    that into a pair; this answers **which point landed first**, which is what decides a board near
    the target and what neither of the others can say.
    """
    from numba.typed import List

    reach = tail.REACH if reach is None else reach
    policy = compact(table)
    shapes: dict = {}

    def hands(left):
        if left not in shapes:
            shapes[left] = as_hands(left)
        return shapes[left]

    values = np.empty(layout.total, np.uint16)
    memo = (np.full((lanes, 8), EMPTY, np.int64), np.zeros((lanes, 4), np.int64))
    set_num_threads(threads)
    started = time.perf_counter()

    for lo in range(0, len(layout), batch):
        hi = min(lo + batch, len(layout))
        hands_m, hands_t, flush_m, flush_t, masks, base = [], [], [], [], [], []
        base_n, count, turn, last, said_go, starts = [], [], [], [], [], []
        for index in range(lo, hi):
            value = layout.values[index]
            hm, fm = hands(value.left[0])
            ht, ft = hands(value.left[1])
            row = np.full(8, EMPTY, np.int64)
            for slot, rank in enumerate(value.series):
                row[slot] = rank
            hands_m.append(hm); hands_t.append(ht); flush_m.append(fm); flush_t.append(ft)
            masks.append(layout.mask(index))
            base.append(row); base_n.append(len(value.series))
            count.append(value.count); turn.append(value.turn); last.append(value.last)
            said_go.append(value.said_go)
            starts.append(int(layout.offsets[index] - layout.offsets[lo]))
        span = int(layout.offsets[hi] - layout.offsets[lo])
        out = np.empty(span, np.uint16)
        order_sweep(np.array(starts), List(hands_m), List(hands_t), List(flush_m), List(flush_t),
                    List(masks), List(base), np.array(base_n), np.array(count), np.array(turn),
                    np.array(last), np.array(said_go), policy, out, *memo, reach)
        values[layout.offsets[lo]:layout.offsets[hi]] = out
        if verbose:
            done = time.perf_counter() - started
            share = float(layout.offsets[hi]) / layout.total
            print(f'  {hi:>6,}/{len(layout):,}  {done:>6.0f}s (eta {done / share - done:>5.0f}s)',
                  flush=True)
    return values
