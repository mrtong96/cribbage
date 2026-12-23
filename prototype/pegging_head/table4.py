"""
The tail value after four plies -- variant F, carrying each seat's own flush bit.

Same idea as `table.py` one window deeper, with the two simplifications that file names removed: the
flush bit is carried, and the go is modelled. The index is

    [value key][pone's (ranks, flush)][dealer's (ranks, flush)]

where a value key is `states.Value` -- the series, the count, whose turn, who laid last, whether a go
is outstanding, and how many cards each seat has left. Deliberately *not* which cards got there:
that changes what is reachable, not what the position is worth, and keeping the two apart saves the
table 31,825 duplicate rows.

**Only reachable cells are walked.** Of 1.17 billion gross cells, 490 million can actually be dealt
-- 41.8%. The rest are positions no deck can produce, and computing them would be most of the build.
They stay NaN, because zero is a legitimate pegging differential and a caller that read one by
accident should get an error rather than a plausible number.

**The flush skip.** `tail.touched` reports which seats acted anywhere at a key where the flush bit
changes the policy. If a seat's bit is unmarked, flipping it cannot change the value: the policy is
identical at every node that seat reaches, so the reachable set is identical, so the subtree is. Each
cell is walked once at `flush = (0, 0)` and copied to whichever of the other three combinations the
mark licenses. Measured over the trained policy, only 4.1% of flushable keys move at all.
"""
from __future__ import annotations

import time
from collections import defaultdict
from functools import lru_cache

import numpy as np

from prototype.endgame import baseline
from prototype.pegging_head import states, tail

VALUES = 'prototype/pegging_head/tail_after_four.npy'
LAYOUT = 'prototype/pegging_head/tail_after_four_layout.npz'


def trained(seat, hand, series, count, opp_left, flush, said_go):
    """`solved+pegging`, reading only the acting seat's own key."""
    return baseline.action_weights(seat, hand, series, count, opp_left, flush, said_go)


@lru_cache(maxsize=None)
def flush_moves(seat, hand, series, count, opp_left, said_go) -> bool:
    """Whether the trained policy plays differently at this key with the flush bit set."""
    if len(set(hand)) != len(hand):
        return False                       # a flushed seat cannot hold a repeated rank
    off = baseline.action_weights(seat, hand, series, count, opp_left, 0, said_go)
    on = baseline.action_weights(seat, hand, series, count, opp_left, 1, said_go)
    if off[0] != on[0]:
        return True
    return any(abs(a - b) > 1e-12 for a, b in zip(off[1], on[1]))


def plan(depth: int = 4, verbose: bool = False):
    """
    `(values, masks, offsets)` -- one row per value key, with what is reachable inside it.

    A value key can be arrived at by several routes; a cell is reachable if any of them reaches it,
    so the masks are unioned. Masks are packed to bits: at 43,764 keys a byte apiece would be 1.25 GB
    of bookkeeping for a 1.96 GB table.
    """
    grouped = defaultdict(list)
    for route in states.walk(depth):
        grouped[route.value.key()].append(route)

    keys, masks = [], []
    offsets = [0]
    for key, group in grouped.items():
        value = group[0].value
        mask = np.zeros(value.shape(), dtype=bool)
        for route in group:
            mask |= states.reachable(route.laid, route.blocked, value.left)
        states.reachable.cache_clear()
        live = int(mask.sum())
        if not live:
            continue
        keys.append(value)
        masks.append(np.packbits(mask.ravel()))
        offsets.append(offsets[-1] + live)
    if verbose:
        print(f'{len(keys):,} value keys, {offsets[-1]:,} reachable cells '
              f'({offsets[-1] * 4 / 1e9:.2f} GB)', flush=True)
    return keys, masks, np.array(offsets, dtype=np.int64)


def unpack(value: states.Value, packed: np.ndarray) -> np.ndarray:
    rows, cols = value.shape()
    return np.unpackbits(packed, count=rows * cols).astype(bool).reshape(rows, cols)


def fill(value: states.Value, mask: np.ndarray, policy, sensitive=flush_moves):
    """
    One value key's reachable cells, flat in row-major order. Returns `(cells, walked, copied)`.

    Only the `flush = (0, 0)` corner is walked outright. The mark that comes back says which of the
    other three combinations must share the number, and those are written without a second walk.
    """
    rows, cols = value.shape()
    mine_all = states.holdings(value.left[0])
    their_all = states.holdings(value.left[1])
    block = np.full((rows, cols), np.nan, dtype=np.float32)
    cache: dict = {}
    walked = copied = 0

    up = {ranks: i for i, (ranks, flag) in enumerate(mine_all) if flag}
    across = {ranks: j for j, (ranks, flag) in enumerate(their_all) if flag}
    plain_rows = [i for i, (_, flag) in enumerate(mine_all) if not flag]
    plain_cols = [j for j, (_, flag) in enumerate(their_all) if not flag]

    def walk(i, j):
        mine, theirs = mine_all[i], their_all[j]
        return tail.touched(mine[0], theirs[0], policy, series=value.series, count=value.count,
                            turn=value.turn, last=value.last, said_go=value.said_go,
                            flush=(mine[1], theirs[1]), cache=cache, sensitive=sensitive)

    for i in plain_rows:
        row = mask[i]
        for j in plain_cols:
            if not row[j]:
                continue
            got, mark = walk(i, j)
            block[i, j] = got
            walked += 1
            free_row = up.get(mine_all[i][0]) if not mark & 1 else None
            free_col = across.get(their_all[j][0]) if not mark & 2 else None
            for a, b in ((free_row, j), (i, free_col), (free_row, free_col)):
                if a is not None and b is not None and mask[a, b] and np.isnan(block[a, b]):
                    block[a, b] = got
                    copied += 1

    left = mask & np.isnan(block)
    for i, j in zip(*np.nonzero(left)):
        block[i, j] = walk(int(i), int(j))[0]
        walked += 1
    return block[mask], walked, copied


def build(depth: int = 4, policy=None, keys=None, masks=None, offsets=None,
          limit: int = None, verbose: bool = True):
    """The whole table, or the first `limit` value keys of it when profiling."""
    policy = trained if policy is None else policy
    if keys is None:
        keys, masks, offsets = plan(depth, verbose=verbose)
    stop = len(keys) if limit is None else min(limit, len(keys))
    values = np.full(int(offsets[stop]), np.nan, dtype=np.float32)

    started = time.perf_counter()
    walked = copied = 0
    for index in range(stop):
        value = keys[index]
        cells, did, took = fill(value, unpack(value, masks[index]), policy)
        values[offsets[index]:offsets[index + 1]] = cells
        walked += did
        copied += took
        if verbose and (index + 1) % 2000 == 0:
            done = time.perf_counter() - started
            share = float(offsets[index + 1]) / float(offsets[stop])
            print(f'  {index + 1:>6,}/{stop:,}  {done:>6.0f}s (eta {done / share - done:>6.0f}s)  '
                  f'walked {walked:>12,}  copied {copied:>12,} '
                  f'({copied / max(walked + copied, 1):.1%} skipped)', flush=True)
    return values, walked, copied


def load(path: str = VALUES, layout: str = LAYOUT):
    got = np.load(layout, allow_pickle=True)
    return np.load(path, mmap_mode='r'), got['offsets'], got['keys'], got['masks']


if __name__ == '__main__':
    keys, masks, offsets = plan(verbose=True)
    values, walked, copied = build(keys=keys, masks=masks, offsets=offsets)
    np.save(VALUES, values)
    np.savez(LAYOUT, offsets=offsets,
             keys=np.array([value.key() for value in keys], dtype=object),
             masks=np.array(masks, dtype=object))
    filled = np.isfinite(values)
    print(f'\n{filled.sum():,} of {values.size:,} reachable cells filled ({filled.mean():.1%})')
    print(f'walked {walked:,}, copied {copied:,} ({copied / (walked + copied):.1%} skipped)')
    print(f'value range {np.nanmin(values):+.2f} to {np.nanmax(values):+.2f}, '
          f'mean {np.nanmean(values):+.3f}')
