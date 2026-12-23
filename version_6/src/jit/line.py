"""
A play's awards as one packed sequence, and where that sequence leaves the board (§4.3i, §5.6).

**The order is what a pair cannot say.** Two awards summed cannot name who reached the target
first, and §5.3 decides a hand near the target by exactly that. A pair is also the one thing a
`paid`-free tabulate cannot truncate at a crossing, because where it truncates depends on the
board -- a sequence can, which is why the tabulate stores one.

**The packing**: a byte an award, the seat in the high bit and the points in the rest, earliest
award in the lowest byte, a zero byte ending it. So a whole line is one `int64` that compares,
sorts and hashes as a value, which is what lets a tabulate hold an *index* into a few thousand
distinct lines in the same two bytes a score pair used.

**Why this is its own module and not part of a kernel.** Three callers need to speak about the
order of a play's awards and only one of them is the ply-5 leaf sweep: `model/window.py` packs
one off the public record as it builds the window, `model/ply6.py` packs one as it walks the
readable game tree, and `jit/sweep.py` packs one per forced tail. Having the representation live
in whichever of them was written first makes the other two import a kernel to describe a fact
about cribbage.

**The stopping rule is not restated here.** `walked` unpacks into the award rows `jit/hand.walk`
already takes and calls it, so the question "who crossed first" has one answer in the codebase
rather than one per representation.
"""
import numpy as np
from numba import njit

from version_6.src.jit import awards as tariff
from version_6.src.jit import hand as order

#: a byte an award, so the seat is the high bit and the points are the low seven
LINE_BITS = 8

#: how many awards a key holds. A block is `tariff.MAX_AWARDS` and a forced tail settles at most
#: four times, so nothing here proves seven is enough -- `tests/jit/test_split.py` measures it
MOST_AWARDS = 7

#: how a board is packed when a resolve reports one: `pone * BOARD + dealer`. A seat's
#: score fits a byte at every size this plays, target included
BOARD = 128

#: the widest a single seat takes off a forced tail, over every unit at every size -- the
#: undealable ones included, because the tabulate computes them like any other. This is what a
#: utility table has to be *wide* enough for, since every kernel here indexes it at
#: `base + got` and numba checks no bound. Over dealable lines alone it is 65, which is the
#: number to reach for when asking what a tail can actually pay
MOST = 90


def extend(key: int, seat: int, points) -> int:
    """
    `key` with `points` appended, all to `seat`, in order. The public record's way to pack one.

    `record` is the same operation over a kernel's award block; this is for a caller holding
    the points as plain numbers, which is how `model/window.py` reads them off the lays.
    """
    at = 0
    while key >> (LINE_BITS * at) != 0:
        at += 1
    for one in points:
        if one <= 0:
            continue
        if at >= MOST_AWARDS:
            raise ValueError(f'a line of {at + 1} awards is past the {MOST_AWARDS} a key holds')
        if one >= 128:
            raise ValueError(f'an award of {one} points is past the byte a key gives it')
        key |= (seat * 128 + one) << (LINE_BITS * at)
        at += 1
    return key


def summed(key: int) -> tuple:
    """What a packed line pays each seat in total, with nothing stopping it."""
    got = [0, 0]
    while key:
        award = key & 255
        key >>= LINE_BITS
        got[award >> 7] += award & 127
    return tuple(got)


def awards_in(key: int) -> tuple:
    """A packed line as `(seat, points)` in order, for a caller that has to read it."""
    out = []
    while key:
        award = key & 255
        key >>= LINE_BITS
        out.append((award >> 7, award & 127))
    return tuple(out)


@njit(cache=True, inline='always')
def record(block, n, key, at):
    """Fold one block of awards onto a packed line, in the order they were earned."""
    for i in range(n):
        points = block[i, tariff.POINTS]
        if points > 0:
            if at < MOST_AWARDS:
                key |= np.int64((block[i, tariff.SEAT] * 128 + points) << (LINE_BITS * at))
            at += 1
    return key, at


@njit(cache=True, inline='always')
def rows_of(key, rows):
    """A packed line unpacked into the award rows `hand.walk` reads. Returns how many."""
    n = 0
    while key != 0:
        award = key & 255
        key >>= LINE_BITS
        rows[n, tariff.SEAT] = award >> 7
        rows[n, tariff.POINTS] = award & 127
        n += 1
    return n


def walk_room() -> tuple:
    """Row space and a result block for `walked`, allocated once by a loop that calls it."""
    return (np.zeros((MOST_AWARDS, 3), dtype=np.int64),
            np.zeros(order.OUT_SLOTS, dtype=np.int64))


@njit(cache=True)
def walked(key, base0, base1, need0, need1, rows, seen, out):
    """
    Where a line leaves the board, stopping the moment a seat reaches what it needs.

    Unpacked and handed to `hand.walk` rather than walked here, so that the packed form and the
    row form cannot disagree about where a hand ended. The unpack is seven rows and this runs at
    tabulate time, which is once a solve and not once an iteration.
    """
    n = rows_of(key, rows)
    order.walk(rows, n, base0, base1, need0, need1, seen)
    out[0] = seen[order.FINAL_PONE]
    out[1] = seen[order.FINAL_DEALER]


def slots(bits: int = 20) -> np.ndarray:
    """An open-addressed set to collect distinct lines in. Empty is zero, so a key is stored +1."""
    return np.zeros(1 << bits, dtype=np.int64)


@njit(cache=True, inline='always')
def stash(key, table):
    """Mark one packed line. Linear probing, on a table sized far above what it has to hold."""
    mask = table.shape[0] - 1
    at = ((key * np.int64(-7046029254386353131)) >> 40) & mask
    while True:
        here = table[at]
        if here == key + 1:
            return
        if here == 0:
            table[at] = key + 1
            return
        at = (at + 1) & mask


def lines_from(table) -> np.ndarray:
    """The marked lines, sorted, which is the table an index points into."""
    return np.sort(table[table != 0] - 1)


@njit(cache=True, inline='always')
def find_line(key, lines):
    """Where `key` sits in the sorted table, or -1. Binary search over a few thousand entries."""
    low, high = 0, lines.shape[0] - 1
    while low <= high:
        mid = (low + high) // 2
        here = lines[mid]
        if here == key:
            return mid
        if here < key:
            low = mid + 1
        else:
            high = mid - 1
    return -1
