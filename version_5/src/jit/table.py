"""
An open-addressed `int64 -> int64` map, compiled (DESIGN.md §6.6).

§6.6's first duplication, and the largest: version_4 wrote the same map twice. `kernel.probe` with
`kernel._hash` used a splitmix64 finalizer, `-1` as its empty sentinel and `-1` to report absence;
`tail_table._find` with `_store` used a single multiply-xor mix, generation stamps for the empty test
and `~slot` to report absence. The same algorithm -- linear probing on a power-of-two capacity,
bounded by the capacity so a full table reports rather than spins -- with every detail decided twice
and differently.

**The conventions are settled here, once:**

  * **Absence is reported as `~slot`**, never as `-1`. It is negative, so `found < 0` tests absence,
    and it carries the insertion point, so a caller that looks up and then inserts does not probe
    twice. `-1` carries strictly less and is indistinguishable from slot zero's complement only if
    someone forgets which convention this table uses -- which is the situation being removed.
  * **Emptiness is a generation stamp**, not a sentinel key. §6.6 notes this "is a real feature and
    not an accident, since it clears a table in O(1) between boards" -- and the sweep clears one per
    board (§5.8). A sentinel would also forbid that key ever being stored, which a packed holding of
    zero legitimately is (`jit/holding.empty()`).
  * **splitmix64** for the mix, being the better of the two version_4 used.

**The probe is bounded by the capacity**, so a full table returns rather than spinning forever. A
caller that ignores that gets a wrong answer instead of a hang, which is why `put` reports it.
"""
from __future__ import annotations

import numpy as np
from numba import njit

#: what `put` returns when the table is full
FULL = -1

_MIX_A = np.int64(-4658895280553007687)   # 0xBF58476D1CE4E5B9 as a signed int64
_MIX_B = np.int64(-7723592293110705685)   # 0x94D049BB133111EB
_GOLDEN = np.int64(-7046029254386353131)  # 0x9E3779B97F4A7C15


@njit(cache=True, inline='always')
def mix(key):
    """
    splitmix64's finalizer: an avalanche mix, so a packed key's low bits do not decide the slot.

    That matters for the keys this table actually holds. A nibble-packed holding (§6.6) differs
    between neighbours in one nibble, so keys arrive in dense clusters -- and clusters are what
    linear probing handles worst if the hash does not scatter them.
    """
    got = key + _GOLDEN
    got = (got ^ (got >> 30)) * _MIX_A
    got = (got ^ (got >> 27)) * _MIX_B
    return got ^ (got >> 31)


def make(capacity: int):
    """
    Allocate a table of `capacity` slots, which must be a power of two.

    Uncompiled because allocating is not a rule. Returns `(keys, values, stamps)`; the caller holds
    them and passes them in, so a kernel loop allocates nothing.
    """
    if capacity < 1 or capacity & (capacity - 1):
        raise ValueError(f'capacity must be a power of two, got {capacity}')
    return (np.zeros(capacity, dtype=np.int64),
            np.zeros(capacity, dtype=np.int64),
            np.zeros(capacity, dtype=np.int64))


@njit(cache=True, inline='always')
def find(keys, stamps, generation, key):
    """
    The slot holding `key`, or `~slot` naming the first free slot it could go in.

    Returns `~capacity` if the table is full and the key is absent, which is distinguishable from a
    real insertion point because no slot index equals the capacity.
    """
    capacity = keys.shape[0]
    mask = capacity - 1
    slot = mix(key) & mask
    for _ in range(capacity):
        if stamps[slot] != generation:
            return ~slot
        if keys[slot] == key:
            return slot
        slot = (slot + 1) & mask
    return ~capacity


@njit(cache=True, inline='always')
def get(keys, values, stamps, generation, key, missing):
    """The value stored against `key`, or `missing`."""
    slot = find(keys, stamps, generation, key)
    return values[slot] if slot >= 0 else missing


@njit(cache=True, inline='always')
def put(keys, values, stamps, generation, key, value):
    """
    Store `value` against `key`, overwriting. Returns the slot, or `FULL`.

    A caller that has already located the insertion point should write it directly rather than
    probing again -- `find` hands back `~slot` for exactly that.
    """
    slot = find(keys, stamps, generation, key)
    if slot >= 0:
        values[slot] = value
        return slot
    slot = ~slot
    if slot >= keys.shape[0]:
        return FULL
    keys[slot] = key
    values[slot] = value
    stamps[slot] = generation
    return slot


@njit(cache=True, inline='always')
def occupied(stamps, generation):
    """How many slots belong to this generation. Linear, so not for an inner loop."""
    n = 0
    for i in range(stamps.shape[0]):
        if stamps[i] == generation:
            n += 1
    return n


def clear(generation: int) -> int:
    """
    Empty the table by moving to the next generation: O(1), touching nothing.

    Kept as a named function rather than left as `generation + 1` at each call site, because what
    makes it correct is not the arithmetic -- it is that every stamp comparison in the table is
    against the *current* generation, and a caller who increments in one place and not another gets
    a table that is half cleared.
    """
    return generation + 1
