"""
The information-set key, and the table it indexes (DESIGN.md §6.6).

One module because they are one mechanism with one consumer: a key is a layout of named fields
packed into a word, and the table is an open-addressed map from that word. Splitting them leaves a
key format whose only reader is a table and a table whose only keys come from that format.

**The conventions are settled here, once.** version_4 wrote this map twice with every detail decided
differently, which is what §6.6 calls its first and largest duplication.

  * **Absence is reported as `~slot`**, never as `-1`. It is negative, so `found < 0` tests absence,
    and it carries the insertion point, so a caller that looks up and then inserts does not probe
    twice.
  * **Emptiness is a generation stamp**, not a sentinel key, which clears a table in O(1) between
    boards and leaves every key value legal to store.
  * **splitmix64** for the mix.
  * **The probe is bounded by the capacity**, so a full table reports rather than spinning. A caller
    that ignores that gets a wrong answer instead of a hang, which is why `put` reports it.

A layout is built once in Python and read as plain data, so the field order is data rather than a
set of hand-written shifts, and `put_field` and `get_field` are inverses that can be round-tripped
in a test -- §3.7 lists a round trip that is tested into existence rather than constructed as one of
the things that fails quietly.
"""
import numpy as np
from numba import njit

#: a key is signed, so one bit is not available
KEY_BITS = 63

#: what `put` returns where the table could not take a key. **Not `FULL`**, which `indexing`
#: already uses for the finest rung of §6.3's ladder -- one name for two things in one package is
#: what §4.5 rule 7 exists to catch, and it caught this one.
#:
#: **`find` does not return this.** It reports exhaustion as `~capacity`, which no real insertion
#: point can equal, because `~0` is `-1` and slot zero is a perfectly ordinary place to insert. A
#: sentinel of `-1` on `find` makes every key that hashes to slot zero unstorable, and the symptom
#: is "the table is full" rather than a crash. version_5 avoided this; the first draft here did not.
NO_ROOM = -1

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX_A = np.uint64(0xBF58476D1CE4E5B9)
_MIX_B = np.uint64(0x94D049BB133111EB)


def layout(widths: dict) -> dict:
    """
    Field offsets for named widths, as `{name: (shift, width)}`.

    Raises where the fields need more than `KEY_BITS`, because a key that silently overflows aliases
    two information sets onto one slot and nothing downstream notices.
    """
    out, shift = {}, 0
    for name, width in widths.items():
        if width < 1:
            raise ValueError(f'field {name!r} needs at least one bit, got {width}')
        out[name] = (shift, width)
        shift += width
    if shift > KEY_BITS:
        raise ValueError(f'the layout needs {shift} bits and a key holds {KEY_BITS}: {widths}')
    return out


def capacity_of(widths: dict) -> int:
    """How many bits a layout of `widths` needs, for a caller sizing one before building it."""
    return sum(widths.values())


@njit(cache=True, inline='always')
def put_field(word, value, shift, width):
    """`word` with the field at `shift` set to `value`."""
    mask = (np.int64(1) << np.int64(width)) - np.int64(1)
    return (word & ~(mask << np.int64(shift))) | ((value & mask) << np.int64(shift))


@njit(cache=True, inline='always')
def get_field(word, shift, width):
    """The field at `shift`. The inverse of `put_field`."""
    mask = (np.int64(1) << np.int64(width)) - np.int64(1)
    return (word >> np.int64(shift)) & mask


@njit(cache=True, inline='always')
def mix(word):
    """splitmix64, the better of the two hashes version_4 used."""
    got = np.uint64(word) + _GOLDEN
    got = (got ^ (got >> np.uint64(30))) * _MIX_A
    got = (got ^ (got >> np.uint64(27))) * _MIX_B
    return np.int64((got ^ (got >> np.uint64(31))) & np.uint64(0x7FFFFFFFFFFFFFFF))


def make(capacity: int, values: int = 0):
    """
    A fresh table: `(keys, stamps, value)` sized to `capacity`, which must be a power of two.

    A power of two because the probe masks rather than divides, and because a capacity that is not
    one makes the mask silently wrong rather than slow.
    """
    if capacity < 1 or capacity & (capacity - 1):
        raise ValueError(f'capacity {capacity} is not a power of two')
    keys = np.zeros(capacity, dtype=np.int64)
    stamps = np.zeros(capacity, dtype=np.int64)
    value = np.zeros((capacity, values) if values else (1, 1), dtype=np.float64)
    return keys, stamps, value


@njit(cache=True, inline='always')
def find(keys, stamps, generation, word):
    """
    The slot holding `word`, or `~insertion_point` when it is absent.

    Negative means absent either way, and the complement carries where to put it, so a caller that
    looks up and then inserts probes once. Exhaustion comes back as `~capacity`, which is
    distinguishable from a real insertion point because no slot index equals the capacity.
    """
    capacity = keys.shape[0]
    mask = capacity - 1
    at = mix(word) & mask
    for _ in range(capacity):
        if stamps[at] != generation:
            return ~at
        if keys[at] == word:
            return at
        at = (at + 1) & mask
    return ~capacity


@njit(cache=True)
def put(keys, stamps, generation, word):
    """Insert `word` and return its slot, or `NO_ROOM` where the table could not take it."""
    found = find(keys, stamps, generation, word)
    if found >= 0:
        return found
    at = ~found
    if at >= keys.shape[0]:
        return NO_ROOM
    keys[at] = word
    stamps[at] = generation
    return at


@njit(cache=True)
def occupied(stamps, generation):
    """How many slots belong to the current generation."""
    n = 0
    for at in range(stamps.shape[0]):
        if stamps[at] == generation:
            n += 1
    return n


@njit(cache=True, inline='always')
def clear(generation):
    """Abandon every slot of `generation` in O(1). Returns the next generation."""
    return generation + 1
