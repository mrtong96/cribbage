"""
Which holdings a seat can still have, and the projection that drops the rest (DESIGN.md §4.4a).

A go **proves** the declining seat holds no card worth the room it left, and holds none for the rest
of the hand because cards do not reappear. version_5 carried that as a zero in a full-length reach
vector; this drops it, so `reach` and `value` are sized to what survives.

**The class keeps its global index and the node carries a projection.** Narrowing the ladder's index
itself would make a class's name a function of public history, so the same holding would rank
differently at every node and §6.6's DAG could no longer share a value between nodes reached two
ways. Instead the index stays global and dense, and a support is a pair of maps over it.

**One support per floor, not one per node.** What a seat is proven to lack is a single scalar -- the
largest `limit - count` at which it declined -- so there are about ten distinct supports per seat
across the whole solve, built once and shared. That is what makes this cheap enough to be worth
doing at every node.

**The admissibility test is `jit/play.above_floor`**, the predicate the kernel's own `consistent`
reads. A second copy here is the next `binomials`.
"""
import functools

import numpy as np

from version_6.src.jit import awards as tariff
from version_6.src.jit import indexing
from version_6.src.jit import play as kernel
from version_6.src.rules.size import Size


class Support:
    """
    The classes a floor leaves possible, as a projection over the ladder's global index.

    `compact` takes a global class to its place in the narrowed space, or `-1` where the floor rules
    it out. `expand` is the inverse. The pair is **constructed as a bijection on the survivors**
    rather than tested into one, which is what §3.7 asks of a round trip.
    """

    __slots__ = ('size', 'rung', 'held', 'floor', '_into', '_outof')

    def __init__(self, size: Size, rung: int, held: int, floor: int, survivors):
        self.size = size
        self.rung = rung
        self.held = held
        self.floor = floor
        self._outof = np.asarray(survivors, dtype=np.int64)
        self._into = np.full(indexing.count(size, rung, held), -1, dtype=np.int64)
        for where, at in enumerate(self._outof):
            self._into[at] = where
        for array in (self._into, self._outof):
            array.flags.writeable = False

    def __len__(self) -> int:
        return int(self._outof.shape[0])

    @property
    def width(self) -> int:
        """How wide the space would be without the projection."""
        return int(self._into.shape[0])

    @property
    def saving(self) -> float:
        """The share of the axis this support drops."""
        return 1.0 - len(self) / self.width if self.width else 0.0

    def compact(self, at: int) -> int:
        """Where global class `at` sits in the narrowed space, or `-1` where it is ruled out."""
        return int(self._into[at])

    def expand(self, at: int) -> int:
        """The global class at place `at` of the narrowed space."""
        return int(self._outof[at])

    def admits(self, at: int) -> bool:
        """Whether the floor leaves global class `at` possible."""
        return self._into[at] >= 0

    def project(self, over) -> np.ndarray:
        """
        A vector over the global classes, narrowed to the support.

        **Mass is preserved only where the caller's vector is already zero off the support**, which
        it is whenever the vector is a reach the kernel masked. `carried` reports what a projection
        dropped, so a caller that has not masked finds out rather than losing it quietly.
        """
        return np.asarray(over)[self._outof]

    def carried(self, over) -> float:
        """How much of `over` the projection would drop. Zero for a properly masked reach."""
        got = np.asarray(over, dtype=np.float64)
        return float(got.sum() - got[self._outof].sum())

    def restore(self, narrow) -> np.ndarray:
        """A narrowed vector back over the global classes, zero off the support."""
        out = np.zeros(self.width, dtype=np.asarray(narrow).dtype)
        out[self._outof] = narrow
        return out

    def __repr__(self) -> str:
        return (f'<Support floor {self.floor}: {len(self):,} of {self.width:,} classes, '
                f'{self.saving:.1%} dropped>')


@functools.lru_cache(maxsize=256)
def support_for(size: Size, rung: int, held: int, floor: int) -> Support:
    """
    The classes of `rung` that hold no card worth `floor` or less.

    Cached on the floor rather than built per node, because the floor is the whole of what a node
    contributes: two nodes with the same proof about a seat admit the same holdings.

    A class this deck cannot deal is dropped too -- `unindex` reports those -- so the support is
    what is *possible* rather than merely what is *permitted*.
    """
    rules = tariff.rules_of(size)
    survivors = []
    for at in range(indexing.count(size, rung, held)):
        cards = indexing.unindex(size, rung, held, at)
        if cards is None:
            continue
        row = np.asarray(cards, dtype=np.int64)
        if kernel.above_floor(row, len(cards), floor, rules):
            survivors.append(at)
    return Support(size, rung, held, floor, survivors)


def floors_reachable(size: Size) -> tuple:
    """
    Every floor a seat can be left with. **Enumerated, because it is what bounds the cache.**

    A seat with cards cannot decline while the room is at least `biggest`, so a floor is in
    `[0, biggest)` -- nine values at the standard size, five at a reduced one. That is why one
    support per floor is cheap where one per node would not be.
    """
    return tuple(range(size.biggest))
