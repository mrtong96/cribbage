"""
The stage-1 node table: one row per six-card suit rotation (DESIGN.md §3.6, §6.3).

A player is dealt six cards and throws two. There are `C(52,6) = 20,358,520` deals, but suits reach
cribbage only through flushes and his nobs, so two deals that differ by a relabelling of suits pose
**the same problem** and have the same answer. Collapsing them is exact rather than approximate
(§12.4) and leaves 962,988 nodes — the reduction that makes stage 1 tractable at all.

Every node carries, for each of its fifteen possible throws, the four things a solver pass needs:

  * the **class of the thrown pair** (§6.3's 169), which is what the crib matrix is indexed by;
  * the **mean show value of the keep**, averaged over the 46 starters the six dealt cards do not
    block — not 48, which is the correction §6.3 records v3 applying after the fact;
  * the **keep's rank multiset**, one of 1,820, which is the key stage 2 is indexed by (§7.1.1);
  * whether the keep is a **four-card flush**, which the pegging side needs and which a rank
    multiset cannot express (§8.2.1 made the same point about ceilings).

Nothing here depends on the seat. What a keep shows, what class a throw falls in and what a keep is
worth to peg are the same whoever holds the cards; only the *policy* over the fifteen throws is
per-seat, and that lives in the solver.

**Everything is a flat array, and the fifteen throws are an axis rather than a loop.** A solver
iteration is pure numpy over chunks and must not touch a Python object per node — at 962,988 rows
and ten-plus iterations, a per-node loop is the difference between seconds and hours.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, fields
from functools import lru_cache
from itertools import combinations, permutations

import numpy as np

from version_4.src.discard.classes import class_index_of
from version_4.src.jit.ranking import binomials, ranks
from version_4.src.rules.cards import DEALT, DECK, RANKS, SUITS, Rank, rank_of, suit_of
from version_4.src.rules.constants import cached
from version_4.src.rules.limits import LAYS, all_keeps
from version_4.src.rules.showtable import (NUM_JACKS, UNSEEN_FROM_SIX, holding_index, tables)
from version_4.src.rules.hand import PER_HEELS

TABLE = 'discard_nodes'

#: six-card suit rotations — §3.6's count, and the row count here
NUM_NODES = 962_988

#: the fifteen ways to throw two of six, as positions within a node's card array
THROWS: tuple[tuple[int, int], ...] = tuple(combinations(range(DEALT), 2))

#: rows to process at once when building; caps the temporary `(chunk, 52)` gathers
CHUNK = 200_000


@dataclass(frozen=True, slots=True)
class Nodes:
    """Flat arrays of length `N`; the throw axis is always fifteen."""

    cards: np.ndarray          # (N, 6)  int8    canonical DECK positions
    weight: np.ndarray         # (N,)    int32   deals of C(52,6) that land on this node
    throw_class: np.ndarray    # (N, 15) int16   169-class of the thrown pair
    keep_show: np.ndarray      # (N, 15) float32 mean show value of the keep, over 46 starters
    keep_index: np.ndarray     # (N, 15) int16   0..1819, the stage-2 key
    keep_flush: np.ndarray     # (N, 15) bool    the keep is four of a suit
    heels: np.ndarray          # (N,)    float32 mean value of the starter being a jack

    def __len__(self) -> int:
        return len(self.weight)

    @property
    def nbytes(self) -> int:
        return sum(getattr(self, f.name).nbytes for f in fields(self))

    @property
    def deals(self) -> int:
        """Deals represented — `C(52,6)` if the rotation count is complete."""
        return int(self.weight.sum())


#: sorted 4-rank multiset, base-13 encoded -> its row among the 1,820 keeps
_KEEP_CODE = np.full(len(RANKS) ** LAYS, -1, dtype=np.int16)
for _row, _keep in enumerate(all_keeps()):
    _KEEP_CODE[sum(r * len(RANKS) ** i for i, r in enumerate(_keep))] = _row


def keep_indices(ranks: np.ndarray) -> np.ndarray:
    """
    `(N, 4)` of rank orders -> `(N,)` rows among the 1,820 keeps.

    Base-13 encoding of the sorted multiset, through a lookup of 28,561 entries. A dictionary would
    be clearer and costs 14 million Python lookups during the build.
    """
    ordered = np.sort(ranks, axis=1)
    code = sum(ordered[:, i].astype(np.int64) * len(RANKS) ** i for i in range(LAYS))
    return _KEEP_CODE[code]


def rotation_counts(verbose: bool = True) -> Counter:
    """
    Canonical six-card form -> how many of the `C(52,6)` deals reduce to it.

    The canonical form is the sorted tuple of per-suit rank tuples: relabelling suits permutes the
    four groups, so sorting them is exactly the quotient by that relabelling. Built without
    materialising any cards, because this loop runs twenty million times.
    """
    started = time.perf_counter()
    counts: Counter = Counter()
    ranks = len(RANKS)
    for combo in combinations(range(len(DECK)), DEALT):
        by_suit = ([], [], [], [])
        for card in combo:
            by_suit[card // ranks].append(card % ranks)
        counts[tuple(sorted(tuple(group) for group in by_suit))] += 1
    if verbose:
        print(f'  {len(counts):,} rotations from C(52,6) in {time.perf_counter() - started:.0f}s')
    return counts


def cards_from_key(key: tuple) -> list[int]:
    """Canonical key -> the `DECK` positions it stands for, ascending."""
    return sorted(suit * len(RANKS) + rank
                  for suit, group in enumerate(key) for rank in group)


def _build(verbose: bool = True) -> dict[str, np.ndarray]:
    counts = rotation_counts(verbose)
    keys = sorted(counts)
    total = len(keys)

    cards = np.zeros((total, DEALT), dtype=np.int8)
    weight = np.zeros(total, dtype=np.int32)
    for row, key in enumerate(keys):
        cards[row] = cards_from_key(key)
        weight[row] = counts[key]

    started = time.perf_counter()
    throw_class = np.zeros((total, len(THROWS)), dtype=np.int16)
    keep_show = np.zeros((total, len(THROWS)), dtype=np.float32)
    keep_index = np.zeros((total, len(THROWS)), dtype=np.int16)
    keep_flush = np.zeros((total, len(THROWS)), dtype=bool)

    hand_table = tables()[0]
    positions = cards.astype(np.int64)
    kept = [[i for i in range(DEALT) if i not in throw] for throw in THROWS]

    for lo in range(0, total, CHUNK):
        hi = min(lo + CHUNK, total)
        six = positions[lo:hi]
        for slot, (throw, keep) in enumerate(zip(THROWS, kept)):
            thrown = six[:, throw]
            held = six[:, keep]

            throw_class[lo:hi, slot] = class_index_of(thrown[:, 0], thrown[:, 1])
            keep_index[lo:hi, slot] = keep_indices(rank_of(held))
            keep_flush[lo:hi, slot] = (suit_of(held) == suit_of(held[:, :1])).all(axis=1)

            # §6.3's correction: all six dealt cards are gone, so the average is over 46
            rows = hand_table[holding_index(held)]
            blocked = np.take_along_axis(rows, six, axis=1).sum(axis=1)
            keep_show[lo:hi, slot] = (rows.sum(axis=1, dtype=np.int64)
                                      - blocked) / UNSEEN_FROM_SIX
        if verbose and lo:
            print(f'  node {lo:,}/{total:,} ({time.perf_counter() - started:.0f}s)')

    jacks = (rank_of(positions) == Rank.JACK.order).sum(axis=1)
    heels = (PER_HEELS * (NUM_JACKS - jacks) / UNSEEN_FROM_SIX).astype(np.float32)

    return {'cards': cards, 'weight': weight, 'throw_class': throw_class,
            'keep_show': keep_show, 'keep_index': keep_index,
            'keep_flush': keep_flush, 'heels': heels}


@lru_cache(maxsize=1)
def nodes(rebuild: bool = False) -> Nodes:
    """The node table, built on first use and cached like any rules constant (§7.3)."""
    data = cached(TABLE, _build, rebuild=rebuild)
    return Nodes(**{f.name: data[f.name] for f in fields(Nodes)})


if __name__ == '__main__':
    built = nodes(rebuild=True)
    print(f'{len(built):,} nodes, {built.nbytes / 1e6:.0f} MB, '
          f'{built.deals:,} deals represented')


#: `C(n, k)` for ranking a **six**-card combination.
#:
#: Named for its width because `showtable` exports the four-card table under a
#: near-identical name, and a module importing both silently kept whichever came
#: second — a shape mismatch that fails as an IndexError far from its cause.
CHOOSE_SIX = binomials(len(DECK), DEALT)

#: every six-card deal, which is what `deal_to_node` is indexed by
NUM_DEALS = int(CHOOSE_SIX[len(DECK), DEALT])

DEAL_INDEX = 'deal_to_node'

#: every ordering of six cards — a deal's canonical form is one of these permutations of its own
#: sorted order, so the mapping back to physical cards is an index into this table
ROTATIONS = tuple(permutations(range(DEALT)))
ROTATION_TABLE = np.array(ROTATIONS, dtype=np.int8)
ROTATION_INDEX = {rotation: slot for slot, rotation in enumerate(ROTATIONS)}


def deal_rank(cards) -> np.ndarray:
    """
    Colexicographic rank of a six-card holding, given `DECK` positions.

    The same scheme `showtable` uses for four cards. Arithmetic rather than a dictionary, so it
    vectorizes and so a compiled kernel can call it.
    """
    return ranks(cards, CHOOSE_SIX, DEALT)


def _canonical_order(cards) -> tuple[int, ...]:
    """
    The deal's cards in canonical order, as positions within the **sorted** deal.

    The same relabelling `canonical.canonicalize` performs, expressed as a permutation rather than
    as cards — which is what lets a solver pick a throw in canonical coordinates and a player throw
    the right physical cards. §3.7 lists this mapping among the rules that fail quietly.
    """
    ranks = len(RANKS)
    groups: dict[int, list[int]] = {}
    for index, card in enumerate(cards):
        groups.setdefault(card // ranks, []).append(index)
    ordered = sorted(groups.values(),
                     key=lambda members: tuple(cards[i] % ranks for i in members))
    return tuple(index for group in ordered for index in group)


def _build_deal_index() -> dict[str, np.ndarray]:
    counts = rotation_counts(verbose=False)
    node_of = {key: row for row, key in enumerate(sorted(counts))}
    node = np.zeros(NUM_DEALS, dtype=np.int32)
    rotation = np.zeros(NUM_DEALS, dtype=np.int16)
    ranks = len(RANKS)
    for combo in combinations(range(len(DECK)), DEALT):
        by_suit = ([], [], [], [])
        for card in combo:
            by_suit[card // ranks].append(card % ranks)
        key = tuple(sorted(tuple(group) for group in by_suit))
        code = int(deal_rank(list(combo)))
        node[code] = node_of[key]
        rotation[code] = ROTATION_INDEX[_canonical_order(combo)]
    return {'node': node, 'rotation': rotation}


@lru_cache(maxsize=1)
def deal_to_node(rebuild: bool = False) -> np.ndarray:
    """
    Every one of the 20,358,520 six-card deals, mapped to its node.

    The alternative is canonicalising each hand as it is dealt, which means grouping by suit and
    sorting four tuples inside the hot loop. This trades 81 MB for a single array read, and the
    trainer deals two hands per episode across a billion episodes.
    """
    return cached(DEAL_INDEX, _build_deal_index, rebuild=rebuild)['node']


@lru_cache(maxsize=1)
def deal_to_rotation(rebuild: bool = False) -> np.ndarray:
    """
    Each deal's canonical **permutation**, as an index into `ROTATIONS`.

    The other half of the round trip: `deal_to_node` says which problem a deal poses, and this says
    how to carry an answer given in canonical coordinates back to the cards in hand.

    Kept separate from any policy on purpose. Both tables are facts about the *canonicalization* —
    they never go stale when the model moves, which is what lets the policy-dependent part stay
    small enough to rebuild every outer iteration (§6.1).
    """
    return cached(DEAL_INDEX, _build_deal_index, rebuild=rebuild)['rotation']
