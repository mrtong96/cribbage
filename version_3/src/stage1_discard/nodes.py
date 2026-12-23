"""
The stage-1 node table: one row per 6-card suit rotation (DESIGN.md §5.1).

962,988 rotations, each with the 15 discards it can make. Everything a solver iteration needs
is precomputed here as flat arrays, because the iteration itself is pure numpy over chunks
(§5.4) and must not touch python objects.

Nothing here depends on the seat: the hand EV, crib pair class and pegging key of a discard
are the same whoever holds it. Only the policy (`discard_weights`) is per-seat, and that lives
in the solver.
"""
import itertools
import time
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from version_3.src.core import cards, pairs, scoring, tables

#: starters a seat can still see once it holds 6 cards. The 4-card tables average over 48,
#: which cannot know the two discards; §5.3 corrects that here.
UNSEEN_STARTERS = cards.DECK_SIZE - 6
TABLE_STARTERS = cards.DECK_SIZE - 4

CACHE = tables.RESOURCES / 'stage1_nodes.npz'


@dataclass
class DiscardNodes:
    """Arrays of length N = number of 6-card rotations; the discard axis is always 15."""
    rotated_cards: np.ndarray      # (N, 6)  int8   canonical cards
    weight: np.ndarray             # (N,)    int32  how many of the C(52,6) deals land here
    discard_pair_index: np.ndarray  # (N, 15) int16  169-class of the discarded pair
    keep_hand_ev: np.ndarray       # (N, 15) float32 show EV of the keep, corrected to 46
    keep_combo_index: np.ndarray   # (N, 15) int16  0..1819, the pegging key
    heels_ev: np.ndarray           # (N,)    float32 2*(4 - jacks)/46, per node (§3.0)
    flush_keep: np.ndarray         # (N, 15) bool   keep is a 4-card flush (§9.4.3)

    def __len__(self) -> int:
        return len(self.weight)

    @property
    def nbytes(self) -> int:
        return sum(getattr(self, f.name).nbytes for f in fields(self))


def build_rotation_counts(verbose: bool = True) -> dict[tuple, int]:
    """
    Canonical 6-card form -> how many of the C(52,6) deals map to it.

    The key is the sorted tuple of per-suit rank tuples, which is exactly what
    `cards.rotate_with_mapping` canonicalizes to — just built without materializing the
    rotated cards, since this loop runs C(52,6) = 20,358,520 times.
    """
    started = time.perf_counter()
    deck = [int(c) for c in cards.get_deck()]
    counts: Counter = Counter()

    for combo in itertools.combinations(deck, 6):
        by_suit = ([], [], [], [])
        for card in combo:
            by_suit[card >> 4].append(card & 0xF)
        counts[tuple(sorted(tuple(group) for group in by_suit))] += 1

    if verbose:
        print(f'  enumerated C(52,6) into {len(counts):,} rotations '
              f'in {time.perf_counter() - started:.1f}s')
    return counts


def rotated_cards_from_key(key: tuple) -> list[int]:
    """Canonical key -> the sorted canonical cards it stands for."""
    return sorted(
        (new_suit << 4) | rank
        for new_suit, group in enumerate(key)
        for rank in group
    )


def build_nodes(verbose: bool = True) -> DiscardNodes:
    counts = build_rotation_counts(verbose)
    started = time.perf_counter()

    keys = sorted(counts)
    num_nodes = len(keys)
    num_discards = tables.NUM_DISCARDS

    rotated_cards = np.zeros((num_nodes, 6), dtype=np.int8)
    weight = np.zeros(num_nodes, dtype=np.int32)
    discard_pair_index = np.zeros((num_nodes, num_discards), dtype=np.int16)
    keep_hand_ev = np.zeros((num_nodes, num_discards), dtype=np.float32)
    keep_combo_index = np.zeros((num_nodes, num_discards), dtype=np.int16)
    heels_ev = np.zeros(num_nodes, dtype=np.float32)
    flush_keep = np.zeros((num_nodes, num_discards), dtype=bool)

    four_card_rotations = tables.four_card_rotation_mapping()
    hand_scores = tables.four_card_score_vector(is_crib=False)
    discard_pairs = tables.DISCARD_PAIRS

    for node, key in enumerate(keys):
        if verbose and node and node % 200_000 == 0:
            print(f'  node {node:,}/{num_nodes:,} ({time.perf_counter() - started:.0f}s)')

        hand = rotated_cards_from_key(key)
        rotated_cards[node] = hand
        weight[node] = counts[key]
        heels_ev[node] = 2.0 * (4 - sum(1 for c in hand if (c & 0xF) == cards.JACK)) / UNSEEN_STARTERS

        for slot, (left, right) in enumerate(discard_pairs):
            first, second = hand[left], hand[right]
            keep = tuple(c for i, c in enumerate(hand) if i != left and i != right)

            discard_pair_index[node, slot] = pairs.convert_cards_to_vector_index(first, second)
            keep_combo_index[node, slot] = cards.rank_combo_index(keep)
            flush_keep[node, slot] = len({c >> 4 for c in keep}) == 1

            # §5.3: the cached table averages the starter over 48 cards; the two discards are
            # known to be gone, so remove their contribution and renormalize to 46.
            total = TABLE_STARTERS * float(hand_scores[four_card_rotations[keep]])
            total -= scoring.score_show(keep, first)
            total -= scoring.score_show(keep, second)
            keep_hand_ev[node, slot] = total / UNSEEN_STARTERS

    if verbose:
        print(f'  built {num_nodes:,} nodes in {time.perf_counter() - started:.0f}s')

    return DiscardNodes(
        rotated_cards=rotated_cards,
        weight=weight,
        discard_pair_index=discard_pair_index,
        keep_hand_ev=keep_hand_ev,
        keep_combo_index=keep_combo_index,
        heels_ev=heels_ev,
        flush_keep=flush_keep,
    )


def load_nodes(rebuild: bool = False, verbose: bool = True, path: Path = CACHE) -> DiscardNodes:
    if path.exists() and not rebuild:
        with np.load(path) as data:
            return DiscardNodes(**{f.name: data[f.name] for f in fields(DiscardNodes)})

    nodes = build_nodes(verbose)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f.name: getattr(nodes, f.name) for f in fields(DiscardNodes)})
    return nodes


if __name__ == '__main__':
    built = load_nodes(rebuild=True)
    print(f'{len(built):,} nodes, {built.nbytes / 1e6:.0f} MB, '
          f'weights sum to {int(built.weight.sum()):,}')
