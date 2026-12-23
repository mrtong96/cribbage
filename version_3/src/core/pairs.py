"""
The 169-class discard-pair abstraction (the poker-style 13x13 grid).

Ported from version_2/card_pair.py with two changes:
    * `build_blocker_counts` does not mutate its input. version_2's `build_blocker_vector`
      did `vector_counts -= ...` in place on the shared class-level count vector, so every
      node permanently corrupted the global table for every node built after it.
    * a batched blocker builder, because stage 1 now runs all ~963k rotation nodes as array
      operations rather than a python loop (DESIGN.md §5.4).
"""
import functools
import itertools

import numpy as np

from version_3.src.core import cards

NUM_PAIR_CLASSES = 169
# raw cards are `suit << 4 | rank`, so the largest int is 0x3C
CARD_ENCODING_SIZE = 64

#: The blocker gathers are memory-bound, so the narrowest safe dtype is the fastest one.
#: Bounds, which `test_core_invariants` asserts so a change to the abstraction fails loudly
#: rather than overflowing silently:
#:     a class holds at most 12 pairs (offsuit); at least 4 (suited)
#:     one card contributes at most 3 pairs to any one class
#:     so an intermediate lies in [4 - 6*3, 12 + 15] = [-14, 27] for a 6-card hand
#: int8 covers that with a margin of 100, and is measurably faster than int16.
BLOCKER_DTYPE = np.int8

#: what the bound above assumes; asserted in the tests
MAX_PAIRS_PER_CLASS = 12
MAX_CLASS_PAIRS_PER_CARD = 3


def build_pair_class_rank_counts() -> np.array:
    """
    (169, 13) rank histogram of each pair class.

    Lets blocker feasibility be one array add while the class itself keeps its suit
    information. That matters: the discard's suitedness is evidence about the opponent's flush
    (§9.4.3), so collapsing these to the 91 rank pairs would save little and would make the
    flush signal harder to infer.

    The arithmetic falls out of the encoding. For an unpaired class `divmod(index, 13)` returns
    the two ranks in one order or the other depending on suitedness; for a pocket pair the
    index is `14 * rank`, and `divmod(14r, 13) == (r, r)`, so the same two lines give it a
    count of two without a special case.
    """
    counts = np.zeros((NUM_PAIR_CLASSES, cards.NUM_RANKS), dtype=np.int8)
    for index in range(NUM_PAIR_CLASSES):
        first, second = divmod(index, 13)
        counts[index, first] += 1
        counts[index, second] += 1
    return counts


#: (169, 13); see `build_pair_class_rank_counts`
PAIR_CLASS_RANK_COUNTS = build_pair_class_rank_counts()


@functools.cache
def convert_cards_to_vector_index(card1: int, card2: int) -> int:
    """A pair of cards -> one of 169 classes (pocket pair / suited / offsuit)."""
    card1 = int(card1)
    card2 = int(card2)

    rank1 = card1 & 0xF
    rank2 = card2 & 0xF
    if rank1 == rank2:
        return 14 * rank1

    min_rank = min(rank1, rank2)
    max_rank = max(rank1, rank2)
    if card1 >> 4 == card2 >> 4:
        return min_rank * 13 + max_rank
    return max_rank * 13 + min_rank


def pair_indexes(hand) -> np.array:
    """The C(n,2) pair classes of a hand, in `itertools.combinations` order."""
    return np.array(
        [convert_cards_to_vector_index(a, b) for a, b in itertools.combinations(hand, 2)],
        dtype=np.int16,
    )


def build_card_pair_matrix_counts() -> np.array:
    """[card int -> how many of the C(52,2) pairs contain that card, per class]."""
    matrix_counts = np.zeros((CARD_ENCODING_SIZE, NUM_PAIR_CLASSES), dtype=np.int32)
    for combo in itertools.combinations(cards.get_deck(), 2):
        vector_index = convert_cards_to_vector_index(*combo)
        matrix_counts[int(combo[0]), vector_index] += 1
        matrix_counts[int(combo[1]), vector_index] += 1
    return matrix_counts


def build_vector_counts(card_pair_matrix_counts: np.array = None) -> np.array:
    """How many of the C(52,2) = 1326 pairs land in each of the 169 classes."""
    if card_pair_matrix_counts is None:
        card_pair_matrix_counts = build_card_pair_matrix_counts()
    return np.sum(card_pair_matrix_counts, axis=0) // 2


def build_blocker_counts(
        vector_counts: np.array,
        card_pair_matrix_counts: np.array,
        blocker_cards,
) -> np.array:
    """
    Opponent discard pairs still available once we hold `blocker_cards`.

    Inclusion/exclusion is exact here because pairs only have two cards: subtracting the
    per-card counts double-subtracts exactly the pairs made of two blockers.
    """
    counts = vector_counts.astype(np.int32).copy()
    for blocker_card in blocker_cards:
        counts -= card_pair_matrix_counts[int(blocker_card), :]
    for pair in itertools.combinations(blocker_cards, 2):
        counts[convert_cards_to_vector_index(*pair)] += 1
    return counts


def build_blocker_counts_batch(
        vector_counts: np.array,
        card_pair_matrix_counts: np.array,
        blocker_cards: np.array,
        blocker_pair_indexes: np.array,
) -> np.array:
    """
    Batched `build_blocker_counts`.

    Args:
        blocker_cards: (chunk, held) raw card ints
        blocker_pair_indexes: (chunk, C(held, 2)) pair classes of the held cards, which the
            discard nodes have to compute anyway

    Returns:
        (chunk, 169) of BLOCKER_DTYPE
    """
    chunk = len(blocker_cards)
    matrix = card_pair_matrix_counts.astype(BLOCKER_DTYPE, copy=False)
    counts = np.broadcast_to(
        vector_counts.astype(BLOCKER_DTYPE), (chunk, NUM_PAIR_CLASSES)
    ).copy()

    # Subtract one held card at a time. `card_pair_matrix_counts[blocker_cards]` would gather a
    # (chunk, held, 169) intermediate and then reduce it; accumulating `held` separate
    # (chunk, 169) gathers keeps the working set small and avoids materializing it. Same
    # failure mode as the crib-EV gather in §10.2 — the cost is moving bytes, not arithmetic.
    for column in range(blocker_cards.shape[1]):
        counts -= matrix[blocker_cards[:, column]]

    # scatter-add the inclusion/exclusion corrections. bincount over a flattened
    # (row, class) index rather than np.add.at, which is unbuffered and far slower (§10.3).
    flat = (
        np.repeat(np.arange(chunk), blocker_pair_indexes.shape[1]) * NUM_PAIR_CLASSES
        + np.asarray(blocker_pair_indexes).ravel()
    )
    counts += np.bincount(
        flat, minlength=chunk * NUM_PAIR_CLASSES
    ).reshape(chunk, NUM_PAIR_CLASSES).astype(BLOCKER_DTYPE)
    return counts
