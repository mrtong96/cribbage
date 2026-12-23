"""
Discard classes and blocking (DESIGN.md §6.3).

The counting argument is the thing worth testing: 169 exists because a same-rank pair cannot be
suited, and getting that wrong gives 13 x 13 x 2 = 338 classes, half of them unreachable, with
every downstream array silently twice the size it should be.

Blocking gets brute-forced rather than reasoned about. It is the correction that makes a solver
price the crib against a distribution it does not already know to be wrong, and it is the most
expensive part of a pass — so it is also the part most likely to be quietly optimized into
something that no longer counts what it claims.
"""
from collections import Counter
from itertools import combinations

import numpy as np
import pytest

from version_4.src.discard.classes import (CLASS_SIZE, CLASSES, NUM_CLASSES, NUM_PHYSICAL_PAIRS,
                                           PairClass, availability, blocker_counts, class_index,
                                           class_index_of)
from version_4.src.rules.cards import DECK, RANKS, hand, position


def held(cards):
    return np.array([[position(card) for card in cards]])


# --- the counting argument ------------------------------------------------------------------------

def test_there_are_169_classes():
    assert len(CLASSES) == NUM_CLASSES == 169
    assert len(set(CLASSES)) == 169


def test_a_same_rank_class_is_never_suited():
    """
    Two cards of one rank must differ in suit. This is the entire reason the count is 169 rather
    than 338, and a class list that ignored it would carry 169 unreachable rows.
    """
    assert not any(c.suited for c in CLASSES if c.same_rank)
    assert sum(c.same_rank for c in CLASSES) == len(RANKS)


def test_the_classes_partition_the_deck_exactly():
    """Every one of the 1,326 physical pairs lands in exactly one class."""
    tally = Counter(class_index(a, b) for a, b in combinations(DECK, 2))
    assert sum(tally.values()) == NUM_PHYSICAL_PAIRS
    assert all(tally[i] == CLASS_SIZE[i] for i in range(NUM_CLASSES))


def test_class_sizes_are_the_three_possible_values():
    assert set(CLASS_SIZE.tolist()) == {6, 4, 12}
    assert CLASS_SIZE.sum() == NUM_PHYSICAL_PAIRS
    assert PairClass(4, 4, False).physical == 6          # C(4,2) fives
    assert PairClass(4, 6, True).physical == 4           # one per suit
    assert PairClass(4, 6, False).physical == 12


def test_the_vectorised_index_agrees_with_the_scalar_one():
    """The scalar version is the specification; the fast one must not become the only statement."""
    pairs = list(combinations(range(len(DECK)), 2))
    want = np.array([class_index(DECK[a], DECK[b]) for a, b in pairs])
    got = class_index_of(np.array([a for a, _ in pairs]), np.array([b for _, b in pairs]))
    assert np.array_equal(got, want)


# --- blocking ---------------------------------------------------------------------------------------

def test_an_empty_holding_blocks_nothing():
    free = availability(np.zeros((1, 0), dtype=int))
    assert np.array_equal(blocker_counts(free)[0], CLASS_SIZE)


def test_blockers_match_brute_force():
    """Counted directly from the cards that remain, which is what the counts claim to be."""
    six = DECK[:6]
    gone = set(six)
    want = Counter(class_index(a, b)
                   for a, b in combinations([c for c in DECK if c not in gone], 2))
    got = blocker_counts(availability(held(six)))[0]
    assert all(want[i] == got[i] for i in range(NUM_CLASSES))


def test_a_holding_leaves_exactly_the_pairs_it_does_not_touch():
    got = blocker_counts(availability(held(DECK[:6])))[0]
    assert got.sum() == 46 * 45 // 2


def test_holding_a_rank_blocks_its_own_pair_class():
    """Three fives leaves only one way to be thrown a pair of them."""
    fives = [i for i, c in enumerate(CLASSES) if c.low == c.high == 4][0]
    three = blocker_counts(availability(held(hand('5H 5S 5C 2D 9H KC')))) [0][fives]
    none = blocker_counts(availability(held(hand('2H 3S 7C 9D TH KC'))))[0][fives]
    assert three == 0                                   # C(1,2) — one five left, no pair
    assert none == 6                                    # untouched


def test_blocking_is_computed_for_many_holdings_at_once():
    """A pass shares one blocker computation between both seats, so it has to be batched."""
    batch = np.array([[position(c) for c in DECK[i:i + 6]] for i in range(5)])
    counts = blocker_counts(availability(batch))
    assert counts.shape == (5, NUM_CLASSES)
    assert (counts.sum(axis=1) == 46 * 45 // 2).all()


def test_no_class_is_ever_over_counted():
    batch = np.array([[position(c) for c in DECK[i:i + 6]] for i in range(0, 40, 7)])
    assert (blocker_counts(availability(batch)) <= CLASS_SIZE).all()
