"""
Sorting a handful of values (DESIGN.md §16.4).

Two things are worth pinning. The routine must be **correct at the sizes it is used at**, checked
exhaustively rather than sampled — six elements is 720 orderings, so there is no excuse for testing
a few. And it must sort **only the prefix it is given**, because callers hand it a scratch buffer
longer than the run they mean.

Measured while choosing it: an optimal-size 12-comparator sorting network runs this in 3.40 ns
against insertion sort's 5.58, and a Ford-Johnson tree using the provably *fewest* comparisons —
ten, the information-theoretic minimum — is the slowest of the three at 6.75 ns. Comparisons are
not the cost; unpredictable branches are. Insertion sort stays because sorting is 1.1% of a hand
and a hand-written network is a correctness surface bought for 0.44%.
"""
import itertools

import numpy as np
import pytest

from version_4.src.jit.sorting import insertion_sort, sorted_copy


def sorted_via(values, count=None):
    array = np.array(values, dtype=np.int64)
    insertion_sort(array, len(values) if count is None else count)
    return array.tolist()


# --- correctness ---------------------------------------------------------------------------------

def test_every_ordering_of_six_sorts():
    """
    Exhaustive, because six is the size the hot paths use and 720 cases is nothing.

    A sort failing on one ordering in seven hundred would corrupt a colex rank, which indexes an
    81 MB table — so it would surface as the wrong node rather than as an error.
    """
    for ordering in itertools.permutations(range(6)):
        assert sorted_via(ordering) == list(range(6))


def test_every_ordering_of_four_sorts():
    """Four is the other size in use: a keep, and the crib."""
    for ordering in itertools.permutations(range(4)):
        assert sorted_via(ordering) == list(range(4))


def test_it_handles_repeats():
    """Ranks repeat constantly — four of a kind is a legal holding."""
    assert sorted_via([4, 4, 4, 4, 2, 9]) == [2, 4, 4, 4, 4, 9]
    assert sorted_via([9, 4, 9, 4]) == [4, 4, 9, 9]


def test_an_already_sorted_run_is_left_alone():
    assert sorted_via([0, 1, 2, 3, 4, 5]) == [0, 1, 2, 3, 4, 5]


def test_a_reversed_run_is_the_worst_case_and_still_sorts():
    assert sorted_via([5, 4, 3, 2, 1, 0]) == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize('count', [0, 1, 2])
def test_degenerate_lengths_do_nothing_surprising(count):
    assert sorted_via([3, 1, 2], count)[:count] == sorted([3, 1, 2][:count])


# --- it touches only the prefix ---------------------------------------------------------------------

def test_it_sorts_only_the_prefix_it_is_given():
    """
    Callers pass a scratch buffer sized for the largest use and a shorter `count`. Sorting past the
    count would drag stale values from a previous hand into this one.
    """
    array = np.array([5, 3, 1, 99, 98, 97], dtype=np.int64)
    insertion_sort(array, 3)
    assert array.tolist() == [1, 3, 5, 99, 98, 97]


def test_sorted_copy_leaves_the_source_untouched():
    source = np.array([5, 3, 1, 4], dtype=np.int64)
    target = np.empty(8, dtype=np.int64)
    sorted_copy(source, target, 4)
    assert source.tolist() == [5, 3, 1, 4]
    assert target[:4].tolist() == [1, 3, 4, 5]


# --- against the reference ------------------------------------------------------------------------------

def test_it_agrees_with_python_on_random_input():
    generator = np.random.default_rng(0)
    for _ in range(2000):
        count = int(generator.integers(1, 9))
        values = generator.integers(0, 52, size=count)
        assert sorted_via(values.tolist()) == sorted(values.tolist())
